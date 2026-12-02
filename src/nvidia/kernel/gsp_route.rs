//! Per-GPU routing of RM escapes for GA10x GPUs run by GSP-RM (`ga10x.rs`), as NVIDIA's split RM does it.
//!
//! Every escape goes to nvdriver's own server (`Node`) first. Devices (0x80) and subdevices (0x2080) made on a GA10x
//! GPU are mirrored into its GSP-RM with the same client / object handles (the client itself is created there on
//! first use per GPU, as NVIDIA's kernel side does for its `RS_FLAGS_ALLOC_RPC_TO_PHYS_RM` classes), and so are the
//! objects that only GSP-RM can run (channel groups, context shares, channels, compute and copy objects, events, the
//! debugger, BinaryApi): those get their kernel-side parts from `ga10x_objects.rs`. Controls aimed at a mirrored
//! object go to GSP-RM after the checks NVIDIA's kernel side makes before it routes one (`rmControlValidateClient
//! PrivilegeAccess`, `serverControl_ValidateCookie`: INTERNAL controls refused, PRIVILEGED ones for root only,
//! controls marked neither NON_PRIVILEGED nor PRIVILEGED kernel-only; the parameter size; the caller owns the
//! client); the controls that are the kernel side's own are answered here; when GSP-RM refuses one, nvdriver's own
//! answer is used. Frees and file closes are mirrored. All entry points run under the RM API node's lock.
use crate::ga10x::{self, Ga10xGpu};
use crate::ga10x_objects as objs;
use crate::rmapi_node::Node;
use nv_rs_core::gpu::ga10x_gsp as fw;
use nv_rs_core::gpu::gsp_rpc::GspAbiVersion;

unsafe extern "C" {
    fn nv_rs_ga10x_note(
        pci: *mut core::ffi::c_void,
        what: *const u8,
        a: u64,
        b: u64,
        c: u64,
        d: u64,
    );
    fn nv_rs_ga10x_route_trace() -> bool;
    fn nv_rs_ga10x_host_dma_coherent(pci: *mut core::ffi::c_void) -> bool;
    fn nv_rs_os_capable_admin() -> bool;
    fn nv_rs_rmapi_os_page_dma(gpu_id: u32, token: u64, page_index: u64, dma: *mut u64) -> u32;
    fn nv_rs_rmapi_file_post(owner: u64);
}

const CLASS_ROOT: u32 = 0;
const ST_INSUFFICIENT_PERMISSIONS: u32 = 0x1b;
const ST_INVALID_ARGUMENT: u32 = 0x1f;
const ST_INVALID_POINTER: u32 = 0x3d;
const ST_INVALID_STATE: u32 = 0x40;
const ST_NOT_SUPPORTED: u32 = 0x56;
const ST_NO_MEMORY: u32 = 0x51;

const RMCTRL_PRIVILEGED: u32 = 0x4;
const RMCTRL_NON_PRIVILEGED: u32 = 0x8;
const RMCTRL_INTERNAL: u32 = 0x80;

/// Multi-generation GSP-RM channel (GPFIFO) classes (Turing through Blackwell).
#[inline]
fn is_gsp_channel_class(class: u32) -> bool {
    matches!(class, 0xc46f | 0xc56f | 0xc86f | 0xc96f | 0xca6f)
}

/// GSP-RM graphics engine classes (Turing through Blackwell).
#[inline]
fn is_gsp_gr_class(class: u32) -> bool {
    matches!(
        class,
        0x902d
            | 0xa140
            | 0xc5c0
            | 0xc6c0
            | 0xc7c0
            | 0xc9c0
            | 0xcbc0
            | 0xcdc0
            | 0xcec0
            | 0xc597
            | 0xc697
            | 0xc797
            | 0xc997
            | 0xcb97
            | 0xcd97
            | 0xce97
    )
}

/// Multi-generation GSP-RM copy engine classes (Turing through Blackwell).
#[inline]
fn is_gsp_copy_class(class: u32) -> bool {
    matches!(class, 0xc5b5 | 0xc6b5 | 0xc7b5 | 0xc8b5 | 0xc9b5 | 0xcab5)
}

/// GA10x video and optical flow objects on GSP-owned channels.
fn is_gsp_media_class(class: u32) -> bool {
    matches!(class, 0xc6b0 | 0xc7b0 | 0xc7b7 | 0xc6fa)
}

fn trace(what: &'static [u8], a: u32, b: u32, c: u32, d: u32) {
    unsafe {
        if nv_rs_ga10x_route_trace() {
            nv_rs_ga10x_note(
                core::ptr::null_mut(),
                what.as_ptr(),
                u64::from(a),
                u64::from(b),
                u64::from(c),
                u64::from(d),
            );
        }
    }
}

fn err(r: Result<u32, i32>) -> u32 {
    match r {
        Ok(st) => st,
        Err(e) => 0x8000_0000 | e as u32,
    }
}

/// An escape's status for a transport failure.
fn status(r: Result<u32, i32>) -> u32 {
    match r {
        Ok(st) => st,
        Err(_) => ST_INVALID_STATE,
    }
}

#[derive(Clone, Copy)]
struct Mirror {
    used: bool,
    gpu: u32,
    owner: u64,
    client: u32,
    parent: u32,
    object: u32,
    class: u32,
}

const EMPTY: Mirror = Mirror {
    used: false,
    gpu: 0,
    owner: 0,
    client: 0,
    parent: 0,
    object: 0,
    class: 0,
};
const MAX_MIRRORS: usize = 1024;
static mut MIRRORS: [Mirror; MAX_MIRRORS] = [EMPTY; MAX_MIRRORS];

fn table() -> &'static mut [Mirror; MAX_MIRRORS] {
    unsafe { &mut *core::ptr::addr_of_mut!(MIRRORS) }
}

fn rd(b: &[u8], off: usize) -> u32 {
    fw::rd32(b, off).unwrap_or(0)
}

fn wr(b: &mut [u8], off: usize, v: u32) {
    let _ = fw::wr32(b, off, v);
}

/// Parameter scratch for the GSP-side copies (all callers hold the RM API node's lock).
static mut SCRATCH: [u8; 4096] = [0; 4096];

fn scratch(len: usize) -> &'static mut [u8] {
    let b = unsafe { &mut *core::ptr::addr_of_mut!(SCRATCH) };
    let b = &mut b[..len.min(4096)];
    fw::zero(b);
    b
}

/// A mirrored object (not a client root).
fn find(client: u32, object: u32) -> Option<Mirror> {
    table()
        .iter()
        .find(|m| m.used && m.client == client && m.object == object && m.class != CLASS_ROOT)
        .copied()
}

fn find_root(gpu: u32, client: u32) -> Option<Mirror> {
    table()
        .iter()
        .find(|m| m.used && m.class == CLASS_ROOT && m.gpu == gpu && m.client == client)
        .copied()
}

fn add(m: Mirror) -> bool {
    match table().iter_mut().find(|e| !e.used) {
        Some(slot) => {
            *slot = Mirror { used: true, ..m };
            true
        }
        None => false,
    }
}

/// Records a new GSP-RM object; with the table full it is freed in GSP-RM again and the escape fails.
fn record(g: &mut Ga10xGpu, m: Mirror) -> Result<(), u32> {
    if add(m) {
        return Ok(());
    }
    let _ = g.rm_free(m.client, m.parent, m.object);
    objs::obj_free(g, m.client, m.object);
    Err(ST_NO_MEMORY)
}

/// Drops `object` of `client` on `gpu` and every mirror below it (repeated passes: no temporaries); their kernel-side
/// state goes too when `release` (GSP-RM confirmed the free).
#[inline(never)]
fn drop_subtree(g: Option<&mut Ga10xGpu>, gpu: u32, client: u32, object: u32) {
    let t = table();
    let mut g = g;
    for e in t.iter_mut() {
        if e.used
            && e.gpu == gpu
            && e.client == client
            && e.object == object
            && e.class != CLASS_ROOT
        {
            e.used = false;
            if let Some(g) = g.as_deref_mut() {
                if is_modeset_channel(e.class) {
                    g.display.unbind(&g.mem, client, Some(object), None);
                    g.display.release_push_buffer(client, Some(object));
                }
                objs::obj_free(g, client, object);
            }
        }
    }
    loop {
        let mut changed = false;
        for i in 0..t.len() {
            let e = t[i];
            if !e.used || e.gpu != gpu || e.client != client || e.class == CLASS_ROOT {
                continue;
            }
            let parent_present = t
                .iter()
                .any(|p| p.used && p.gpu == gpu && p.client == client && p.object == e.parent);
            if !parent_present {
                t[i].used = false;
                if let Some(g) = g.as_deref_mut() {
                    if is_modeset_channel(e.class) {
                        g.display.unbind(&g.mem, client, Some(e.object), None);
                        g.display.release_push_buffer(client, Some(e.object));
                    }
                    objs::obj_free(g, client, e.object);
                }
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
}

fn drop_client(gpu: u32, client: u32) {
    for e in table().iter_mut() {
        if e.used && e.gpu == gpu && e.client == client {
            e.used = false;
        }
    }
}

/// Forgets every mirror of `gpu` (its GSP-RM session ended).
pub(crate) fn forget_gpu(gpu: u32) {
    for e in table().iter_mut() {
        if e.used && e.gpu == gpu {
            e.used = false;
        }
    }
}
#[inline(never)]
fn ensure_client(g: &mut Ga10xGpu, client: u32, owner: u64) -> bool {
    if find_root(g.gpu_id, client).is_some() {
        return true;
    }
    // NV0000_ALLOC_PARAMETERS: hClient, processID, processName[100], pOsPidInfo (8-aligned): 120 bytes
    let p = scratch(120);
    wr(p, 0, client);
    wr(p, 4, u32::MAX);
    fw::copy(&mut p[8..17], b"nvidia_rs");
    let r = g.rm_alloc(client, 0, client, CLASS_ROOT, p);
    trace(
        b"alloc client (client, status)\0",
        client,
        client,
        CLASS_ROOT,
        err(r),
    );
    if r != Ok(0) {
        return false;
    }
    let root = Mirror {
        used: true,
        gpu: g.gpu_id,
        owner,
        client,
        parent: 0,
        object: client,
        class: CLASS_ROOT,
    };
    if add(root) {
        return true;
    }
    let _ = g.rm_free(client, 0, client);
    false
}

/// NVIDIA's kernel-side checks for a control before it goes to GSP-RM. `Err(status)` to answer with.
#[inline(never)]
fn validate(abi: GspAbiVersion, cmd: u32, params_len: usize) -> Result<(), u32> {
    let Some(m) = nv_rs_core::rmapi::server::control_info(cmd) else {
        return Err(ST_NOT_SUPPORTED);
    };
    if m.param_size as usize != params_len
        && nv_rs_core::rmapi::server::r620_resized_control(cmd) != Some(params_len as u32)
    {
        return Err(ST_INVALID_ARGUMENT);
    }
    // R620 makes CE_GET_LCE_SHIM_INFO a non-privileged query.
    let flags = if abi == GspAbiVersion::R620 && cmd == 0x2080_2a0c {
        0x149
    } else {
        m.flags
    };
    if flags & RMCTRL_INTERNAL != 0 {
        return Err(ST_NOT_SUPPORTED);
    }
    let admin = unsafe { nv_rs_os_capable_admin() };
    if flags & RMCTRL_PRIVILEGED != 0 && !admin {
        return Err(ST_INSUFFICIENT_PERMISSIONS);
    }
    // Stock RM runs with the resource server's access rights on (`serverConstruct`: bRsAccessEnabled), so the
    // PRIVILEGED_IF_RS_ACCESS_DISABLED flag (0x20) never applies; the control's access right is checked instead
    // (`rsAccessCheckRights`). The only right in 580.178.04's table is RS_ACCESS_NICE (mask 0x2), on five controls:
    // SET_INTERLEAVE_LEVEL of groups and channels and RUNLIST_SET_SCHED_POLICY (these carry 0x20), MAKE_REALTIME
    // and RESTART_RUNLIST. RM grants it to admin callers only (`g_rsAccessMetadata`: ALLOW_PRIVILEGED, checked at
    // every use).
    if m.access_right != 0 && !admin {
        return Err(ST_INSUFFICIENT_PERMISSIONS);
    }
    if flags & (RMCTRL_NON_PRIVILEGED | RMCTRL_PRIVILEGED | RMCTRL_INTERNAL) == 0 {
        return Err(ST_INSUFFICIENT_PERMISSIONS); // kernel-only
    }
    Ok(())
}

/// Convert the legacy device class list to the inline firmware control.
#[inline(never)]
pub(crate) fn class_list_v1(
    g: &mut Ga10xGpu,
    client: u32,
    device: u32,
    params: &mut [u8],
    nested: &mut [u8],
) -> u32 {
    let list_present = rd(params, 8) != 0 || rd(params, 12) != 0;
    let capacity = rd(params, 0) as usize;
    let v2 = scratch(804);
    let r = g.rm_control(client, device, 0x0080_0292, v2);
    if r != Ok(0) {
        return status(r);
    }
    let count = rd(v2, 0) as usize;
    if count > 200 {
        return ST_INVALID_STATE;
    }
    if list_present {
        if capacity == 0 || capacity > 200 || nested.len() != 4 * capacity {
            return ST_INVALID_ARGUMENT;
        }
        let copied = 4 * capacity.min(count);
        fw::copy(&mut nested[..copied], &v2[4..4 + copied]);
        if capacity < count {
            return nv_rs_core::rmapi::status::INVALID_PARAM_STRUCT.0;
        }
    }
    wr(params, 0, count as u32);
    0
}

#[inline(never)]
fn bus_info_v2(g: &mut Ga10xGpu, client: u32, subdevice: u32, params: &mut [u8]) -> u32 {
    let count = rd(params, 0) as usize;
    if count == 0 || count > 52 || params.len() != 420 {
        return ST_INVALID_ARGUMENT;
    }
    let result = g.rm_control(client, subdevice, 0x2080_1823, params);
    if result == Ok(0) && unsafe { nv_rs_ga10x_host_dma_coherent(g.pci) } {
        for info in params[4..4 + 8 * count].chunks_exact_mut(8) {
            if rd(info, 0) == 0x0b {
                // The firmware's PCIe view does not include the host's DMA
                // coherency. Linux establishes it for this device and our
                // host mappings support snooped CTXDMA and GPU page tables.
                wr(info, 4, rd(info, 4) | 0x5);
            }
        }
    }
    status(result)
}

#[inline(never)]
fn bus_info_v1(
    g: &mut Ga10xGpu,
    client: u32,
    subdevice: u32,
    params: &[u8],
    nested: &mut [u8],
) -> u32 {
    let count = rd(params, 0) as usize;
    if count == 0 || count > 52 || nested.len() != 8 * count {
        return ST_INVALID_ARGUMENT;
    }
    let v2 = scratch(420);
    wr(v2, 0, count as u32);
    fw::copy(&mut v2[4..], nested);
    let st = bus_info_v2(g, client, subdevice, v2);
    if st == 0 {
        fw::copy(nested, &v2[4..4 + 8 * count]);
    }
    st
}

/// NVKMS allocates its discovery handles in host RM. Run these queries on
/// the corresponding firmware device without exposing those internal handles.
#[inline(never)]
pub(crate) fn modeset_discovery(
    node: &Node,
    top: &[u8],
    params: &mut [u8],
    nested: &mut [u8],
) -> Option<u32> {
    use nv_rs_core::rmapi::gpu::Kind;
    let cmd = rd(top, 8);
    let (kind, size) = match cmd {
        0x0080_0201 => (Kind::Device, 16),
        0x0080_1e01 => (Kind::Device, 4),
        0x2080_0170 => (Kind::Subdevice, 340),
        0x2080_1802 => (Kind::Subdevice, 16),
        0x2080_3d01 => (Kind::Subdevice, 4),
        _ => return None,
    };
    if params.len() != size {
        return Some(ST_INVALID_ARGUMENT);
    }
    let entry = node.classes.find(rd(top, 0), rd(top, 4))?;
    if entry.kind != kind {
        return None;
    }
    let g = ga10x::get(entry.gpu_id)?;
    if cmd == 0x2080_3d01 {
        return Some(g.gc6_blocker(rd(params, 0)));
    }
    if cmd == 0x0080_1e01 {
        unsafe extern "C" {
            fn nv_rs_pci_is_console_gpu(pci: *mut core::ffi::c_void) -> bool;
        }
        // There is no Linux boot console on a secondary GPU. Its
        // console save/restore requests have no state to change.
        if !unsafe { nv_rs_pci_is_console_gpu(g.pci) } {
            return Some(if (1..=3).contains(&rd(params, 0)) {
                0
            } else {
                ST_INVALID_ARGUMENT
            });
        }
        return None;
    }
    let info = &g.mem.info;
    if kind == Kind::Device {
        return Some(class_list_v1(g, info.client, info.device, params, nested));
    }
    if cmd == 0x2080_1802 {
        return Some(bus_info_v1(g, info.client, info.subdevice, params, nested));
    }
    let r = g.rm_control(info.client, info.subdevice, cmd, params);
    if r == Ok(0) {
        objs::kernel_view(g, cmd, params);
    }
    Some(status(r))
}

pub(crate) fn modeset_display_object(client: u32, object: u32) -> bool {
    find(client, object).is_some_and(|m| matches!(m.class, 0x73 | 0xc670))
}

pub(crate) fn modeset_display_parent(client: u32, object: u32, class: u32) -> bool {
    let parent_class = match class {
        0x73 | 0xc670 => 0x80,
        0xc671 => 0x2080,
        0xc673 => 0xc670,
        class if is_modeset_channel(class) => 0xc670,
        _ => return false,
    };
    find(client, object).is_some_and(|m| m.class == parent_class)
}

pub(crate) fn is_modeset_channel(class: u32) -> bool {
    matches!(class, 0xc67a | 0xc67b | 0xc67d | 0xc67e)
}

/// GA10x NVDISPLAY DMA channels use a one-page NISO push buffer. The
/// physical RM gets its DMA address through INTERNAL_DISPLAY_CHANNEL_PUSHBUFFER.
#[inline(never)]
fn modeset_channel(
    node: &Node,
    channel: Mirror,
    params: &mut [u8],
) -> Result<(), u32> {
    use nv_rs_core::rmapi::{memory::Backing, status};

    let is_dma = channel.class != 0xc67a;
    let (expected, control_offset) = if is_dma { (40, 16) } else { (16, 8) };
    if params.len() != expected || (is_dma && rd(params, 28) != 0) {
        return Err(ST_INVALID_ARGUMENT);
    }
    let registers = node.classes.memory.find(channel.client, channel.object)
        .ok_or(status::INVALID_OBJECT_HANDLE.0)?;
    let Backing::Register { offset: reg_offset, bytes, .. } = registers.backing else {
        return Err(ST_INVALID_STATE);
    };
    let control = crate::rmapi_node::modeset_register_window(channel.gpu, reg_offset, bytes)?;
    let g = ga10x::get(channel.gpu).ok_or(status::INVALID_DEVICE.0)?;
    crate::ga10x_display::Display::init(g).map_err(|_| ST_INVALID_STATE)?;
    // NV2080_CTRL_INTERNAL_DISPLAY_CHANNEL_PUSHBUFFER_PARAMS (R620).
    let mut pb = [0; 56];
    wr(&mut pb, 28, channel.class);
    wr(&mut pb, 32, rd(params, 0)); // channelInstance
    if is_dma {
        let dma = modeset_context_dma(node, channel.gpu, channel.client, rd(params, 4))?;
        let pages = dma.allocation.ok_or(ST_NOT_SUPPORTED)?;
        if dma.limit != 0xfff {
            return Err(ST_INVALID_ARGUMENT);
        }
        g.display.pin_push_buffer(channel.client, channel.object, modeset_channel_number(reg_offset), pages)?;
        let cache_snoop = u32::from(dma.flags & (1 << 28) == 0); // NVOS03_FLAGS_CACHE_SNOOP
        wr(&mut pb, 0, 1); // ADDR_SYSMEM
        let _ = fw::wr64(&mut pb, 8, dma.address);
        let _ = fw::wr64(&mut pb, 16, dma.limit);
        wr(&mut pb, 24, cache_snoop);
        pb[36] = 1; // valid
        wr(&mut pb, 40, 2 + cache_snoop); // PHYS_PCI / PHYS_PCI_COHERENT
        wr(&mut pb, 48, rd(params, 32)); // subDeviceId
    }
    let (client, subdevice) = (g.mem.info.client, g.mem.info.subdevice);
    let result = g.rm_control(client, subdevice, 0x2080_0a58, &mut pb);
    let st = status(result);
    trace(b"display pushbuffer (client, class, object, status)\0", channel.client, channel.class, channel.object, st);
    if st != 0 {
        if result.is_ok() {
            g.display.release_push_buffer(channel.client, Some(channel.object));
        }
        return Err(st);
    }

    // The pControl field is the host BAR0 pointer returned to NVKMS.
    // Leave the firmware copy zeroed; GSP has its own register mapping.
    let mut alloc = [0; 40];
    let alloc = &mut alloc[..expected];
    fw::copy(alloc, params);
    let _ = fw::wr64(alloc, control_offset, 0);
    let st = status(g.rm_alloc(channel.client, channel.parent, channel.object, channel.class, alloc));
    trace(b"display channel allocate (client, class, object, status)\0", channel.client, channel.class, channel.object, st);
    if st != 0 {
        pb[36] = 0;
        if g.rm_control(client, subdevice, 0x2080_0a58, &mut pb) == Ok(0) {
            g.display.release_push_buffer(channel.client, Some(channel.object));
        }
        return Err(st);
    }
    record(g, channel)?;
    let _ = fw::wr64(params, control_offset, control);
    Ok(())
}

fn modeset_channel_number(offset: u64) -> u32 {
    if offset == 0x68_0000 { 0 } else { (offset >> 12) as u32 - 0x68f }
}

#[inline(never)]
fn modeset_context_dma(node: &Node, gpu: u32, client: u32, context: u32)
    -> Result<crate::ga10x_display::DmaSource, u32>
{
    use crate::ga10x_display::DmaSource;
    use nv_rs_core::rmapi::{gpu::Kind, memory::Backing, status};
    let ctx = node.classes.find(client, context).ok_or(status::INVALID_OBJECT_HANDLE.0)?;
    let Kind::ContextDma { offset, limit, flags } = ctx.kind else {
        return Err(status::INVALID_OBJECT_HANDLE.0);
    };
    let memory = node.classes.memory.find(client, ctx.instance).ok_or(status::INVALID_OBJECT_HANDLE.0)?;
    if ctx.gpu_id != gpu || memory.gpu != gpu || offset & 0xfff != 0
        || offset.checked_add(limit).is_none_or(|end| end >= memory.size)
    {
        return Err(ST_INVALID_ARGUMENT);
    }
    match memory.backing {
        Backing::System { pages, .. } if limit <= 0xfff => {
            let mut address = 0;
            let st = unsafe { nv_rs_rmapi_os_page_dma(gpu, pages, offset >> 12, &mut address) };
            if st != 0 {
                return Err(st);
            }
            Ok(DmaSource { allocation: Some(pages), address, limit, flags })
        }
        // NVKMS unbinds the ContextDma before releasing its VRAM surface.
        // An unspecified PTE kind requires a pitched backing here.
        Backing::Video { offset: base, pte_kind, .. }
            if pte_kind == 0 || (flags >> 16) & 3 != 0 =>
        {
            let address = base.checked_add(offset).ok_or(status::INVALID_ADDRESS.0)?;
            Ok(DmaSource { allocation: None, address, limit, flags })
        }
        _ => Err(ST_NOT_SUPPORTED),
    }
}

#[inline(never)]
pub(crate) fn modeset_display_ctxdma(node: &Node, top: &[u8], params: &[u8]) -> Option<u32> {
    use nv_rs_core::rmapi::{memory::Backing, status};

    let command = rd(top, 8);
    if !matches!(command, 0x20102 | 0x20103) || params.len() != 4 {
        return None;
    }
    let (client, context, channel) = (rd(top, 0), rd(top, 4), rd(params, 0));
    let mirror = find(client, channel).filter(|m| is_modeset_channel(m.class))?;
    let g = ga10x::get(mirror.gpu)?;
    if command == 0x20103 {
        return Some(if g.display.unbind(&g.mem, client, Some(channel), Some(context)) {
            0
        } else {
            ST_INVALID_STATE
        });
    }
    let mut bind = || {
        let registers = node.classes.memory.find(client, channel).ok_or(status::INVALID_OBJECT_HANDLE.0)?;
        let Backing::Register { offset, .. } = registers.backing else {
            return Err(ST_INVALID_STATE);
        };
        let number = modeset_channel_number(offset);
        let dma = modeset_context_dma(node, mirror.gpu, client, context)?;
        Ok(g.display.bind(&g.mem, client, channel, number, context, dma))
    };
    Some(bind().unwrap_or_else(|status| status))
}

/// The NVKMS ContextDma owns its bindings even if it is freed before the channel.
pub(crate) fn modeset_context_free(node: &Node, owner: u64, top: &[u8]) {
    use nv_rs_core::rmapi::gpu::Kind;
    let (client, context) = (rd(top, 0), rd(top, 8));
    if node.server.client_owner(client) != Some(owner) {
        return;
    }
    if let Some(entry) = node.classes.find(client, context) {
        // NVOS00's parent field is ignored by RM. Use the live resource to
        // release its display bindings before its handle can be reused.
        if matches!(entry.kind, Kind::ContextDma { .. }) {
            if let Some(g) = ga10x::get(entry.gpu_id) {
                g.display.unbind(&g.mem, client, None, Some(context));
            }
        }
    }
}

/// The display object belongs to the modeset kernel client. Forward only
/// inline controls, since physical RM can't dereference host pointers.
#[inline(never)]
pub(crate) fn modeset_display_control(top: &[u8], params: &mut [u8]) -> Option<u32> {
    let (client, object, cmd) = (rd(top, 0), rd(top, 4), rd(top, 8));
    let m = find(client, object)?;
    if !(m.class == 0x73 && cmd >> 16 == 0x73
        || m.class == 0xc670 && matches!(cmd, 0x5070_0709 | 0xc370_0104 | 0xc370_0201 | 0xc370_0901))
        || has_host_pointer(cmd)
    {
        return None;
    }
    let g = ga10x::get(m.gpu)?;
    Some(status(g.rm_control(client, object, cmd, params)))
}

#[inline(never)]
fn semaphore_channel(
    node: &mut Node, owner: u64, client: u32, surface: u32, params: &[u8], bind: bool,
) -> nv_rs_abi::NvStatus {
    use nv_rs_core::rmapi::{gpu::Kind, status};
    if node.server.client_owner(client) != Some(owner) {
        return status::INVALID_CLIENT;
    }
    if params.len() != 40 || rd(params, 4) > 8 {
        return status::INVALID_ARGUMENT;
    }
    let Some(entry) = node.classes.find(client, surface).filter(|entry| entry.kind == Kind::SemaphoreSurface) else {
        return status::INVALID_OBJECT;
    };
    let channel = rd(params, 0);
    let Some(g) = ga10x::get(entry.gpu_id) else {
        return status::INVALID_DEVICE;
    };
    if objs::channel_chid(g, client, channel).is_none() {
        return status::INVALID_OBJECT_HANDLE;
    }
    let mut slots = 0;
    for i in 0..rd(params, 4) as usize {
        let Some(mask) = crate::ga10x_events::semaphore_notifier_mask(g, rd(params, 8 + i * 4)) else {
            return status::NOT_SUPPORTED;
        };
        slots |= mask;
    }
    let st = node.classes.bind_semaphore_channel(client, surface, channel, slots, bind);
    if st == status::OK && bind && slots != 0 {
        crate::ga10x_events::arm(g);
    }
    st
}

/// Ampere compute objects expose a GPU-only scheduler message page. Its
/// physical-address field is ignored by this PTE kind; stock RM puts the
/// owning channel's ID there for diagnostics.
#[inline(never)]
fn compute_message_page(g: &mut Ga10xGpu, client: u32, object: u32) -> Option<nv_rs_core::rmapi::memory::Backing> {
    use nv_rs_core::{gpu::chip_arch::ArchFamily, rmapi::memory::Backing};
    let m = find(client, object)?;
    if m.gpu != g.gpu_id || !matches!(m.class, 0xc6c0 | 0xc7c0)
        || g.boot_id().arch_family() != Some(ArchFamily::Ampere)
    {
        return None;
    }
    let chid = objs::channel_chid(g, client, m.parent)?;
    Some(Backing::Video { offset: u64::from(chid) << 12, bytes: 0x1000, page: 0x1000, pte_kind: 0x0f })
}

#[inline(never)]
fn dynamic_dma_address(
    node: &Node, g: &Ga10xGpu, client: u32, space: u32, root: u64,
    range: nv_rs_core::rmapi::memory::Extent, length: u64, page: u64,
) -> Option<u64> {
    use nv_rs_core::rmapi::vaspace::{GSP_GR_VA_END, GSP_SERVER_VA_START};
    let mut start = fw::align_up(range.base, page);
    while let Some(end) = start.checked_add(length).filter(|&end| end - 1 <= range.last) {
        let reserved = if start < GSP_GR_VA_END && end > GSP_SERVER_VA_START {
            GSP_GR_VA_END
        } else {
            start
        };
        let window = node.classes.memory.virtual_overlap_end(client, space, start, end);
        let live = objs::dma_overlap_end(g, root, start, length);
        let next = reserved.max(window).max(live);
        if next <= start {
            return Some(start);
        }
        start = fw::align_up(next, page);
    }
    None
}

#[inline(never)]
fn map_client_dma(
    node: &Node, g: &mut Ga10xGpu, top: &mut [u8],
) -> nv_rs_abi::NvStatus {
    use nv_rs_core::rmapi::{memory::Backing, status};
    let (client, device, dma, memory) = (rd(top, 0), rd(top, 4), rd(top, 8), rd(top, 12));
    let (size, backing) = match node.classes.memory.find(client, memory) {
        Some(memory) if memory.gpu == g.gpu_id => (memory.size, memory.backing),
        Some(_) => return status::INVALID_DEVICE,
        None => match compute_message_page(g, client, memory) {
            Some(backing) => (0x1000, backing),
            None => return status::OBJECT_NOT_FOUND,
        },
    };
    let (space, range, virtual_kind) = if let Some(target) = node.classes.memory.find(client, dma) {
        if target.gpu != g.gpu_id {
            return status::INVALID_DEVICE;
        }
        let Backing::Virtual { space, range: Some(range), pte_kind, .. } = target.backing else {
            return status::NOT_SUPPORTED;
        };
        (space, range, Some(pte_kind))
    } else {
        use nv_rs_core::rmapi::gpu::Kind;
        let Some(target) = node.classes.find(client, dma)
            .filter(|target| target.parent == device && target.gpu_id == g.gpu_id) else {
            return status::OBJECT_NOT_FOUND;
        };
        if target.kind != Kind::VirtualDmaRange {
            return status::NOT_SUPPORTED;
        }
        let Some((space, range)) = node.classes.dma_window(client, dma) else {
            return status::INVALID_STATE;
        };
        (space, range, None)
    };
    let (Ok(offset), Ok(length), Ok(requested)) = (fw::rd64(top, 16), fw::rd64(top, 24), fw::rd64(top, 48)) else {
        return status::INVALID_ARGUMENT;
    };
    let flags = rd(top, 32);
    let kind_from_va = flags & 8 != 0; // NVOS46_FLAGS_PAGE_KIND_VIRTUAL
    if kind_from_va && virtual_kind.is_none() {
        return status::NOT_SUPPORTED;
    }
    let page = match flags & 0xf00 {
        0 if kind_from_va && matches!(backing, Backing::Video { page: 0x10000, .. })
            && (offset | length | range.base) & 0xffff == 0
            && node.classes.space(client, space).is_some_and(|vas| vas.big_page == 0x10000) => 0x10000,
        0 | 0x100 => 0x1000,
        0x200 if node.classes.space(client, space).is_some_and(|vas| vas.big_page == 0x10000)
            && matches!(backing, Backing::Video { .. }) => 0x10000,
        _ => return status::NOT_SUPPORTED,
    };
    let big = page == 0x10000;
    let fixed = flags & 0x8000 != 0;
    let snoop = flags & 0x10 != 0; // NVOS46_FLAGS_CACHE_SNOOP_ENABLE
    let cache_policy = (flags >> 17) & 3; // NVOS46_FLAGS_GPU_CACHEABLE
    // FORCE_COMPRESSED_MAP only changes the kind of a compressed physical
    // allocation. Host-managed VRAM allocations have no compression tags.
    let force_compressed_map = 1 << 30;
    if flags & !(0x68338 | force_compressed_map) != 0 || rd(top, 36) != 0 || cache_policy == 3
        || (snoop && !matches!(backing, Backing::System { .. }))
    {
        return status::NOT_SUPPORTED;
    }
    if length == 0 {
        return status::INVALID_ARGUMENT;
    }
    let root = if matches!(space, 0 | u32::MAX) {
        match objs::default_vas_root(g, client, device) {
            Ok((0, root)) => root,
            Ok((code, _)) => return nv_rs_abi::NvStatus(code),
            Err(_) => return status::INVALID_STATE,
        }
    } else {
        let Some(root) = objs::vas_root(g, client, space) else {
            return status::NOT_SUPPORTED;
        };
        root
    };
    let Some(span) = length.checked_add(page - 1).map(|size| size & !(page - 1)) else {
        return status::INVALID_ARGUMENT;
    };
    let address = if virtual_kind.is_none() && !fixed {
        dynamic_dma_address(node, g, client, space, root, range, span, page)
    } else if fixed || (range.base..=range.last).contains(&requested) {
        Some(requested)
    } else {
        range.base.checked_add(requested)
    };
    let Some(va) = address else {
        return status::INVALID_ADDRESS;
    };
    if va < range.base || (offset | va) & (page - 1) != 0
        || offset.checked_add(length).is_none_or(|end| end > size)
        || va.checked_add(span).is_none_or(|end| end - 1 > range.last)
        || (va < nv_rs_core::rmapi::vaspace::GSP_GR_VA_END
            && va + span > nv_rs_core::rmapi::vaspace::GSP_SERVER_VA_START)
    {
        return status::INVALID_ARGUMENT;
    }
    if objs::dma_overlap_end(g, root, va, span) != va {
        return status::IN_USE;
    }
    let Some(slot) = objs::dma_mapping_slot(g) else {
        return status::NO_MEMORY;
    };
    let volatile = match cache_policy {
        1 => false,
        2 => true,
        _ => match backing {
            Backing::System { gpu_cacheable, .. } => !gpu_cacheable,
            _ => false,
        },
    };
    let mut mapped = 0;
    while mapped < span {
        let (pa, system, kind) = match backing {
            Backing::System { pages, .. } => {
                let mut address = 0;
                if unsafe { nv_rs_rmapi_os_page_dma(g.gpu_id, pages, (offset + mapped) >> 12, &mut address) } != 0 {
                    break;
                }
                (address, true, 0)
            }
            Backing::Video { offset: base, pte_kind, .. } => (base + offset + mapped, false, pte_kind),
            _ => return status::NOT_SUPPORTED,
        };
        let kind = ga10x_pte_kind(if kind_from_va { virtual_kind.unwrap_or(0) } else { kind });
        if mapped == 0 && (kind != 0 || cache_policy != 0) {
            trace(b"DMA page format (VA lo, VA hi, page, PTE kind)\0",
                va as u32, (va >> 32) as u32, page as u32, u32::from(kind));
        }
        let aperture = if system { 2 } else { 0 };
        let pte = (pa >> 4) | 1 | (aperture << 1) | (u64::from(volatile) << 3)
            | (u64::from(kind) << 56);
        if pa & (page - 1) != 0
            || g.mem.map_client_page(root, va + mapped, pte, big).is_err()
        {
            break;
        }
        mapped += page;
    }
    if mapped != span || g.mem.tlb_invalidate(root).is_err() {
        for offset in (0..mapped).step_by(page as usize) {
            g.mem.unmap_client_page(root, va + offset, big);
        }
        if mapped != 0 && g.mem.tlb_invalidate(root).is_err() {
            objs::set_dma_mapping(g, slot, objs::DmaMapping {
                client, device, dma, memory, root, address: va, size: mapped, big,
            });
        }
        return status::INVALID_STATE;
    }
    objs::set_dma_mapping(g, slot, objs::DmaMapping {
        client, device, dma, memory, root, address: va, size: length, big,
    });
    let _ = fw::wr64(top, 48, va);
    status::OK
}

#[inline(never)]
fn unmap_client_dma(node: &Node, g: &mut Ga10xGpu, top: &[u8]) -> nv_rs_abi::NvStatus {
    use nv_rs_core::rmapi::{memory::Backing, status};

    let (client, device, target, memory) = (rd(top, 0), rd(top, 4), rd(top, 8), rd(top, 12));
    let (Ok(address), Ok(size)) = (fw::rd64(top, 24), fw::rd64(top, 32)) else {
        return status::INVALID_ARGUMENT;
    };
    let result = objs::unmap_dma(g, client, device, target, memory, address, size);
    if result != status::OBJECT_NOT_FOUND || memory != 0 || size == 0 {
        return result;
    }
    // Unmapping an unbacked tile in a sparse reservation leaves a hole.
    // A regular VA object's missing mapping still returns OBJECT_NOT_FOUND.
    let Some(target) = node.classes.memory.find(client, target).filter(|target| target.gpu == g.gpu_id) else {
        return result;
    };
    let Backing::Virtual { space, range: Some(range), sparse: true, .. } = target.backing else {
        return result;
    };
    let root = objs::vas_root(g, client, if space == 0 { device } else { space });
    if (address | size) & 0xfff != 0 || address < range.base
        || address.checked_add(size - 1).is_none_or(|last| last > range.last)
    {
        return status::INVALID_ARGUMENT;
    }
    if root.is_some_and(|root| objs::dma_overlap_end(g, root, address, size) == address) {
        return status::OK;
    }
    result
}

#[inline(never)]
fn dma_escape(node: &Node, owner: u64, escape: u32, top: &mut [u8]) -> Option<i32> {
    let client = rd(top, 0);
    let device = rd(top, 4);
    let dev = find(client, device).filter(|dev| dev.class == 0x80)?;
    let g = ga10x::get(dev.gpu)?;
    let result = if node.server.client_owner(client) != Some(owner) {
        nv_rs_core::rmapi::status::INVALID_CLIENT
    } else if escape == 0x57 {
        map_client_dma(node, g, top)
    } else {
        unmap_client_dma(node, g, top)
    };
    wr(top, if escape == 0x57 { 56 } else { 40 }, result.0);
    Some(0)
}

/// Before native execution: a control aimed at a mirrored object goes to GSP-RM, or is answered here when it is the
/// kernel side's own. `Some(ioctl result)` when handled.
#[inline(never)]
pub(crate) fn pre(
    node: &mut Node,
    owner: u64,
    escape: u32,
    top: &mut [u8],
    params: &mut [u8],
    nested: &mut [u8],
) -> Option<i32> {
    if escape == 0x57 && top.len() == 64 || escape == 0x58 && top.len() == 48 {
        return dma_escape(node, owner, escape, top);
    }
    if escape == 0x29 && top.len() >= 16 {
        // NVOS00: hRoot, hObjectParent, hObjectOld, status
        let (client, object) = (rd(top, 0), rd(top, 8));
        if node.server.client_owner(client) == Some(owner) {
            let mut failed = false;
            ga10x::each_active(|g| {
                failed |= objs::unmap_dma_for_object(g, client, object).is_err();
            });
            if failed {
                wr(top, 12, ST_INVALID_STATE);
                return Some(0);
            }
        }
        if object != client && find(client, object).is_none() {
            if let Some(st) = free_memory_users(client, owner, object) {
                wr(top, 12, st);
                return Some(0);
            }
        }
        return None;
    }
    if escape != 0x2a || top.len() < 32 {
        return None;
    }
    let (client, object, cmd) = (rd(top, 0), rd(top, 4), rd(top, 8));
    if matches!(cmd, 0x00da_0002 | 0x00da_0006) {
        let st = semaphore_channel(node, owner, client, object, params, cmd == 0x00da_0002);
        wr(top, 28, st.0);
        return Some(0);
    }
    let m = find(client, object)?;
    // the caller must own the client (nvdriver's server answers otherwise)
    if find_root(m.gpu, client).is_none_or(|r| r.owner != owner) {
        trace(
            b"control on another file's client: nvdriver's (object, command)\0",
            object,
            cmd,
            0,
            0,
        );
        return None;
    }
    let g = ga10x::get(m.gpu)?;
    if let Err(st) = validate(g.wire_abi(), cmd, params.len()) {
        if st == ST_NOT_SUPPORTED && nv_rs_core::rmapi::server::control_info(cmd).is_none() {
            trace(
                b"control unknown to the tables: nvdriver's (object, command)\0",
                object,
                cmd,
                0,
                0,
            );
            return None; // a command the tables do not know: nvdriver's own answer
        }
        wr(top, 28, st);
        trace(
            b"control refused (object, command, status)\0",
            object,
            cmd,
            st,
            0,
        );
        return Some(0);
    }
    // These deprecated device queries use a host pointer. Their inline
    // counterparts call the same capability helpers in NVIDIA RM.
    if let Some((inline_cmd, bytes, wire_size)) =
        nv_rs_core::rmapi::ctrl_ext3::device_caps_inline(cmd)
    {
        if m.class != 0x80 {
            return None;
        }
        let st = if rd(params, 0) as usize != bytes {
            ST_INVALID_ARGUMENT
        } else if nested.len() != bytes {
            if cmd == 0x0080_1102 {
                ST_INVALID_ARGUMENT
            } else {
                ST_INVALID_POINTER
            }
        } else {
            let v2 = scratch(wire_size);
            let r = g.rm_control(client, object, inline_cmd, v2);
            if r == Ok(0) {
                fw::copy(nested, &v2[..bytes]);
            }
            status(r)
        };
        wr(top, 28, st);
        return Some(0);
    }
    match cmd {
        0x2080_0123 if m.class == 0x2080 => {
            let v2 = scratch(340);
            let mut st = status(g.rm_control(client, object, 0x2080_0170, v2));
            if st == 0 {
                objs::kernel_view(g, 0x2080_0170, v2);
                let count = rd(v2, 0);
                if count > 84 {
                    st = ST_INVALID_STATE;
                } else if fw::rd64(params, 8) == Ok(0) {
                    wr(params, 0, count);
                } else {
                    let bytes = count as usize * 4;
                    if rd(params, 0) < count || nested.len() < bytes {
                        st = 2; // NV_ERR_BUFFER_TOO_SMALL
                    } else {
                        fw::copy(&mut nested[..bytes], &v2[4..4 + bytes]);
                        wr(params, 0, count);
                    }
                }
            }
            wr(top, 28, st);
            return Some(0);
        }
        0x2080_2a03 if m.class == 0x2080 && g.wire_abi() == GspAbiVersion::R620 => {
            let ce = Ga10xGpu::copy_engine_index(rd(params, 0))
                .filter(|&index| index < 64 && g.copy_engine_available(index));
            let st = match ce {
                Some(index) => {
                    let caps = scratch(0x88);
                    let st = status(g.rm_control(client, object, 0x2080_2a0b, caps));
                    if st == 0 {
                        objs::kernel_view(g, 0x2080_2a0a, caps);
                        let offset = index as usize * 2;
                        fw::copy(&mut params[4..6], &caps[offset..offset + 2]);
                    }
                    st
                }
                None => ST_NOT_SUPPORTED,
            };
            wr(top, 28, st);
            return Some(0);
        }
        0x0080_0201 if m.class == 0x80 => {
            wr(top, 28, class_list_v1(g, client, object, params, nested));
            return Some(0);
        }
        0x2080_1802 if m.class == 0x2080 => {
            wr(top, 28, bus_info_v1(g, client, object, params, nested));
            return Some(0);
        }
        0x2080_1823 if m.class == 0x2080 => {
            wr(top, 28, bus_info_v2(g, client, object, params));
            return Some(0);
        }
        0x2080_1702 if unsafe { nv_rs_ga10x_route_trace() } => {
            objs::trace_gr_progress(g, client);
        }
        // NV2080_CTRL_CMD_FB_GET_INFO uses the same indices as its inline V2
        // counterpart; client heap indices still come from the host allocator.
        0x2080_1301 => {
            if m.class != 0x2080 {
                return None;
            }
            let n = rd(params, 0) as usize;
            if n == 0 || n > 128 || nested.len() != n * 8 {
                wr(top, 28, ST_INVALID_ARGUMENT);
                return Some(0);
            }
            let v2 = scratch(1028);
            wr(v2, 0, n as u32);
            fw::copy(&mut v2[4..], nested);
            let st = match g.rm_control(client, object, 0x2080_1303, v2) {
                Ok(0) => match patch_fb_info_v2_heap(g, node, m.gpu, v2) {
                    Ok(()) => {
                        fw::copy(nested, &v2[4..4 + n * 8]);
                        0
                    }
                    Err(st) => st,
                },
                r => status(r),
            };
            wr(top, 28, st);
            return Some(0);
        }
        // The work-submit token is written by the host RM.
        0xc36f_010a if is_gsp_channel_class(m.class) && params.len() == 4 => {
            let st = objs::set_work_submit_token_index(g, client, object, rd(params, 0));
            wr(top, 28, st.0);
            return Some(0);
        }
        // NVC36F_CTRL_CMD_GPFIFO_GET_WORK_SUBMIT_TOKEN
        0xc36f_0108 if is_gsp_channel_class(m.class) && params.len() >= 4 => {
            if let Some(token) = objs::work_submit_token(g, client, object) {
                wr(params, 0, token);
                wr(top, 28, 0);
                trace(
                    b"kernel-side: work submit token (channel, token)\0",
                    object,
                    token,
                    0,
                    0,
                );
                return Some(0);
            }
            trace(
                b"kernel-side: no work submit token (channel)\0",
                object,
                0,
                0,
                0,
            );
        }
        // NV0080_CTRL_CMD_FIFO_GET_CHANNELLIST: the ChIDs of the listed channels (nvdriver's adapter gives the handle
        // list as nested words and takes the ChIDs back in place); GA10x channels are the kernel side's
        0x0080_170d if m.class == 0x80 && params.len() >= 4 => {
            let count = rd(params, 0) as usize;
            if count == 0 || nested.len() < count * 4 {
                trace(
                    b"channel list: no nested handles (count, nested bytes)\0",
                    count as u32,
                    nested.len() as u32,
                    0,
                    0,
                );
                return None;
            }
            for i in 0..count {
                let h = rd(nested, 4 * i);
                wr(
                    nested,
                    4 * i,
                    objs::channel_chid(g, client, h).unwrap_or(u32::MAX),
                );
            }
            wr(top, 28, 0);
            trace(
                b"kernel-side: channel list (count, first ChID)\0",
                count as u32,
                rd(nested, 0),
                0,
                0,
            );
            return Some(0);
        }
        // NV2080_CTRL_CMD_GR_GET_CTX_BUFFER_SIZE: the sum of the channel's context buffers
        0x2080_1218 if params.len() >= 16 => {
            let (mut ids, mut pa, mut size) = ([0u32; 12], [0u64; 12], [0u64; 12]);
            if let Some((_, _, n)) =
                objs::channel_info(g, client, rd(params, 0), &mut ids, &mut pa, &mut size)
            {
                let total: u64 = size[..n].iter().sum();
                wr(params, 8, total as u32);
                wr(params, 12, (total >> 32) as u32);
                wr(top, 28, 0);
                trace(
                    b"kernel-side: context buffer size (channel, bytes)\0",
                    rd(params, 0),
                    total as u32,
                    0,
                    0,
                );
                return Some(0);
            }
        }
        // NV2080_CTRL_CMD_TIMER_GET_GPU_CPU_TIME_CORRELATION_INFO: GSP-RM cannot read the CPU's clocks
        0x2080_0406 => {
            if let Some(st) = objs::time_correlation(g, params) {
                wr(top, 28, st);
                return Some(0);
            }
        }
        // The device query uses the default route. The subdevice query
        // supplies its route. Both use inline {index, data} pairs on the wire.
        0x0080_1104 | 0x2080_1201 => {
            let device = cmd == 0x0080_1104;
            let (max, route) = if g.wire_abi() == GspAbiVersion::R620 {
                (63, 512)
            } else {
                (58, 472)
            };
            let count = rd(params, 0) as usize;
            let n = if device { count.min(max) } else { count };
            if n == 0 || n > max || nested.len() < n * 8 {
                wr(top, 28, ST_INVALID_ARGUMENT);
                return Some(0);
            }
            let v2 = scratch(route + 16);
            wr(v2, 0, n as u32);
            for i in 0..n {
                wr(v2, 4 + i * 8, rd(nested, i * 8));
            }
            if !device {
                fw::copy(&mut v2[route..], &params[16..32]);
            }
            let inline_cmd = if device { 0x0080_1110 } else { 0x2080_1228 };
            let r = g.rm_control(client, object, inline_cmd, v2);
            if r == Ok(0) {
                for i in 0..n {
                    wr(nested, i * 8 + 4, rd(v2, 4 + i * 8 + 4));
                }
            }
            wr(top, 28, status(r));
            trace(
                b"control GR_GET_INFO (object, count, status)\0",
                object,
                n as u32,
                status(r),
                0,
            );
            return Some(0);
        }
        _ => {}
    }
    if !nested.is_empty() || has_host_pointer(cmd) {
        trace(
            b"control with user pointers: nvdriver's (object, command)\0",
            object,
            cmd,
            0,
            0,
        );
        return None; // other controls with user pointers: nvdriver's own
    }
    // R620 builds the device-visible CE response in host RM. Fetch the
    // underlying physical capabilities, then fill the host fields below.
    let wire_cmd = if cmd == 0x2080_2a0a && g.wire_abi() == GspAbiVersion::R620 {
        0x2080_2a0b
    } else {
        cmd
    };
    let r = g.rm_control(client, object, wire_cmd, params);
    trace(
        b"control -> GSP-RM (object, command, size, status)\0",
        object,
        cmd,
        params.len() as u32,
        err(r),
    );
    // Only fall back to nvdriver's native server when GSP-RM explicitly reports NOT_SUPPORTED
    // (or a transport error occurs); return real GSP-RM status codes (e.g. INVALID_ARGUMENT) directly.
    match r {
        Ok(0) => {}
        Ok(ST_NOT_SUPPORTED) | Err(_) => return None,
        Ok(st) => {
            wr(top, 28, st);
            return Some(0);
        }
    }
    if cmd == 0x2080_0170 || cmd == 0x2080_2a0a {
        // answers NVIDIA's kernel side shapes from GSP-RM's (the engines it exposes, CE roles)
        objs::kernel_view(g, cmd, params);
    } else if cmd == 0x2080_1303 && params.len() >= 4 {
        // NV2080_CTRL_CMD_FB_GET_INFO_V2: client VRAM lives in the kernel-side heap, so
        // HEAP_SIZE (0x09), LARGEST_FREE_REGION_SIZE_KB (0x12), and HEAP_FREE (0x16)
        // must come from `Node`'s VRAM allocator.
        if let Err(st) = patch_fb_info_v2_heap(g, node, m.gpu, params) {
            wr(top, 28, st);
            return Some(0);
        }
    }
    wr(top, 28, 0);
    Some(0)
}

/// Embedded RMAPI buffers in NVIDIA's R620 `embedded_param_copy.c`.
/// Each needs an explicit wire translation or kernel-side implementation.
fn has_host_pointer(cmd: u32) -> bool {
    matches!(
        cmd,
        0x0000_0127 | 0x0000_0130 | 0x0000_0602 | 0x0041_0110 | 0x0073_0120
            | 0x0080_0201 | 0x0080_170d | 0x0080_180f | 0x2080_0122 | 0x2080_0123
            | 0x2080_0124 | 0x2080_016e | 0x2080_01e8 | 0x2080_01f2 | 0x2080_0610
            | 0x2080_0802 | 0x2080_0803 | 0x2080_0806 | 0x2080_1336 | 0x2080_2204
            | 0x2080_2402 | 0x2080_2a01 | 0x402c_0102 | 0x402c_0105 | 0x83de_0315
            | 0x83de_0316 | 0x83de_0326 | 0x83de_0327 | 0xa083_0103 | 0xa0bc_0101
            | 0xb06f_010c | 0xb06f_010d
    )
}

/// Overrides client-VRAM heap indices (`HEAP_SIZE` 0x09, `LARGEST_FREE_REGION_SIZE_KB` 0x12,
/// `HEAP_FREE` 0x16) in a `0x2080_1303` (`NV2080_CTRL_CMD_FB_GET_INFO_V2`) reply using the
/// kernel-side client heap `[heap_base, client_last]` and `Node`'s live video-memory accounting.
#[inline(never)]
fn patch_fb_info_v2_heap(
    g: &Ga10xGpu,
    node: &mut Node,
    gpu_id: u32,
    params: &mut [u8],
) -> Result<(), u32> {
    let count = (rd(params, 0) as usize).min(128);
    if params.len() < 4 + count * 8 {
        return Ok(());
    }
    let mut needs_total = false;
    let mut needs_free = false;
    let mut needs_largest_free = false;
    for i in 0..count {
        match rd(params, 4 + i * 8) {
            0x09 => needs_total = true,
            0x12 => needs_largest_free = true,
            0x16 => needs_free = true,
            _ => {}
        }
    }
    if !needs_total && !needs_free && !needs_largest_free {
        return Ok(());
    }
    let region = nv_rs_core::rmapi::memory::Extent {
        base: g.mem.info.heap_base,
        last: g.mem.client_last,
    };
    let total = if region.base <= region.last {
        region.last.saturating_sub(region.base).saturating_add(1)
    } else {
        0
    };
    let total_kib = (total >> 10).min(u64::from(u32::MAX)) as u32;
    let (free_kib, largest_free_kib) = if needs_free || needs_largest_free {
        let (used, largest_free) = node
            .classes
            .memory
            .video_heap_stats(gpu_id, region)
            .map_err(|st| st.0)?;
        let free = total.saturating_sub(used);
        (
            (free >> 10).min(u64::from(u32::MAX)) as u32,
            (largest_free >> 10).min(u64::from(u32::MAX)) as u32,
        )
    } else {
        (0, 0)
    };
    for i in 0..count {
        match rd(params, 4 + i * 8) {
            0x09 => wr(params, 8 + i * 8, total_kib),
            0x12 => wr(params, 8 + i * 8, largest_free_kib),
            0x16 => wr(params, 8 + i * 8, free_kib),
            _ => {}
        }
    }
    Ok(())
}

/// After a successful native execution: device / subdevice allocations and frees mirrored into GSP-RM, and the
/// GSP-RM objects of a GA10x GPU given their kernel-side parts. A GSP-RM failure is returned in the escape's status.
#[inline(never)]
pub(crate) fn post(
    node: &mut Node,
    escape: u32,
    top: &mut [u8],
    params: &mut [u8],
    owner: u64,
    value: i32,
) {
    if value != 0 {
        return;
    }
    match escape {
        0x34 if top.len() >= 28 && rd(top, 24) == 0 => {
            let client = rd(top, 0);
            let parent = rd(top, 4);
            let object = rd(top, 8);
            let source = rd(top, 12);
            let src_object = rd(top, 16);
            let Some(src) = find(source, src_object).filter(|m| m.class == 0x90f1) else { return };
            let Some(g) = ga10x::get(src.gpu) else { return };
            if find(client, parent).is_none_or(|dst| dst.class != 0x80 || dst.gpu != src.gpu) {
                wr(top, 24, nv_rs_core::rmapi::status::INVALID_OBJECT_PARENT.0);
                return;
            }
            let mut st = status(g.rm_dup_object(top));
            if st == 0 {
                let alias = Mirror { gpu: src.gpu, owner, client, parent, object, ..src };
                st = record(g, alias).err().unwrap_or(0);
                if st == 0 && objs::dup_vas(g, client, object, source, src_object).is_err() {
                    let freed = g.rm_free(client, parent, object) == Ok(0);
                    drop_subtree(freed.then_some(g), src.gpu, client, object);
                    st = ST_NO_MEMORY;
                }
            }
            trace(b"duplicate VA space (client, parent, object, status)\0", client, parent, object, st);
            wr(top, 24, st);
        }
        0x2b if top.len() >= 0x20 => {
            let st_off = if top.len() >= 0x30 { 40 } else { 28 };
            if rd(top, st_off) != 0 {
                return;
            }
            let (client, parent, object, class) = (rd(top, 0), rd(top, 4), rd(top, 8), rd(top, 12));
            if let Some(st) = post_alloc(node, client, parent, object, class, params, owner) {
                if st != 0 {
                    wr(top, st_off, st);
                }
            }
        }
        0x29 if top.len() >= 16 => {
            if rd(top, 12) != 0 {
                return;
            }
            let (root, parent, object) = (rd(top, 0), rd(top, 4), rd(top, 8));
            if object == root {
                free_client(root);
            } else if let Some(m) = find(root, object) {
                match ga10x::get(m.gpu) {
                    Some(g) => {
                        if is_gsp_channel_class(m.class) && unsafe { nv_rs_ga10x_route_trace() } {
                            objs::trace_gr_progress(g, root);
                        }
                        let r = g.rm_free(root, parent, object);
                        trace(
                            b"free (client, object, class, status)\0",
                            root,
                            object,
                            m.class,
                            err(r),
                        );
                        // kernel-side state (and memory) goes only once GSP-RM freed the object; after a failure
                        // GSP-RM may still use it, so that stays (a leak, not a reuse)
                        drop_subtree(if r == Ok(0) { Some(g) } else { None }, m.gpu, root, object);
                    }
                    None => drop_subtree(None, m.gpu, root, object),
                }
            }
        }
        _ => {}
    }
}

/// The classes that live in GSP-RM on Turing–Blackwell GPUs (nvdriver keeps a placeholder for the handle).
fn gsp_only(class: u32) -> bool {
    matches!(class, 0x73 | 0xc670 | 0xa06c | 0x9067 | 0x9072 | 0x2081) || is_modeset_channel(class)
        || is_gsp_channel_class(class)
        || is_gsp_gr_class(class)
        || is_gsp_copy_class(class)
        || is_gsp_media_class(class)
}

#[inline(never)]
fn alloc_display_sw(
    g: &mut Ga10xGpu, client: u32, parent: u32, object: u32, params: &mut [u8],
) -> u32 {
    use nv_rs_core::rmapi::status as nv;
    if params.len() != 12 {
        return ST_INVALID_ARGUMENT;
    }
    let mut active = [0u8; 8];
    let result = status(g.rm_control(g.mem.info.client, g.mem.info.subdevice, 0x2080_0a5d, &mut active));
    if result != 0 {
        return result;
    }
    if rd(params, 0) >= rd(&active, 4) {
        return nv::INSUFFICIENT_RESOURCES.0;
    }
    let mask = rd(params, 4);
    if mask != 0 && mask & rd(&active, 0) == 0 {
        return ST_INVALID_ARGUMENT;
    }
    status(g.rm_alloc(client, parent, object, 0x9072, params))
}

/// The mirror of an allocation; `Some(status)` when it concerned a GA10x GPU (non-zero: the escape fails).
#[inline(never)]
fn post_alloc(
    node: &mut Node,
    client: u32,
    parent: u32,
    object: u32,
    class: u32,
    params: &mut [u8],
    owner: u64,
) -> Option<u32> {
    // NV01_EVENT can carry NV01_EVENT_OS_EVENT as its nested class.
    // Native RM has already performed that fixup and validated the event.
    let class = if class == 0x05 && node.classes.events.event(client, object).is_some() {
        0x79
    } else {
        class
    };
    let mirror = |gpu: u32| Mirror {
        used: true,
        gpu,
        owner,
        client,
        parent,
        object,
        class,
    };
    match class {
        class if is_modeset_channel(class) => {
            let display = find(client, parent)?;
            Some(modeset_channel(node, mirror(display.gpu), params).err().unwrap_or(0))
        }
        0x80 => {
            let gpu = node.classes.find(client, object)?.gpu_id;
            let g = ga10x::get(gpu)?;
            if !ensure_client(g, client, owner) {
                return Some(ST_INVALID_STATE);
            }
            // NV0080_ALLOC_PARAMETERS (56 bytes): GSP-RM has one device, 0; no shared / target clients
            let p = scratch(56);
            fw::copy(p, params);
            for o in [0usize, 4, 8, 12] {
                wr(p, o, 0);
            }
            let r = g.rm_alloc(client, parent, object, class, p);
            trace(
                b"alloc device (client, object, class, status)\0",
                client,
                object,
                class,
                err(r),
            );
            if r != Ok(0) {
                return Some(status(r));
            }
            Some(record(g, mirror(gpu)).err().unwrap_or(0))
        }
        0x2080 => {
            let dev = find(client, parent)?;
            let g = ga10x::get(dev.gpu)?;
            let p = scratch(4); // NV2080_ALLOC_PARAMETERS: subDeviceId 0
            let r = g.rm_alloc(client, parent, object, class, p);
            trace(
                b"alloc subdevice (client, object, class, status)\0",
                client,
                object,
                class,
                err(r),
            );
            if r != Ok(0) {
                return Some(status(r));
            }
            Some(record(g, mirror(dev.gpu)).err().unwrap_or(0))
        }
        // NV04_DISPLAY_COMMON and NVC670_DISPLAY have no allocation params
        // and both are mirrored to physical RM below the device.
        0x73 | 0xc670 => {
            let dev = find(client, parent)?;
            let g = ga10x::get(dev.gpu)?;
            let r = g.rm_alloc(client, parent, object, class, &mut []);
            if r != Ok(0) {
                return Some(status(r));
            }
            Some(record(g, mirror(dev.gpu)).err().unwrap_or(0))
        }
        // FERMI_VASPACE_A: forwarded with the user's parameters (NV_VASPACE_ALLOCATION_PARAMETERS, 0x38 bytes). One
        // UVM will own (flags IS_EXTERNALLY_OWNED 0x8) gets its page directory from UVM later
        // (NV0080_CTRL_CMD_DMA_SET_PAGE_DIRECTORY); any other gets the kernel side's, with GSP-RM's reserved range.
        0x90f1 => {
            let par = find(client, parent)?;
            let g = ga10x::get(par.gpu)?;
            let p = scratch(0x38);
            let n = params.len().min(0x38);
            fw::copy(&mut p[..n], &params[..n]);
            let flags = rd(p, 4);
            let r = g.rm_alloc(client, parent, object, class, p);
            trace(
                b"alloc VA space (client, object, flags, status)\0",
                client,
                object,
                flags,
                err(r),
            );
            if r != Ok(0) {
                return Some(status(r));
            }
            if let Err(st) = record(g, mirror(par.gpu)) {
                return Some(st);
            }
            if flags & 0x8 == 0 {
                let k = objs::vas_kernel_side(g, client, object);
                trace(
                    b"VA space directories (object, root, status)\0",
                    object,
                    k.map_or(0, |(_, root)| (root >> 12) as u32),
                    err(k.map(|(st, _)| st)),
                    0,
                );
                if k.map(|(st, _)| st) != Ok(0) {
                    // both go: GSP-RM's object and the mirror
                    let _ = g.rm_free(client, parent, object);
                    drop_subtree(Some(g), par.gpu, client, object);
                    return Some(status(k.map(|(st, _)| st)).max(ST_INVALID_STATE));
                }
            }
            Some(0)
        }
        // Channel group, context share, channel, compute/3D and copy objects: GSP-RM's, with the kernel-side parts.
        c if matches!(c, 0xa06c | 0x9067)
            || is_gsp_channel_class(c)
            || is_gsp_gr_class(c)
            || is_gsp_copy_class(c)
            || is_gsp_media_class(c) =>
        {
            let Some(par) = find(client, parent) else {
                // a GSP-RM placeholder without a GSP-RM parent: refuse it rather than leave a handle with no object
                return node
                    .classes
                    .find(client, object)
                    .filter(|e| ga10x::is_ga10x(e.gpu_id))
                    .map(|_| ST_INVALID_STATE);
            };
            let g = ga10x::get(par.gpu)?;
            let len = params.len().min(0x400);
            let p = scratch(len);
            fw::copy(p, &params[..len]);
            let r = if class == 0xa06c {
                objs::tsg_alloc(g, client, parent, object, p)
            } else if class == 0x9067 {
                objs::ctxshare_alloc(g, client, parent, object, p)
            } else if is_gsp_channel_class(class) {
                channel(node, g, client, parent, par.class == 0x80, object, class, p)
            } else if is_gsp_gr_class(class) {
                match subdevice_of(client, par.gpu) {
                    Some(sub) => objs::gr_object_alloc(g, client, sub, parent, object, class, p),
                    None => Ok(ST_INVALID_STATE),
                }
            } else {
                g.rm_alloc(client, parent, object, class, p)
            };
            trace(
                b"alloc (client, object, class, status)\0",
                client,
                object,
                class,
                err(r),
            );
            if r != Ok(0) {
                return Some(status(r));
            }
            // back to the caller: the context share's subcontext id, a channel's ChID only (the kernel-side fields
            // of NV_CHANNEL_ALLOC_PARAMS stay ours, as with NVIDIA's kernel side)
            if is_gsp_channel_class(class) {
                let (_, _, shift) = g.channel_offsets();
                let cid = 0x84 + shift;
                wr(params, cid, rd(p, cid));
            } else if class == 0x9067 {
                wr(params, 8, rd(p, 8));
            }
            Some(record(g, mirror(par.gpu)).err().unwrap_or(0))
        }
        // GF100_DISP_SW is a channel descendant with a firmware-owned
        // software class ID. GET_CLASS_ENGINEID can then resolve its handle.
        0x9072 => {
            let par = find(client, parent).filter(|par| is_gsp_channel_class(par.class))?;
            let g = ga10x::get(par.gpu)?;
            let result = alloc_display_sw(g, client, parent, object, params);
            trace(b"allocate display SW object (client, object, head, status)\0",
                  client, object, rd(params, 0), result);
            if result != 0 {
                return Some(result);
            }
            Some(record(g, mirror(par.gpu)).err().unwrap_or(0))
        }
        // Events (NV01_EVENT_OS_EVENT) and the debugger (GT200_DEBUGGER) below GSP-RM objects: forwarded as NVIDIA's
        // kernel side does (an event's OS-event pointer stays kernel-side: data 0). An event GSP-RM refuses keeps
        // nvdriver's own answer.
        0x79 | 0x83de => {
            let par = find(client, parent)?;
            let g = ga10x::get(par.gpu)?;
            // a non-stall event on the subdevice (GR0, CE..): the GPU's interrupts go on
            if class == 0x79 && par.class == 0x2080 && rd(params, 12) & 0x0800_0000 != 0 {
                crate::ga10x_events::arm(g);
            }
            let len = params.len().min(0x400);
            let p = scratch(len);
            fw::copy(p, &params[..len]);
            if class == 0x79 && len >= 0x18 {
                wr(p, 0x10, 0);
                wr(p, 0x14, 0);
            }
            let r = g.rm_alloc(client, parent, object, class, p);
            trace(
                b"alloc event / debugger (client, object, class, status)\0",
                client,
                object,
                class,
                err(r),
            );
            if r != Ok(0) {
                return Some(if class == 0x79 { 0 } else { status(r) });
            }
            Some(record(g, mirror(par.gpu)).err().unwrap_or(0))
        }
        // pure GSP-side objects below a mirrored subdevice: NV2081_BINAPI
        0x2081 => {
            let sub = find(client, parent)?;
            let g = ga10x::get(sub.gpu)?;
            let p = scratch(params.len().min(256));
            fw::copy(p, params);
            let r = g.rm_alloc(client, parent, object, class, p);
            if r != Ok(0) {
                return Some(status(r));
            }
            Some(record(g, mirror(sub.gpu)).err().unwrap_or(0))
        }
        c if gsp_only(c) => None,
        _ => None,
    }
}

/// Before nvdriver frees `client`'s object `object` (not a GSP-RM one): a GA10x channel that uses it as USERD or
/// error notifier is freed first, in GSP-RM and here, as stock RM frees a channel with its error notifier
/// (`refAddDependant`): GSP-RM must never keep the address of frames that go back to the allocator. `Some(status)`:
/// GSP-RM refused a channel's free; the free of the memory fails with it, and its frames stay. Only on the GPUs where
/// the caller (`owner`, the file) owns `client`: this runs before nvdriver's own checks, so another file's client is
/// left to them.
#[inline(never)]
fn free_memory_users(client: u32, owner: u64, object: u32) -> Option<u32> {
    let mut gpus = [u32::MAX; 8];
    let mut n = 0;
    for m in table().iter() {
        if m.used
            && m.class == CLASS_ROOT
            && m.client == client
            && m.owner == owner
            && n < gpus.len()
        {
            gpus[n] = m.gpu;
            n += 1;
        }
    }
    for &gpu in &gpus[..n] {
        let Some(g) = ga10x::get(gpu) else { continue };
        while let Some((chan, tsg)) = objs::channel_using_memory(g, client, object) {
            let r = g.rm_free(client, tsg, chan);
            trace(
                b"free channel before its memory (channel, memory, status)\0",
                chan,
                object,
                err(r),
                0,
            );
            if r != Ok(0) {
                return Some(status(r));
            }
            drop_subtree(Some(&mut *g), gpu, client, chan);
            objs::obj_free(g, client, chan);
        }
    }
    None
}

/// `AMPERE_CHANNEL_GPFIFO_A`: USERD = hUserdMemory[0] + userdOffset[0], which must be video memory
/// with the 512-byte USERD inside it. hObjectError names the system-memory notifier or its ContextDma.
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn channel(
    node: &mut Node,
    g: &mut Ga10xGpu,
    client: u32,
    parent: u32,
    implicit: bool,
    object: u32,
    class: u32,
    p: &mut [u8],
) -> Result<u32, i32> {
    let (memory, offset, _) = g.channel_offsets();
    let userd_off = u64::from(rd(p, offset)) | u64::from(rd(p, offset + 4)) << 32;
    let userd = node
        .classes
        .memory
        .find(client, rd(p, memory))
        .map(|m| m.backing);
    let userd_pa = match userd {
        Some(nv_rs_core::rmapi::memory::Backing::Video { offset, bytes, .. })
            if userd_off.checked_add(0x200).is_some_and(|end| end <= bytes) =>
        {
            offset + userd_off
        }
        _ => return Ok(ST_INVALID_ARGUMENT),
    };
    let error_handle = rd(p, 0);
    let error = if error_handle != 0 {
        let Some(error) = channel_error_notifier(node, g.gpu_id, client, error_handle) else {
            return Ok(ST_NOT_SUPPORTED);
        };
        Some(error)
    } else {
        None
    };
    let error_dma = error.as_ref().map_or(0, |notifier| notifier.dma);
    trace(
        b"channel memory (USERD, error notifier)\0",
        userd_pa as u32,
        (userd_pa >> 32) as u32,
        error_dma as u32,
        (error_dma >> 32) as u32,
    );
    objs::channel_alloc(g, client, parent, implicit, object, class, p, userd_pa, error)
}

/// Resolve either a system-memory allocation or a ContextDma range into one
/// DMA page. The firmware consumes a physically contiguous notifier descriptor.
#[inline(never)]
fn channel_error_notifier(node: &Node, gpu: u32, client: u32, handle: u32) -> Option<objs::ErrorNotifier> {
    use nv_rs_core::rmapi::{gpu::Kind, memory::Backing};
    let entry = node.classes.find(client, handle)?;
    if entry.gpu_id != gpu {
        return None;
    }
    let (memory, offset, size, context_dma) = match entry.kind {
        Kind::ContextDma { offset, limit, .. } => (entry.instance, offset, Some(limit.checked_add(1)?), true),
        Kind::Memory => (handle, 0, None, false),
        _ => return None,
    };
    let allocation = node.classes.memory.find(client, memory)?;
    let Backing::System { pages, .. } = allocation.backing else {
        return None;
    };
    let page_offset = offset & 0xfff;
    let size = size.unwrap_or(allocation.size.min(0x1000));
    if size < 16 || size > 0x1000 - page_offset || offset.checked_add(size)? > allocation.size {
        return None;
    }
    let mut dma = 0;
    if unsafe { nv_rs_rmapi_os_page_dma(gpu, pages, offset >> 12, &mut dma) } != 0 {
        return None;
    }
    Some(objs::ErrorNotifier { context_dma, memory, token: pages, dma: dma + page_offset, offset, size })
}

fn subdevice_of(client: u32, gpu: u32) -> Option<u32> {
    table()
        .iter()
        .find(|m| m.used && m.client == client && m.class == 0x2080 && m.gpu == gpu)
        .map(|m| m.object)
}
#[inline(never)]
fn free_client(client: u32) {
    let roots: [Option<u32>; 8] = {
        let mut r = [None; 8];
        let mut n = 0;
        for m in table().iter() {
            if m.used && m.class == CLASS_ROOT && m.client == client && n < 8 {
                r[n] = Some(m.gpu);
                n += 1;
            }
        }
        r
    };
    for gpu in roots.into_iter().flatten() {
        if let Some(g) = ga10x::get(gpu) {
            let _ = objs::unmap_dma_for_object(g, client, client);
            let r = g.rm_free(client, 0, client);
            trace(
                b"free client (client, gpu, status)\0",
                client,
                gpu,
                err(r),
                0,
            );
            if r == Ok(0) {
                g.display.unbind(&g.mem, client, None, None);
                g.display.release_push_buffer(client, None);
                objs::client_free(g, client);
            }
        }
        drop_client(gpu, client);
    }
}

/// A file was released: its clients go, in GSP-RM too.
#[inline(never)]
pub(crate) fn close(owner: u64) {
    while let Some(c) = table()
        .iter()
        .find(|e| e.used && e.class == CLASS_ROOT && e.owner == owner)
        .map(|e| e.client)
    {
        free_client(c);
    }
}

/// nvdriver destroyed objects of `gpu` on its own (the last device-file close: `gpu_release_with`): their GSP-RM
/// mirrors go too, so a client reopening the GPU can use the same handles again.
#[inline(never)]
pub(crate) fn sync_gpu(node: &mut Node, gpu: u32) {
    let Some(g) = ga10x::get(gpu) else { return };
    loop {
        let gone = table()
            .iter()
            .find(|m| {
                m.used
                    && m.gpu == gpu
                    && m.class == 0x80
                    && node.classes.find(m.client, m.object).is_none()
            })
            .copied();
        let Some(m) = gone else { break };
        let r = g.rm_free(m.client, m.parent, m.object);
        trace(
            b"free detached device (client, object, status)\0",
            m.client,
            m.object,
            err(r),
            0,
        );
        drop_subtree(
            if r == Ok(0) { Some(&mut *g) } else { None },
            gpu,
            m.client,
            m.object,
        );
    }
}

// ---- RM events (GA10x and GV100) ----

/// The deferred retry of RM events (rmapi_node.c's work item, under the RM API node's lock): what the IRQ threads
/// could not post because the node stayed busy is posted now.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_gpu_events_retry(node: *mut core::ffi::c_void) {
    crate::ga10x_events::retry(|gpu, mask| {
        unsafe { nv_rs_gpu_events(node, gpu, mask) };
    });
}

/// The non-stall interrupts of nvdriver's GPU `gpu` whose slots are in `mask` happened: every OS-event file with a
/// non-stall event registered for one of them on a subdevice of `gpu` (nvdriver's own object table says which GPU) is
/// posted (`engineNonStallIntrNotify` -> `nv_post_event`: dataless, the file's poll reports it). Returns the number
/// of non-stall events registered on the GPU for any slot. Runs under the RM API node's lock (rmapi_node.c
/// `nv_rs_rmapi_engine_events`).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_gpu_events(
    node: *mut core::ffi::c_void,
    gpu: u32,
    mask: u32,
) -> u32 {
    unsafe {
        if node.is_null() {
            return 0;
        }
        let node = &*(node as *mut Node);
        let events = &node.classes.events;
        // On Turing and later, NVIDIA posts host FIFO notifications when
        // servicing any host-driven engine's runlist non-stall interrupt.
        if mask != 0 {
            crate::modeset_ffi::post_fifo_event(gpu);
        }
        let mut registered = 0u32;
        for e in events.events.iter().flatten() {
            if !e.nonstall {
                continue;
            }
            let notify_index = e.notify_index & 0xffff;
            let slots = if notify_index == 35 && ga10x::get(gpu).is_some() {
                u32::MAX
            } else {
                let Some(slot) = crate::ga10x_events::slot_of_notifier(notify_index) else {
                    continue;
                };
                1 << slot
            };
            match node.classes.find(e.client, e.source) {
                Some(entry) if entry.gpu_id == gpu => {}
                _ => continue,
            }
            registered += 1;
            if mask & slots == 0 {
                continue;
            }
            if let Some(os) = events.os.iter().flatten().find(|o| o.serial == e.record) {
                nv_rs_rmapi_file_post(os.file);
            }
        }
        registered
    }
}

// ---- for nvdriver's UVM node (/dev/nvidia-rs-uvm) on a GA10x GPU ----

/// UVM stops a channel (`stop_channel_context`, before it unmaps the channel's buffers): a GA10x channel lives in
/// GSP-RM, so the stop and the eviction of its GR context go there. `None`: not a GA10x channel.
#[inline(never)]
pub(crate) fn ga10x_stop_channel(client: u32, handle: u32) -> Option<u32> {
    let m = find(client, handle)?;
    if !is_gsp_channel_class(m.class) {
        return None;
    }
    let g = ga10x::get(m.gpu)?;
    let sub = subdevice_of(client, m.gpu).unwrap_or(0);
    Some(status(objs::stop_channel(g, client, sub, handle)))
}

/// True when `gpu` is a Turing–Blackwell GPU run by GSP-RM.
pub(crate) fn ga10x_gpu(gpu: u32) -> bool {
    ga10x::is_ga10x(gpu) || crate::gsp_bringup::has_active_session(gpu)
}

/// A leaf PTE for a GA10x GPU: the Volta kinds UVM uses mapped to Ampere's (GENERIC_16BX2 0xfe -> GENERIC_MEMORY 0x06,
/// SMSKED_MESSAGE 0xca -> 0x0f; NVIDIA's Ampere `dev_mmu.h`).
pub(crate) fn ga10x_kind(gpu: u32, pte: u64) -> u64 {
    if pte & 1 == 0 || !ga10x_gpu(gpu) {
        return pte;
    }
    let kind = ga10x_pte_kind((pte >> 56) as u8);
    (pte & !(0xffu64 << 56)) | (u64::from(kind) << 56)
}

fn ga10x_pte_kind(kind: u8) -> u8 {
    match kind {
        0xfe => 0x06,
        0xca => 0x0f,
        kind => kind,
    }
}

/// TLB invalidate of a GA10x GPU (all PDBs). `None`: not one; `Some(false)`: the invalidate timed out.
pub(crate) fn ga10x_flush(gpu: u32) -> Option<bool> {
    let g = ga10x::get(gpu)?;
    let ok = g.mem.tlb_invalidate(0).is_ok();
    if !ok {
        crate::ga10x_gsp::error(g.pci, b"TLB invalidate timed out\0", 0, 0, 0, 0);
    }
    Some(ok)
}

/// The UVM page directory of an externally owned VA space of a GA10x GPU: SET_PAGE_DIRECTORY (root, 4 PDE3
/// entries, aperture) or UNSET_PAGE_DIRECTORY in GSP-RM, on the device above the space. `None`: not one.
#[inline(never)]
pub(crate) fn ga10x_page_directory(
    client: u32,
    vas: u32,
    root: Option<u64>,
    sysmem: bool,
) -> Option<u32> {
    let m = find(client, vas)?;
    if m.class != 0x90f1 {
        return None;
    }
    let g = ga10x::get(m.gpu)?;
    let device = match find(client, m.parent) {
        Some(p) if p.class == 0x2080 => p.parent,
        Some(p) => p.object,
        None => return None,
    };
    let r = match root {
        Some(r) => objs::set_page_directory(g, client, device, vas, r, sysmem),
        None => objs::unset_page_directory(g, client, device, vas),
    };
    trace(
        b"page directory (VA space, set, root, status)\0",
        vas,
        u32::from(root.is_some()),
        (root.unwrap_or(0) >> 12) as u32,
        err(r),
    );
    Some(status(r))
}

/// UVM_REGISTER_CHANNEL on a GA10x channel, out of line (keeps nvdriver's generic frame small): fills `out` with
/// the channel's runlist, group and context buffers; false when the channel is not a GA10x one.
#[inline(never)]
pub(crate) fn ga10x_retain_into(
    client: u32,
    object: u32,
    out: &mut nv_rs_core::uvm::va_space::ChannelInfo,
) -> bool {
    let Some(m) = find(client, object) else {
        return false;
    };
    if !is_gsp_channel_class(m.class) {
        return false;
    }
    let Some(g) = ga10x::get(m.gpu) else {
        return false;
    };
    let (mut ids, mut pa, mut size) = ([0u32; 12], [0u64; 12], [0u64; 12]);
    let Some((runlist, tsg, n)) =
        objs::channel_info(g, client, object, &mut ids, &mut pa, &mut size)
    else {
        return false;
    };
    out.token = (u64::from(client) << 32) | u64::from(object);
    out.runlist_id = runlist;
    out.tsg = Some(tsg);
    let n = n.min(out.resources.len());
    for i in 0..n {
        out.resources[i] = nv_rs_core::uvm::va_space::ChannelResource {
            id: ids[i],
            descriptor: pa[i],
            alignment: 4096,
            size: size[i],
            page_size: 4096,
        };
    }
    out.resource_count = n;
    trace(
        b"UVM retain channel (channel, runlist, group, buffers)\0",
        object,
        runlist,
        tsg,
        n as u32,
    );
    true
}

/// The binding of a GA10x channel's context buffers at the VAs UVM chose: PROMOTE_CTX with VAs in GSP-RM. `None`:
/// not a GA10x channel.
#[inline(never)]
pub(crate) fn ga10x_bind(client: u32, handle: u32, resources: &[(u32, u64)]) -> Option<u32> {
    let m = find(client, handle)?;
    if !is_gsp_channel_class(m.class) {
        return None;
    }
    let g = ga10x::get(m.gpu)?;
    if resources.is_empty() {
        // a channel without a GR context (copy engines): nothing to bind (NVIDIA's UVM sends no PROMOTE_CTX either)
        return Some(0);
    }
    let sub = subdevice_of(client, m.gpu)?;
    let (mut ids, mut vas) = ([0u32; 16], [0u64; 16]);
    let n = resources.len().min(16);
    for i in 0..n {
        ids[i] = resources[i].0;
        vas[i] = resources[i].1;
    }
    let st = status(objs::bind_channel(
        g,
        client,
        sub,
        handle,
        &ids[..n],
        &vas[..n],
    ));
    trace(
        b"UVM bind channel (channel, buffers, main VA, status)\0",
        handle,
        n as u32,
        (vas[0] >> 12) as u32,
        st,
    );
    Some(st)
}

/// P2P between GPUs one of which is a GA10x: the bus address of `owner`'s video memory at `vram_off` (`len` bytes)
/// through its BAR1 identity window (the GA10x one maps all of VRAM; a V100's nvdriver window as far as
/// `bar1_identity_bytes` says). The mapping GPU's PTEs then point there with the system-memory aperture: a PCIe write
/// to the peer's BAR (no mailbox, nothing asked of GSP-RM). `None`: not such a pair, or outside the window.
#[inline(never)]
pub(crate) fn ga10x_peer_bar1(local: u32, owner: u32, vram_off: u64, len: u64) -> Option<u64> {
    if !ga10x_gpu(local) && !ga10x_gpu(owner) {
        return None;
    }
    let end = vram_off.checked_add(len)?;
    if let Some(g) = ga10x::get(owner) {
        if end > g.mem.bar1_mapped {
            return None;
        }
        return Some(g.mem.bar1_phys + vram_off);
    }
    if end > crate::rmapi_node::bar1_identity_bytes(owner) {
        return None;
    }
    unsafe { crate::rmapi_node::bar1_p2p_bus_base(owner) }.map(|b| b + vram_off)
}
