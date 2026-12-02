//! GA10x kernel-side RM objects: what NVIDIA's kernel side does itself for channel groups, context shares,
//! channels, GR objects and VA spaces on a GPU run by GSP-RM (open-gpu-kernel-modules 580.178.04:
//! `kernel_channel_group_api.c`, `kernel_channel_group_gv100.c`, `kernel_ctxshare.c`, `kernel_channel.c`,
//! `kernel_graphics_object.c`, `kernel_graphics_context.c`, `vaspace_api.c`, `subdevice_ctrl_timer_kernel.c`), checked
//! call by call against NVIDIA's open 580.178.04 modules running the same CUDA programs on an RTX 3090. GSP-RM gets
//! the objects; the kernel side gives them their memory (instance blocks, method buffers, GR context buffers, page
//! directories) and answers the controls that are its own.
//!
//! All entry points run under the RM API node's lock.
use core::ffi::c_void;

use crate::dma::LinuxDma;
use crate::ga10x::Ga10xGpu;
use crate::ga10x_gsp::{self, DmaBuf, EINVAL, ENOMEM, ENOSPC};
use nv_rs_core::gpu::{ga10x_gsp as fw, gsp_rpc::GspAbiVersion};

unsafe extern "C" {
    fn nv_rs_rmapi_os_kernel_write(token: u64, offset: u64, bytes: *const u8, length: usize)
        -> u32;
    fn nv_rs_os_capable_admin() -> bool;
    fn nv_rs_os_tgid() -> u32;
    fn nv_rs_os_cpu_clock(which: u32) -> u64;
}

use nv_rs_core::rmapi::vaspace::{GSP_GR_GROUPS as MAX_TSG, GSP_GR_GROUP_VA_BYTES, GSP_GR_GROUP_VA_START};
const MAX_CHAN: usize = 512;
const MAX_SHARE: usize = 256;
const MAX_VAS: usize = 64;
const CHIDS: usize = 2048;
const CHID_MIN: usize = 8;
// R620 reserves group ID 0 for GSP. The host's golden context uses ID 1.
const GOLD_GROUP_ID: u32 = 1;
const FIRST_CLIENT_GROUP_ID: u32 = GOLD_GROUP_ID + 1;
const GROUP_ID_VALID: u32 = 1 << 16;
const CHANNEL_GROUP_ID_VALID: u32 = 1 << 24;

/// GR context buffers a channel group gets at its first GR object (PROMOTE_CTX MAIN, PM, PATCH).
/// Ampere/Ada default `[0x19_6000, 0x1_1b00, 0x5000]`; scaled cleanly for Hopper/Blackwell.
const CTX_SIZE: [u64; 3] = [0x19_6000, 0x1_1b00, 0x5000];

/// Returns the GPFIFO channel class for the active GSP-RM architecture family.
#[allow(dead_code)]
pub(crate) const fn channel_class_for_family(
    family: nv_rs_core::gpu::chip_arch::ArchFamily,
) -> u32 {
    use nv_rs_core::gpu::chip_arch::ArchFamily;
    match family {
        ArchFamily::Turing => 0xc46f,
        ArchFamily::Ampere | ArchFamily::Ada => 0xc56f,
        ArchFamily::Hopper => 0xc86f,
        ArchFamily::Blackwell1 | ArchFamily::Blackwell2 | ArchFamily::Rubin => 0xc96f,
        _ => 0xc56f,
    }
}

/// Returns `(main, pm, patch)` GR context buffer sizes for a GSP-RM architecture family.
#[allow(dead_code)]
pub(crate) const fn ctx_sizes_for_family(
    family: nv_rs_core::gpu::chip_arch::ArchFamily,
) -> [u64; 3] {
    use nv_rs_core::gpu::chip_arch::ArchFamily;
    match family {
        ArchFamily::Turing => [0x18_0000, 0x1_0000, 0x5000],
        ArchFamily::Ampere | ArchFamily::Ada => CTX_SIZE,
        ArchFamily::Hopper => [0x24_0000, 0x2_0000, 0x8000],
        ArchFamily::Blackwell1 | ArchFamily::Blackwell2 | ArchFamily::Rubin => {
            [0x28_0000, 0x2_0000, 0x8000]
        }
        _ => CTX_SIZE,
    }
}

const ST_NO_MEMORY: u32 = 0x51;
const ST_INSUFFICIENT_RESOURCES: u32 = 0x1a;
const ST_INVALID_ARGUMENT: u32 = 0x1f;
const ST_INVALID_STATE: u32 = 0x40;
const ST_NOT_SUPPORTED: u32 = 0x56;

#[derive(Clone, Copy)]
struct Tsg {
    client: u32,
    handle: u32,
    engine: u32,
    vas: u32,
    ctx_root: u64,
    implicit: bool,
    mthd_size: u32,
    mthd: [u64; 2],
    ctx_promoted: bool,
    ctx: [u64; 3],
    ctx_size: [u64; 3],
    /// The 64 subcontext ids in use.
    subctx: u64,
}

#[derive(Clone, Copy)]
struct Chan {
    client: u32,
    handle: u32,
    tsg: u32,
    parent: u32,
    chid: u32,
    inst: u64,
    /// The error notifier's system-memory allocation (nvdriver's OS token), 0 = none.
    err: u64,
    err_offset: u64,
    err_size: u64,
    err_index: u32,
    err_context: u32,
    /// The client's memory objects GSP-RM has the addresses of: USERD (`hUserdMemory[0]`) and the error notifier
    /// (`hObjectError`, 0 = none). The channel goes before either of them (`channel_using_memory`).
    userd_mem: u32,
    userd_pa: u64,
    process: u32,
    err_mem: u32,
}

#[derive(Clone, Copy)]
struct Share {
    client: u32,
    handle: u32,
    tsg: u32,
    id: u32,
}

#[derive(Clone, Copy)]
struct Vas {
    client: u32,
    handle: u32,
    root: u64,
}

#[derive(Clone, Copy)]
pub(crate) struct DmaMapping {
    pub client: u32,
    pub device: u32,
    pub dma: u32,
    pub memory: u32,
    pub root: u64,
    pub address: u64,
    pub size: u64,
    pub big: bool,
}

/// The kernel-side object tables of one GA10x GPU. Valid all-zero.
pub(crate) struct Objects {
    tsg: [Tsg; MAX_TSG],
    chan: [Chan; MAX_CHAN],
    share: [Share; MAX_SHARE],
    vas: [Vas; MAX_VAS],
    dma_maps: [DmaMapping; 2048],
    chids: [u64; CHIDS / 64],
    next_private_group: u32,
}

impl Objects {
    fn tsg(&mut self, client: u32, handle: u32) -> Option<usize> {
        self.tsg
            .iter()
            .position(|t| t.handle != 0 && t.client == client && t.handle == handle)
    }

    fn chan(&mut self, client: u32, handle: u32) -> Option<usize> {
        self.chan
            .iter()
            .position(|c| c.handle != 0 && c.client == client && c.handle == handle)
    }

    fn chid_used(&self, i: usize) -> bool {
        self.chids[i / 64] >> (i % 64) & 1 != 0
    }

    fn chid_set(&mut self, i: usize, on: bool) {
        if on {
            self.chids[i / 64] |= 1 << (i % 64);
        } else {
            self.chids[i / 64] &= !(1 << (i % 64));
        }
    }

    fn free_chid(&self, from: usize) -> Option<usize> {
        (from..CHIDS).find(|&i| !self.chid_used(i))
    }

    fn free_client_chid(&self, mut from: usize, process: u32) -> Option<usize> {
        while let Some(chid) = self.free_chid(from) {
            // The hardware USERD isolation unit is one 4 KiB page, or eight channels.
            let page = chid / 8;
            if self.chan.iter().any(|channel| channel.handle != 0
                && channel.chid as usize / 8 == page && channel.process != process)
            {
                from = (page + 1) * 8;
            } else {
                return Some(chid);
            }
        }
        None
    }
}

// ---- system memory for GPU objects (method buffers, the FECS event buffer) ----

const POOL_CHUNK: u64 = 0x20_0000;
const POOL_CHUNKS: usize = 16;
const POOL_PAGES: usize = (POOL_CHUNK >> 12) as usize;

/// Coherent system memory handed to GSP-RM for objects: 2 MiB chunks (one DMA context, allocated as needed), 4 KiB
/// pages, first fit. Valid all-zero.
pub(crate) struct SysPool {
    pci: *mut c_void,
    dma: LinuxDma,
    open: bool,
    chunks: [DmaBuf; POOL_CHUNKS],
    map: [[u64; POOL_PAGES / 64]; POOL_CHUNKS],
}

static ZERO_PAGE: [u8; 4096] = [0; 4096];

impl SysPool {
    #[inline(never)]
    pub fn open(&mut self, pci: *mut c_void) -> Result<(), i32> {
        self.pci = pci;
        let dma = match unsafe { LinuxDma::from_owned_pci(pci, 47) } {
            Ok(d) => Ok(d),
            Err(e) if e.0 == ga10x_gsp::EBUSY => unsafe { LinuxDma::from_owned_pci(pci, 32) },
            Err(e) => Err(e),
        };
        self.dma = dma.map_err(|e| e.0)?;
        self.open = true;
        Ok(())
    }

    fn used(&self, c: usize, i: usize) -> bool {
        self.map[c][i / 64] >> (i % 64) & 1 != 0
    }

    fn mark(&mut self, c: usize, start: usize, n: usize, on: bool) {
        for i in start..start + n {
            if on {
                self.map[c][i / 64] |= 1 << (i % 64);
            } else {
                self.map[c][i / 64] &= !(1 << (i % 64));
            }
        }
    }

    /// `bytes` (up to 2 MiB) of zeroed system memory; its device address.
    #[inline(never)]
    pub fn alloc(&mut self, bytes: u64) -> Result<u64, i32> {
        if !self.open || bytes == 0 || bytes > POOL_CHUNK {
            return Err(EINVAL);
        }
        let n = (fw::align_up(bytes, 0x1000) >> 12) as usize;
        for c in 0..POOL_CHUNKS {
            if !self.chunks[c].live {
                self.chunks[c].alloc_into(&mut self.dma, POOL_CHUNK)?;
            }
            let mut i = 0usize;
            while i + n <= POOL_PAGES {
                match (i..i + n).find(|&k| self.used(c, k)) {
                    Some(k) => i = k + 1,
                    None => {
                        self.mark(c, i, n, true);
                        for p in i..i + n {
                            self.chunks[c].write(&mut self.dma, (p as u64) << 12, &ZERO_PAGE)?;
                        }
                        return Ok(self.chunks[c].addr() + ((i as u64) << 12));
                    }
                }
            }
        }
        Err(ENOMEM)
    }
    #[inline(never)]
    pub fn free(&mut self, addr: u64, bytes: u64) {
        if addr == 0 || bytes == 0 {
            return;
        }
        let n = (fw::align_up(bytes, 0x1000) >> 12) as usize;
        for c in 0..POOL_CHUNKS {
            let (live, base) = (self.chunks[c].live, self.chunks[c].addr());
            if live && addr >= base && addr + bytes <= base + POOL_CHUNK {
                let start = ((addr - base) >> 12) as usize;
                self.mark(c, start, n, false);
                return;
            }
        }
        ga10x_gsp::error(
            self.pci,
            b"system memory free outside the pool (address, bytes)\0",
            addr,
            bytes,
            0,
            0,
        );
    }
    #[inline(never)]
    pub fn close(&mut self) {
        if !self.open {
            return;
        }
        let (chunks, dma) = (&mut self.chunks, &mut self.dma);
        for c in chunks.iter_mut() {
            c.free(dma);
        }
        if self.dma.close_in_place().is_ok() {
            self.open = false;
        }
    }
}

// ---- VA spaces ----

pub(crate) fn vas_root(g: &Ga10xGpu, client: u32, vas: u32) -> Option<u64> {
    g.objs.vas.iter().find(|slot| slot.handle == vas && slot.client == client)
        .map(|slot| slot.root)
        .filter(|&root| root != 0)
}

pub(crate) fn dma_mapping_slot(g: &Ga10xGpu) -> Option<usize> {
    g.objs.dma_maps.iter().position(|slot| slot.size == 0)
}

#[inline(never)]
pub(crate) fn visit_dma_ranges(
    g: &Ga10xGpu,
    root: u64,
    visit: &mut dyn FnMut(nv_rs_core::rmapi::memory::Extent) -> Result<(), nv_rs_abi::NvStatus>,
) -> Result<(), nv_rs_abi::NvStatus> {
    use nv_rs_core::rmapi::memory::Extent;
    for map in g.objs.dma_maps.iter().filter(|map| map.size != 0 && map.root == root) {
        let page = if map.big { 65536 } else { 4096 };
        visit(Extent { base: map.address, last: map.address + fw::align_up(map.size, page) - 1 })?;
    }
    Ok(())
}

pub(crate) fn dma_overlap_end(g: &Ga10xGpu, root: u64, address: u64, size: u64) -> u64 {
    g.objs.dma_maps.iter().filter_map(|m| {
        let page = if m.big { 65536 } else { 4096 };
        let end = m.address + fw::align_up(m.size, page);
        (m.size != 0 && m.root == root && address < end && m.address < address + size).then_some(end)
    }).max().unwrap_or(address)
}

pub(crate) fn set_dma_mapping(g: &mut Ga10xGpu, slot: usize, mapping: DmaMapping) {
    g.objs.dma_maps[slot] = mapping;
}

fn unmap_slot(g: &mut Ga10xGpu, slot: usize) -> Result<(), i32> {
    let mapping = g.objs.dma_maps[slot];
    let bytes = if mapping.big { 65536 } else { 4096 };
    for offset in (0..mapping.size).step_by(bytes) {
        g.mem.unmap_client_page(mapping.root, mapping.address + offset, mapping.big);
    }
    g.mem.tlb_invalidate(mapping.root)?;
    g.objs.dma_maps[slot].size = 0;
    Ok(())
}

pub(crate) fn unmap_dma(
    g: &mut Ga10xGpu, client: u32, device: u32, dma: u32, memory: u32,
    address: u64, size: u64,
) -> nv_rs_abi::NvStatus {
    use nv_rs_core::rmapi::status;
    let Some(slot) = g.objs.dma_maps.iter().position(|slot| slot.size != 0
        && slot.client == client && slot.device == device && slot.dma == dma
        && (memory == 0 || slot.memory == memory) && slot.address == address) else {
        return status::OBJECT_NOT_FOUND;
    };
    if size != 0 && size != g.objs.dma_maps[slot].size {
        return status::NOT_SUPPORTED;
    }
    if unmap_slot(g, slot).is_ok() { status::OK } else { status::INVALID_STATE }
}

/// Clear all translations that depend on the handle before RM frees it.
pub(crate) fn unmap_dma_for_object(
    g: &mut Ga10xGpu, client: u32, handle: u32,
) -> Result<(), i32> {
    let vas = vas_root(g, client, handle);
    for i in 0..g.objs.dma_maps.len() {
        let mapping = g.objs.dma_maps[i];
        if mapping.client == client && mapping.size != 0
            && (handle == client || handle == mapping.dma || handle == mapping.memory
                || handle == mapping.device || vas == Some(mapping.root))
        {
            unmap_slot(g, i)?;
        }
    }
    Ok(())
}

/// `FERMI_VASPACE_A` the kernel side manages: page directories down to GSP-RM's reserved range, then
/// `NV90F1_CTRL_CMD_VASPACE_COPY_SERVER_RESERVED_PDES` on the object. `(RM status, root)`.
#[inline(never)]
pub(crate) fn vas_kernel_side(
    g: &mut Ga10xGpu,
    client: u32,
    object: u32,
) -> Result<(u32, u64), i32> {
    init_vas_directories(g, client, object, object)
}

/// Use a temporary FERMI_VASPACE_A reference to seed the device's default
/// address space, as the stock firmware client does for the split VAS.
#[inline(never)]
pub(crate) fn default_vas_root(g: &mut Ga10xGpu, client: u32, device: u32) -> Result<(u32, u64), i32> {
    use nv_rs_core::rmapi::server::RESTRICTED_LAST;

    if let Some(root) = vas_root(g, client, device) {
        return Ok((0, root));
    }

    let mut params = [0u8; 0x38];
    fw::wr32(&mut params, 0, 3).map_err(|_| EINVAL)?; // NV_VASPACE_ALLOCATION_INDEX_GPU_DEVICE
    let status = g.rm_alloc(client, device, RESTRICTED_LAST, 0x90f1, &mut params)?;
    if status != 0 {
        return Ok((status, 0));
    }

    let result = init_vas_directories(g, client, RESTRICTED_LAST, device);
    let free = g.rm_free(client, device, RESTRICTED_LAST);
    if free != Ok(0) {
        ga10x_gsp::error(g.pci, b"default VA reference free (client, device, status)\0",
                         u64::from(client), u64::from(device),
                         u64::from(free.unwrap_or(u32::MAX)), 0);
    }
    result
}

#[inline(never)]
fn init_vas_directories(
    g: &mut Ga10xGpu,
    client: u32,
    object: u32,
    owner: u32,
) -> Result<(u32, u64), i32> {
    let slot = g
        .objs
        .vas
        .iter()
        .position(|v| v.handle == 0)
        .ok_or(ENOSPC)?;
    let mut p = crate::ga10x_mem::params(0xb8)?;
    let mut pd = [0u64; 4];
    g.mem.vas_server_pdes(&mut p.get()[..0xb8], &mut pd)?;
    let st = match g.rm_control(client, object, 0x90f1_0106, &mut p.get()[..0xb8]) {
        Ok(st) => st,
        Err(e) => {
            free_tree(g, pd[0], 0);
            return Err(e);
        }
    };
    if st != 0 {
        free_tree(g, pd[0], 0);
        return Ok((st, 0));
    }
    g.objs.vas[slot] = Vas {
        client,
        handle: owner,
        root: pd[0],
    };
    Ok((0, pd[0]))
}

/// Frees a kernel-managed space's tables: every directory and page table reached from `table` that is in the
/// kernel-side area (GSP-RM's own tables below its reserved range are not ours and stay). `level` 0 = PD3.
#[inline(never)]
fn free_tree(g: &mut Ga10xGpu, table: u64, level: u32) {
    if table < g.mem.int_floor || table >= g.mem.int_top {
        return;
    }
    let (entries, stride) = match level {
        0 => (4u64, 8u64),
        1 | 2 => (512, 8),
        3 => (256, 16),
        _ => (0, 0),
    };
    for i in 0..entries {
        let off = i * stride;
        // PD0: the small-page table pointer is the upper half; the lower half is a big-page table or a 2 MiB PTE
        let halves: &[u64] = if level == 3 { &[0, 8] } else { &[0] };
        for &h in halves {
            let e = g.mem.rd64(table + off + h);
            if e & 1 != 0 || (e >> 1) & 3 == 0 {
                continue; // a PTE, or nothing
            }
            let child = ((e >> 8) & ((1 << 46) - 1)) << 12;
            if level < 3 {
                free_tree(g, child, level + 1);
            } else if child >= g.mem.int_floor && child < g.mem.int_top {
                g.mem.free(child, 0x1000);
            }
        }
    }
    g.mem.free(table, 0x1000);
}
#[inline(never)]
fn vas_release(g: &mut Ga10xGpu, i: usize) {
    let root = g.objs.vas[i].root;
    g.objs.vas[i] = Vas {
        client: 0,
        handle: 0,
        root: 0,
    };
    if !g.objs.vas.iter().any(|space| space.handle != 0 && space.root == root) {
        free_tree(g, root, 0);
    }
}

pub(crate) fn dup_vas(g: &mut Ga10xGpu, client: u32, handle: u32, source: u32, object: u32)
    -> Result<(), i32>
{
    let root = g.objs.vas.iter().find(|space| space.client == source && space.handle == object)
        .map_or(0, |space| space.root);
    // Externally managed spaces have no kernel page-table allocation here.
    if root != 0 {
        let alias = g.objs.vas.iter_mut().find(|space| space.handle == 0).ok_or(ENOSPC)?;
        *alias = Vas { client, handle, root };
    }
    Ok(())
}

// ---- channel groups, context shares, channels ----
#[inline(never)]
fn chan_release(g: &mut Ga10xGpu, i: usize) {
    let c = g.objs.chan[i];
    g.objs.chid_set(c.chid as usize, false);
    if let Some(group) = g.objs.tsg(c.client, c.tsg) {
        if g.objs.tsg[group].implicit {
            tsg_release(g, group);
        }
    }
    let c = &mut g.objs.chan[i];
    c.handle = 0;
    c.client = 0;
    c.err = 0;
    c.userd_mem = 0;
    c.err_mem = 0;
    c.err_context = 0;
    g.mem.free(c.inst, 0x1000);
}
#[inline(never)]
fn tsg_release(g: &mut Ga10xGpu, i: usize) {
    let t = g.objs.tsg[i];
    for &m in t.mthd.iter().filter(|&&m| m != 0) {
        g.sys.free(m, u64::from(t.mthd_size));
    }
    if t.ctx_promoted
        && clear_gr_context_maps(g, i, t.ctx_root, t.ctx_size).is_ok()
    {
        for k in 0..3 {
            if t.ctx[k] != 0 && t.ctx_size[k] != 0 {
                g.mem.free(t.ctx[k], t.ctx_size[k]);
            }
        }
    }
    let t = &mut g.objs.tsg[i];
    t.handle = 0;
    t.client = 0;
    t.ctx_promoted = false;
    t.ctx = [0; 3];
    t.ctx_size = [0; 3];
    t.subctx = 0;
    t.mthd = [0; 2];
}
#[inline(never)]
fn share_release(g: &mut Ga10xGpu, i: usize) {
    let s = g.objs.share[i];
    if let Some(t) = g.objs.tsg(s.client, s.tsg) {
        g.objs.tsg[t].subctx &= !(1u64 << (s.id & 63));
    }
    g.objs.share[i] = Share {
        client: 0,
        handle: 0,
        tsg: 0,
        id: 0,
    };
}

fn put_memdesc(
    p: &mut [u8],
    off: usize,
    base: u64,
    size: u64,
    aperture: u32,
    cache: u32,
) -> Result<(), i32> {
    let e = |_| EINVAL;
    fw::wr64(p, off, base).map_err(e)?;
    fw::wr64(p, off + 8, size).map_err(e)?;
    fw::wr32(p, off + 16, aperture).map_err(e)?;
    fw::wr32(p, off + 20, cache).map_err(e)
}

/// `KEPLER_CHANNEL_GROUP_A`: `NV2080_CTRL_CMD_CE_GET_FAULT_METHOD_BUFFER_SIZE` (0x20802a08) on GSP-RM's internal
/// subdevice, the alloc with the user's parameters, then the two method buffers (system memory, zeroed) through
/// `NVA06C_CTRL_CMD_INTERNAL_PROMOTE_FAULT_METHOD_BUFFERS` (0xa06c010a: `methodBufferMemdesc[2]` of { base, size,
/// alignment, addressSpace 1 = system, cpuCacheAttrib 0 }, `bar2Addr[2]` = 0, `numValidEntries` = 2; 0x58 bytes).
#[inline(never)]
pub(crate) fn tsg_alloc(
    g: &mut Ga10xGpu,
    client: u32,
    parent: u32,
    object: u32,
    params: &mut [u8],
) -> Result<u32, i32> {
    let slot = g
        .objs
        .tsg
        .iter()
        .position(|t| t.handle == 0)
        .ok_or(ENOSPC)?;
    let mut size = [0u8; 4];
    let (ic, is) = (g.mem.info.client, g.mem.info.subdevice);
    let st = g.rm_control(ic, is, 0x2080_2a08, &mut size)?;
    let size = u32::from_le_bytes(size);
    if st != 0 || size == 0 || size > 0x4_0000 {
        return Ok(if st != 0 { st } else { ST_INVALID_STATE });
    }
    let st = if g.wire_abi() == GspAbiVersion::R620 {
        let mut wire = [0; 32];
        let len = params.len().min(wire.len());
        fw::copy(&mut wire[..len], &params[..len]);
        // NV_CHANNEL_GROUP_ALLOCATION_PARAMETERS.internalFlags.
        let id = FIRST_CLIENT_GROUP_ID + slot as u32;
        fw::wr32(&mut wire, 28, GROUP_ID_VALID | id).map_err(|_| EINVAL)?;
        let st = g.rm_alloc(client, parent, object, 0xa06c, &mut wire)?;
        if st == 0 {
            // Host-selected group IDs are private to kernel RM.
            let prefix = len.min(28);
            fw::copy(&mut params[..prefix], &wire[..prefix]);
        }
        st
    } else {
        g.rm_alloc(client, parent, object, 0xa06c, params)?
    };
    if st != 0 {
        return Ok(st);
    }
    let engine = if params.len() >= 16 {
        fw::rd32(params, 12).unwrap_or(0)
    } else {
        0
    };
    {
        let t = &mut g.objs.tsg[slot];
        t.client = client;
        t.handle = object;
        t.engine = engine;
        t.vas = fw::rd32(params, 8).unwrap_or(0);
        t.ctx_root = 0;
        t.implicit = false;
        t.mthd_size = size;
        t.mthd = [0; 2];
        t.ctx_promoted = false;
        t.ctx = [0; 3];
        t.subctx = 0;
    }
    let mut p = [0u8; 0x58];
    let mut r = Ok(0u32);
    for i in 0..2 {
        match g.sys.alloc(u64::from(size)) {
            Ok(a) => g.objs.tsg[slot].mthd[i] = a,
            Err(_) => r = Ok(ST_NO_MEMORY),
        }
    }
    if r == Ok(0) {
        // methodBufferMemdesc: base +0, size +8, alignment +16 (u64), addressSpace +24 (1 = system), cpuCacheAttrib +28
        let e = |_| EINVAL;
        for i in 0..2 {
            let m = g.objs.tsg[slot].mthd[i];
            fw::wr64(&mut p, 32 * i, m).map_err(e)?;
            fw::wr64(&mut p, 32 * i + 8, u64::from(size)).map_err(e)?;
            fw::wr64(&mut p, 32 * i + 16, 1).map_err(e)?;
            fw::wr32(&mut p, 32 * i + 24, 1).map_err(e)?;
            fw::wr32(&mut p, 32 * i + 28, 0).map_err(e)?;
        }
        fw::wr32(&mut p, 0x50, 2).map_err(e)?;
        r = g.rm_control(client, object, 0xa06c_010a, &mut p);
    }
    match r {
        Ok(0) => Ok(0),
        other => {
            // undo: GSP-RM's group goes, and its kernel-side memory only once GSP-RM freed it
            let freed = g.rm_free(client, parent, object);
            if freed == Ok(0) {
                tsg_release(g, slot);
            }
            match other {
                Ok(st) => Ok(st),
                Err(e) => Err(e),
            }
        }
    }
}

/// `FERMI_CONTEXT_SHARE_A`: the kernel side picks the subcontext id (params: hVASpace, flags, subctxId): ASYNC
/// (flags 1) the highest free one, SYNC the lowest (`kctxshareInitCommon`); the id stays taken until the share is
/// freed.
#[inline(never)]
pub(crate) fn ctxshare_alloc(
    g: &mut Ga10xGpu,
    client: u32,
    parent: u32,
    object: u32,
    params: &mut [u8],
) -> Result<u32, i32> {
    let t = g.objs.tsg(client, parent).ok_or(EINVAL)?;
    let slot = g
        .objs
        .share
        .iter()
        .position(|s| s.handle == 0)
        .ok_or(ENOSPC)?;
    if params.len() < 12 {
        return Err(EINVAL);
    }
    let used = g.objs.tsg[t].subctx;
    let async_ = fw::rd32(params, 4).unwrap_or(0) & 1 != 0;
    let id = if async_ {
        (0..64).rev().find(|&i| used & (1 << i) == 0)
    } else {
        (0..64).find(|&i| used & (1 << i) == 0)
    };
    let Some(id) = id else {
        return Ok(ST_INSUFFICIENT_RESOURCES);
    };
    fw::wr32(params, 8, id).map_err(|_| EINVAL)?;
    let st = g.rm_alloc(client, parent, object, 0x9067, params)?;
    if st == 0 {
        g.objs.tsg[t].subctx |= 1 << id;
        g.objs.share[slot] = Share {
            client,
            handle: object,
            tsg: parent,
            id,
        };
    }
    Ok(st)
}

/// `AMPERE_CHANNEL_GPFIFO_A` (`NV_CHANNEL_ALLOC_PARAMS`): copy the user prefix through `hObjectEccError`.
/// Pin the ChID through flags `USERD_INDEX_PAGE_FIXED` (21) with page (20:12) = ChID / 8
/// and index (10:8) = ChID % 8; `PRIVILEGED_CHANNEL` (5) set only for a process with CAP_SYS_ADMIN, as NVIDIA's
/// kernel side does (the caller's bit is ignored); a 4 KiB instance block in video memory with RAMFC its first
/// 0x200 bytes; USERD and the error notifier at their physical addresses; the group's method buffer of the
/// channel's runqueue (flags 4:4); `internalFlags` PRIVILEGE (1:0) ADMIN or USER, ERROR_NOTIFIER_TYPE (3:2) MEMORY 3
/// A channel allocated under a device has an implicit group. Stock RM
/// sends its private handle and method buffer in the channel allocation RPC.
#[inline(never)]
fn alloc_implicit_group(
    g: &mut Ga10xGpu, slot: usize, client: u32, engine: u32, vas: u32, queue: usize,
) -> Result<u32, i32> {
    use nv_rs_core::rmapi::server::{RESTRICTED_FIRST, RESTRICTED_LAST};
    let id = RESTRICTED_FIRST + g.objs.next_private_group;
    // The host slot is reusable. The firmware group handle has its own
    // lifetime and must stay unique even as one client cycles channels.
    if id >= RESTRICTED_LAST {
        return Err(ENOSPC);
    }
    g.objs.next_private_group += 1;
    let mut query = [0u8; 4];
    let st = g.rm_control(g.mem.info.client, g.mem.info.subdevice, 0x2080_2a08, &mut query)?;
    let size = u32::from_le_bytes(query);
    if st != 0 || size == 0 || size > 0x4_0000 {
        return Ok(if st == 0 { ST_INVALID_STATE } else { st });
    }
    let address = g.sys.alloc(u64::from(size))?;
    let group = &mut g.objs.tsg[slot];
    group.client = client;
    group.handle = id;
    group.engine = engine;
    group.vas = vas;
    group.ctx_root = 0;
    group.implicit = true;
    group.mthd_size = size;
    group.mthd = [0; 2];
    group.mthd[queue] = address;
    group.ctx_promoted = false;
    group.ctx = [0; 3];
    group.ctx_size = [0; 3];
    group.subctx = 0;
    Ok(0)
}

pub(crate) struct ErrorNotifier {
    pub context_dma: bool,
    pub memory: u32,
    pub token: u64,
    pub dma: u64,
    pub offset: u64,
    pub size: u64,
}

/// or NONE 1, ECC_ERROR_NOTIFIER_TYPE (5:4) NONE 1; `ProcessID`. The ChID goes back to the caller in `cid`.
#[inline(never)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn channel_alloc(
    g: &mut Ga10xGpu,
    client: u32,
    parent: u32,
    implicit: bool,
    object: u32,
    class: u32,
    user: &mut [u8],
    userd_pa: u64,
    error: Option<ErrorNotifier>,
) -> Result<u32, i32> {
    use nv_rs_core::rmapi::status;
    let process = unsafe { nv_rs_os_tgid() };
    let r620 = g.wire_abi() == GspAbiVersion::R620;
    let mut from = CHID_MIN;
    // GSP can reject a specific fixed ID while another eligible slot is free.
    // A transport error does not establish that its old allocation is gone.
    let attempts = if r620 && implicit { 8 } else { 1 };
    for _ in 0..attempts {
        let chid = if r620 {
            g.objs.free_client_chid(from, process)
        } else {
            g.objs.free_chid(from)
        }.ok_or(ENOSPC)?;
        let result = channel_alloc_at(g, client, parent, implicit, object, class,
                                      user, userd_pa, error.as_ref(), chid as u32, process);
        if result != Ok(status::INSERT_DUPLICATE_NAME.0) {
            return result;
        }
        from = chid + 1;
    }
    Ok(status::INSERT_DUPLICATE_NAME.0)
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn channel_alloc_at(
    g: &mut Ga10xGpu,
    client: u32,
    parent: u32,
    implicit: bool,
    object: u32,
    class: u32,
    user: &mut [u8],
    userd_pa: u64,
    error: Option<&ErrorNotifier>,
    chid: u32,
    process: u32,
) -> Result<u32, i32> {
    let t = if implicit {
        if fw::rd32(user, 0x18) != Ok(0) {
            return Ok(nv_rs_core::rmapi::status::INVALID_ARGUMENT.0);
        }
        g.objs.tsg.iter().position(|group| group.handle == 0).ok_or(ENOSPC)?
    } else {
        g.objs.tsg(client, parent).ok_or(EINVAL)?
    };
    let slot = g
        .objs
        .chan
        .iter()
        .position(|c| c.handle == 0)
        .ok_or(ENOSPC)?;
    let (userd_memory, _, shift) = g.channel_offsets();
    let mut pb = crate::ga10x_mem::params(0x170 + shift)?;
    let p = &mut pb.get()[..0x170 + shift];
    fw::copy(&mut p[..0x90 + shift], user);
    let admin = unsafe { nv_rs_os_capable_admin() };
    let mut flags = fw::rd32(p, 0x14).unwrap_or(0);
    let rq = ((flags >> 4) & 1) as usize;
    flags &= !((0x3fff << 8) | (1 << 5));
    flags |= (1 << 21) | (chid / 8) << 12 | (chid % 8) << 8;
    if admin {
        flags |= 1 << 5;
    }
    let inst = g.mem.alloc(0x1000, 0x1000).ok_or(ENOMEM)?;
    if implicit {
        let engine = fw::rd32(user, 0x80 + shift).unwrap_or(0);
        let vas = fw::rd32(user, 0x1c).unwrap_or(0);
        let result = alloc_implicit_group(g, t, client, engine, vas, rq);
        if result != Ok(0) {
            g.mem.free(inst, 0x1000);
            return result;
        }
    }
    let tsg = g.objs.tsg[t];
    let e = |_| EINVAL;
    // GSP receives the already resolved GPFIFO address. hObjectBuffer is
    // the client-side DMA handle and is cleared by _kchannelSendChannelAllocRpc.
    fw::wr32(p, 4, 0).map_err(e)?;
    fw::wr32(p, 0xf0 + shift, if implicit { tsg.handle } else { 0 }).map_err(e)?;
    fw::wr32(p, 0x14, flags).map_err(e)?;
    fw::wr32(p, 0x84 + shift, 0).map_err(e)?;
    put_memdesc(p, 0x90 + shift, inst, 0x1000, 2, 1)?; // instanceMem
    put_memdesc(p, 0xa8 + shift, userd_pa, 0x200, 2, 1)?; // userdMem
    put_memdesc(p, 0xc0 + shift, inst, 0x200, 2, 1)?; // ramfcMem
    put_memdesc(
        p,
        0xd8 + shift,
        tsg.mthd[rq],
        u64::from(tsg.mthd_size),
        1,
        0,
    )?; // mthdbufMem
    if let Some(err) = error {
        put_memdesc(p, 0xf8 + shift, err.dma, err.size, 1, 0)?; // errorNotifierMem
    }
    // ErrorNotifierType from g_kernel_channel_nvoc.h: NONE, CTXDMA, MEMORY.
    let notifier = error.map_or(1, |err| if err.context_dma { 2 } else { 3 });
    let group_id = if implicit && g.wire_abi() == GspAbiVersion::R620 {
        CHANNEL_GROUP_ID_VALID | (FIRST_CLIENT_GROUP_ID + t as u32) << 8
    } else {
        0
    };
    fw::wr32(p, 0xf4 + shift, u32::from(admin) | notifier << 2 | 1 << 4 | group_id).map_err(e)?;
    fw::wr32(p, 0x128 + shift, process).map_err(e)?;
    let result = g.rm_alloc(client, parent, object, class, p);
    if implicit && root_has_graphics_trace() {
        ga10x_gsp::note(g.pci, b"implicit channel (handle, group, ChID, status)\0",
                       u64::from(object), u64::from(tsg.handle), u64::from(chid),
                       u64::from(result.unwrap_or(u32::MAX)));
    }
    if result != Ok(0) {
        // An RPC transport failure cannot confirm that firmware stopped using
        // the allocations. Keep them reserved until device teardown.
        if result.is_ok() {
            g.mem.free(inst, 0x1000);
            if implicit {
                tsg_release(g, t);
            }
        }
        return result;
    }
    {
        let c = &mut g.objs.chan[slot];
        c.client = client;
        c.handle = object;
        c.tsg = tsg.handle;
        c.parent = parent;
        c.chid = chid;
        c.inst = inst;
        c.err = 0;
        c.err_index = 1;
        c.userd_mem = fw::rd32(user, userd_memory).unwrap_or(0);
        c.userd_pa = userd_pa;
        c.process = process;
        if let Some(err) = error {
            c.err = err.token;
            c.err_mem = err.memory;
            c.err_context = fw::rd32(user, 0).unwrap_or(0);
            c.err_offset = err.offset;
            c.err_size = err.size;
        }
    }
    g.objs.chid_set(chid as usize, true);
    if user.len() >= 0x88 + shift {
        fw::wr32(user, 0x84 + shift, chid).map_err(e)?;
    }
    Ok(0)
}

// ---- GR contexts ----

const GOLD_CLIENT: u32 = 0xc1e0_f001;
const GOLD_DEVICE: u32 = 0xcaf0_0000;
const GOLD_SUBDEV: u32 = 0xcaf0_0001;
const GOLD_GROUP: u32 = 0xcaf0_0002;
const GOLD_VAS: u32 = 0xbaba_0042;
const GOLD_CHAN: u32 = 0xbaba_0045;
const GOLD_GR: u32 = 0xbaba_0046;

/// A golden attempt's temporaries (0: none): main, patch, instance block and USERD in video memory, the method buffer
/// in system memory. `held`: the free of that attempt's golden client failed, so GSP-RM may still have the client, its
/// VA space (with our tables) and these buffers.
#[derive(Clone, Copy)]
pub(crate) struct GoldenTemps {
    held: bool,
    vid: [u64; 4],
    vid_size: [u64; 4],
    mthd: u64,
    mthd_size: u64,
}

/// The golden context. Before any client's GR context, NVIDIA's kernel side makes one GR channel of its own during
/// init: an internal client with device, subdevice and a kernel-managed VA space, a channel under the device (engine
/// GR0, no subcontexts, privileged, internalFlags 0x16, hPhysChannelGroup naming its internal group), PROMOTE_CTX of
/// the main, patch, global and FECS / priv-access buffers at VAs it mapped itself, and a 3D object (AMPERE_B 0xc797,
/// no parameters); GSP-RM captures the golden context image there. Then all of it is freed: in GSP-RM, and here the
/// VA space's tables and the temporary buffers. Without it the first client context GSP-RM builds faults
/// (INJECTED_BUNDLE_ERROR through subcontext 0's empty PDB).
#[inline(never)]
fn golden(g: &mut Ga10xGpu) -> Result<(), i32> {
    // an earlier attempt whose client free failed: that free again first. Until GSP-RM confirms it, nothing of that
    // attempt is freed and no new attempt starts (it would ask GSP-RM for the same handles). When that attempt made
    // the golden context, only this cleanup is left, and each GR allocation tries it again
    if g.golden_held.held {
        if g.rm_free(GOLD_CLIENT, 0, GOLD_CLIENT) != Ok(0) {
            return if g.golden_done {
                Ok(())
            } else {
                Err(ga10x_gsp::EBUSY)
            };
        }
        ga10x_gsp::note(
            g.pci,
            b"golden: earlier client freed, its memory released\0",
            0,
            0,
            0,
            0,
        );
        let t = g.golden_held;
        g.golden_held.held = false;
        golden_release(g, t);
    }
    if g.golden_done {
        return Ok(());
    }
    let ctx = g.ctx_sizes();
    let main = g.mem.alloc(ctx[0], 0x1000);
    let patch = g.mem.alloc(ctx[2], 0x1000);
    let inst = g.mem.alloc(0x1000, 0x1000);
    let userd = g.mem.alloc(0x1000, 0x1000);
    let chid = g.objs.free_chid(1).filter(|&c| c < CHID_MIN);
    let mut size = [0u8; 4];
    let (ic, is) = (g.mem.info.client, g.mem.info.subdevice);
    let st = g.rm_control(ic, is, 0x2080_2a08, &mut size);
    let size = u64::from(u32::from_le_bytes(size));
    let mthd = if size != 0 {
        g.sys.alloc(size).ok()
    } else {
        None
    };
    // whether GSP-RM may hold the golden client (and so the buffers below it)
    let mut client = false;
    let r = match (main, patch, inst, userd, chid, st, mthd) {
        (Some(main), Some(patch), Some(inst), Some(userd), Some(chid), Ok(0), Some(mthd)) => {
            golden_run(
                g,
                main,
                patch,
                ctx,
                inst,
                userd,
                chid as u32,
                mthd,
                size,
                &mut client,
            )
        }
        _ => {
            ga10x_gsp::error(
                g.pci,
                b"golden: setup (chid, method buffer size)\0",
                chid.unwrap_or(usize::MAX) as u64,
                size,
                0,
                0,
            );
            Err(ENOMEM)
        }
    };
    let t = GoldenTemps {
        held: false,
        vid: [
            main.unwrap_or(0),
            patch.unwrap_or(0),
            inst.unwrap_or(0),
            userd.unwrap_or(0),
        ],
        vid_size: [ctx[0], ctx[2], 0x1000, 0x1000],
        mthd: mthd.unwrap_or(0),
        mthd_size: size,
    };
    // all of it was GSP-RM's to keep only until the free of its client; without a client GSP-RM never had any of it.
    // A failed free keeps it all, and the next attempt frees that client first
    if !client {
        golden_release(g, t);
    } else {
        let freed = g.rm_free(GOLD_CLIENT, 0, GOLD_CLIENT);
        if freed == Ok(0) {
            golden_release(g, t);
        } else {
            ga10x_gsp::error(
                g.pci,
                b"golden: client free (status, error), its memory kept\0",
                u64::from(freed.unwrap_or(u32::MAX)),
                freed.err().unwrap_or(0) as u64,
                0,
                0,
            );
            g.golden_held = GoldenTemps { held: true, ..t };
        }
    }
    r
}

/// Frees a golden attempt's temporaries: the VA space's tables and the buffers. Only once GSP-RM has no golden client.
#[inline(never)]
fn golden_release(g: &mut Ga10xGpu, t: GoldenTemps) {
    if let Some(i) = g
        .objs
        .vas
        .iter()
        .position(|v| v.handle == GOLD_VAS && v.client == GOLD_CLIENT)
    {
        vas_release(g, i);
    }
    for (pa, sz) in t.vid.into_iter().zip(t.vid_size) {
        if pa != 0 && sz != 0 {
            g.mem.free(pa, sz);
        }
    }
    if t.mthd != 0 {
        g.sys.free(t.mthd, t.mthd_size);
    }
}

#[allow(clippy::too_many_arguments)]
#[inline(never)]
fn golden_run(
    g: &mut Ga10xGpu,
    main: u64,
    patch: u64,
    ctx: [u64; 3],
    inst: u64,
    userd: u64,
    chid: u32,
    mthd: u64,
    mthd_size: u64,
    client: &mut bool,
) -> Result<(), i32> {
    let (chan_class, gr_class) = g.golden_classes();
    // VAs as NVIDIA's kernel side used: main, patch, bundle CB, pagepool, attribute CB, RTV, FECS event, priv access
    // map (not mapped), unrestricted priv access map
    const GID: [u16; 9] = [0, 2, 3, 4, 5, 6, 9, 10, 11];
    const GVA: [u64; 9] = [
        0x1_2002_0000,
        0x1_201b_6000,
        0x1_201b_b000,
        0x1_2024_0000,
        0x1_2100_0000,
        0x1_2026_0000,
        0x1_2001_0000,
        0,
        0x1_201c_0000,
    ];
    let mut gva = GVA;
    if ctx[0] > GVA[1] - GVA[0] {
        gva[0] = 0x1_2400_0000;
    }
    if ctx[2] > GVA[2] - GVA[1] {
        gva[1] = 0x1_2500_0000;
    }
    let mut pb = crate::ga10x_mem::params(0x230)?;
    let fail = |g: &Ga10xGpu, what: &'static [u8], st: u32| {
        ga10x_gsp::error(g.pci, what, u64::from(st), 0, 0, 0);
        Err(ga10x_gsp::EIO)
    };
    // client (NV0000_ALLOC_PARAMETERS: hClient, processID), device, subdevice, VA space
    {
        let p = &mut pb.get()[..120];
        fw::wr32(p, 0, GOLD_CLIENT).map_err(|_| EINVAL)?;
        fw::wr32(p, 4, u32::MAX).map_err(|_| EINVAL)?;
        // from here GSP-RM may have the client (a transport error leaves that open); a refusal says it has not
        *client = true;
        let st = g.rm_alloc(GOLD_CLIENT, 0, GOLD_CLIENT, 0, p)?;
        if st != 0 {
            *client = false;
            return fail(g, b"golden: client (status)\0", st);
        }
    }
    for (parent, object, class, len) in [
        (GOLD_CLIENT, GOLD_DEVICE, 0x80u32, 0x38usize),
        (GOLD_DEVICE, GOLD_SUBDEV, 0x2080, 4),
        (GOLD_DEVICE, GOLD_VAS, 0x90f1, 0x38),
    ] {
        let p = &mut pb.get()[..len];
        fw::zero(p);
        let st = g.rm_alloc(GOLD_CLIENT, parent, object, class, p)?;
        if st != 0 {
            return fail(g, b"golden: device / subdevice / VA space (status)\0", st);
        }
    }
    let (st, root) = vas_kernel_side(g, GOLD_CLIENT, GOLD_VAS)?;
    if st != 0 {
        return fail(g, b"golden: VA space directories (status)\0", st);
    }
    // the buffers at their VAs, 4 KiB pages in the space's tables
    for i in 0..9 {
        if gva[i] == 0 {
            continue;
        }
        let (pa, sz, sys) = match GID[i] {
            0 => (main, ctx[0], false),
            2 => (patch, ctx[2], false),
            id => (
                g.gr_global_pa[id as usize],
                g.gr_global_size[id as usize],
                id == 9,
            ),
        };
        let mut off = 0u64;
        while off < sz && pa != 0 {
            if GID[i] == 0 {
                g.mem.map_gr_state(root, gva[i] + off, pa + off)?;
            } else {
                g.mem.map4k(root, gva[i] + off, pa + off, sys)?;
            }
            off += 0x1000;
        }
    }
    g.mem.tlb_invalidate(0)?;
    // the channel (as NVIDIA's: GPFIFO none, 0x20 entries, flags PAGE_FIXED + ChID, PRIVILEGED; engine GR0)
    {
        let (_, _, shift) = g.channel_offsets();
        let p = &mut pb.get()[..0x170 + shift];
        fw::zero(p);
        let e = |_| EINVAL;
        fw::wr32(p, 0x10, 0x20).map_err(e)?;
        fw::wr32(
            p,
            0x14,
            (1 << 21) | (chid / 8) << 12 | (chid % 8) << 8 | (1 << 5),
        )
        .map_err(e)?;
        fw::wr32(p, 0x1c, GOLD_VAS).map_err(e)?;
        fw::wr32(p, 0x80 + shift, 1).map_err(e)?;
        put_memdesc(p, 0x90 + shift, inst, 0x1000, 2, 1)?;
        put_memdesc(p, 0xa8 + shift, userd, 0x200, 2, 1)?;
        put_memdesc(p, 0xc0 + shift, inst, 0x200, 2, 1)?;
        put_memdesc(p, 0xd8 + shift, mthd, mthd_size, 1, 0)?;
        fw::wr32(p, 0xf0 + shift, GOLD_GROUP).map_err(e)?;
        let group_id = if g.wire_abi() == GspAbiVersion::R620 {
            CHANNEL_GROUP_ID_VALID | GOLD_GROUP_ID << 8
        } else {
            0
        };
        fw::wr32(p, 0xf4 + shift, 0x16 | group_id).map_err(e)?; // PRIVILEGE KERNEL, notifiers NONE
        fw::wr32(p, 0x128 + shift, unsafe { nv_rs_os_tgid() }).map_err(e)?;
        let st = g.rm_alloc(GOLD_CLIENT, GOLD_DEVICE, GOLD_CHAN, chan_class, p)?;
        ga10x_gsp::note(
            g.pci,
            b"golden: channel (chid, instance, root, status)\0",
            u64::from(chid),
            inst,
            root,
            u64::from(st),
        );
        if st != 0 {
            return fail(g, b"golden: channel (status)\0", st);
        }
    }
    // PROMOTE_CTX on the subdevice: hChanClient, hObject = the channel; entries with VAs
    {
        let p = &mut pb.get()[..0x230];
        fw::zero(p);
        let e = |_| EINVAL;
        fw::wr32(p, 0x00, 1).map_err(e)?;
        fw::wr32(p, 0x0c, GOLD_CLIENT).map_err(e)?;
        fw::wr32(p, 0x10, GOLD_CHAN).map_err(e)?;
        let mut n = 0usize;
        for i in 0..9 {
            let id = GID[i];
            let (pa, sz) = match id {
                0 => (main, ctx[0]),
                2 => (patch, ctx[2]),
                id => (g.gr_global_pa[id as usize], g.gr_global_size[id as usize]),
            };
            if pa == 0 {
                continue;
            }
            let o = 0x30 + 0x20 * n;
            if matches!(id, 0 | 2 | 9 | 10 | 11) {
                fw::wr64(p, o, pa).map_err(e)?;
                fw::wr64(p, o + 0x10, sz).map_err(e)?;
                fw::wr32(p, o + 0x18, if id == 9 { 5 } else { 4 }).map_err(e)?;
                fw::wr8(p, o + 0x1e, 1).map_err(e)?;
            }
            fw::wr64(p, o + 0x08, gva[i]).map_err(e)?;
            fw::wr16(p, o + 0x1c, id).map_err(e)?;
            fw::wr8(p, o + 0x1f, u8::from(gva[i] == 0)).map_err(e)?;
            n += 1;
        }
        fw::wr32(p, 0x28, n as u32).map_err(e)?;
        let st = g.rm_control(GOLD_CLIENT, GOLD_SUBDEV, 0x2080_012b, p)?;
        ga10x_gsp::note(
            g.pci,
            b"golden: promote (buffers, status)\0",
            n as u64,
            u64::from(st),
            0,
            0,
        );
        if st != 0 {
            return fail(g, b"golden: promote (status)\0", st);
        }
    }
    // the 3D object: GSP-RM captures the golden context
    let st = g.rm_alloc(GOLD_CLIENT, GOLD_CHAN, GOLD_GR, gr_class, &mut [])?;
    ga10x_gsp::note(
        g.pci,
        b"golden: 3D class (class, status)\0",
        u64::from(gr_class),
        u64::from(st),
        0,
        0,
    );
    if st != 0 {
        return fail(g, b"golden: 3D class (status)\0", st);
    }
    g.golden_done = true;
    g.gr_global_init = true;
    Ok(())
}

fn gr_group_va(group: usize) -> u64 {
    GSP_GR_GROUP_VA_START + group as u64 * GSP_GR_GROUP_VA_BYTES
}

#[inline(never)]
fn clear_gr_context_maps(g: &mut Ga10xGpu, group: usize, root: u64, sizes: [u64; 3]) -> Result<(), i32> {
    if root == 0 || !g.objs.vas.iter().any(|vas| vas.handle != 0 && vas.root == root) {
        return Ok(());
    }
    let mut va = gr_group_va(group);
    for size in sizes {
        for offset in (0..size).step_by(0x1000) {
            g.mem.unmap4k(root, va + offset);
        }
        va += fw::align_up(size, 0x1000);
    }
    g.mem.tlb_invalidate(root)
}

#[inline(never)]
fn map_gr_context(
    g: &mut Ga10xGpu, group: usize, root: u64, param: &mut [u8], pa: [u64; 3], sizes: [u64; 3],
) -> Result<usize, i32> {
    if sizes.iter().map(|&size| fw::align_up(size, 0x1000)).sum::<u64>() > GSP_GR_GROUP_VA_BYTES {
        return Err(ENOSPC);
    }
    let mut va = gr_group_va(group);
    for i in 0..3 {
        for offset in (0..sizes[i]).step_by(0x1000) {
            if i < 2 {
                g.mem.map_gr_state(root, va + offset, pa[i] + offset)?;
            } else {
                g.mem.map4k(root, va + offset, pa[i] + offset, false)?;
            }
        }
        let record = 0x30 + 0x20 * i;
        fw::wr64(param, record + 8, va).map_err(|_| EINVAL)?;
        fw::wr8(param, record + 0x1f, 0).map_err(|_| EINVAL)?;
        va += fw::align_up(sizes[i], 0x1000);
    }
    // Same shared buffer addresses and apertures used for the golden context.
    let mut slot = 3;
    for (id, va, max_size) in [
        (3usize, 0x1_2040_0000u64, 0xc0_0000u64),
        (4, 0x1_2024_0000, 0x20000),
        (5, 0x1_2100_0000, 0x300_0000),
        (6, 0x1_2026_0000, 0x1a_0000),
        (9, 0x1_2001_0000, 0x10000),
        (11, 0x1_201c_0000, 0x80000),
    ] {
        let size = g.gr_global_size[id];
        let address = g.gr_global_pa[id];
        if size == 0 || address == 0 {
            continue;
        }
        if size > max_size {
            return Err(ENOSPC);
        }
        for offset in (0..size).step_by(0x1000) {
            g.mem.map4k(root, va + offset, address + offset, id == 9)?;
        }
        let record = 0x30 + 0x20 * slot;
        fw::wr64(param, record + 8, va).map_err(|_| EINVAL)?;
        fw::wr16(param, record + 0x1c, id as u16).map_err(|_| EINVAL)?;
        slot += 1;
    }
    g.mem.tlb_invalidate(root)?;
    Ok(slot)
}

/// A compute object under a channel: the group's GR context buffers (main, PM, patch: video memory from the
/// kernel-side area) promoted with bInitialize + bNonmapped before the group's first compute object
/// (`NV2080_CTRL_CMD_GPU_PROMOTE_CTX` 0x2080012b on the client's subdevice); the GPU's first also gets the FECS event
/// buffer and the two priv access maps initialized. The golden context first, once per GPU: without it the allocation
/// fails (the first client context GSP-RM would build without one faults).
#[inline(never)]
pub(crate) fn gr_object_alloc(
    g: &mut Ga10xGpu,
    client: u32,
    subdevice: u32,
    parent: u32,
    object: u32,
    class: u32,
    params: &mut [u8],
) -> Result<u32, i32> {
    if g.firmware_manages_contexts() {
        return g.rm_alloc(client, parent, object, class, params);
    }
    let c = g.objs.chan(client, parent).ok_or(EINVAL)?;
    let tsg_handle = g.objs.chan[c].tsg;
    let t = g.objs.tsg(client, tsg_handle).ok_or(EINVAL)?;
    // Ok also when the golden context is in place and only the cleanup of its attempt is pending
    if !g.golden_done || g.golden_held.held {
        if let Err(e) = golden(g) {
            ga10x_gsp::error(g.pci, b"golden context (error)\0", e as u64, 0, 0, 0);
            return Ok(if e == ENOMEM {
                ST_NO_MEMORY
            } else {
                ST_INVALID_STATE
            });
        }
    }
    if !g.objs.tsg[t].ctx_promoted {
        // the parameter block is filled before the buffers are allocated, all but their addresses: after that the
        // only early returns free them
        let mut pb = crate::ga10x_mem::params(0x230)?;
        let p = &mut pb.get()[..0x230];
        let e = |_| EINVAL;
        fw::wr32(p, 0x00, 1).map_err(e)?; // engineType GR0
        fw::wr32(p, 0x0c, client).map_err(e)?; // hChanClient
        fw::wr32(p, 0x10, parent).map_err(e)?; // hObject: the channel
        let mut n = 3usize;
        if !g.gr_global_init {
            for id in [9u16, 10, 11] {
                let pa = g.gr_global_pa[id as usize];
                if pa == 0 {
                    continue;
                }
                let o = 0x30 + 0x20 * n;
                fw::wr64(p, o, pa).map_err(e)?;
                fw::wr64(p, o + 0x10, g.gr_global_size[id as usize]).map_err(e)?;
                fw::wr32(p, o + 0x18, if id == 9 { 5 } else { 4 }).map_err(e)?;
                fw::wr16(p, o + 0x1c, id).map_err(e)?;
                fw::wr8(p, o + 0x1e, 1).map_err(e)?;
                fw::wr8(p, o + 0x1f, 1).map_err(e)?;
                n += 1;
            }
        }
        let ctx = g.ctx_sizes();
        fw::wr32(p, 0x28, n as u32).map_err(e)?;
        for k in 0..3 {
            let o = 0x30 + 0x20 * k;
            fw::wr64(p, o + 0x10, ctx[k]).map_err(e)?;
            fw::wr32(p, o + 0x18, 4).map_err(e)?; // physAttr as NVIDIA's kernel side sent it
            fw::wr16(p, o + 0x1c, k as u16).map_err(e)?; // MAIN, PM, PATCH
            fw::wr8(p, o + 0x1e, 1).map_err(e)?; // bInitialize
            fw::wr8(p, o + 0x1f, 1).map_err(e)?; // bNonmapped
        }
        let mut pa = [0u64; 3];
        for k in 0..3 {
            let a = g.mem.alloc(ctx[k], 0x1000);
            let placed = a.is_some_and(|a| fw::wr64(p, 0x30 + 0x20 * k, a).is_ok());
            if let Some(a) = a {
                pa[k] = a;
            }
            if !placed {
                for (a, sz) in pa.into_iter().zip(ctx) {
                    if a != 0 {
                        g.mem.free(a, sz);
                    }
                }
                return Ok(ST_NO_MEMORY);
            }
        }
        // A kernel-managed VA space needs both the physical buffers and
        // their GPU addresses. For an externally managed space UVM binds
        // the virtual addresses through the existing BindChannel path.
        let vas = g.objs.tsg[t].vas;
        let root = g.objs.vas.iter().find(|v| v.client == client && v.handle == vas)
            .map_or(0, |v| v.root);
        if root != 0 {
            match map_gr_context(g, t, root, p, pa, ctx) {
                Ok(count) => {
                    n = count;
                    fw::wr32(p, 0x28, n as u32).map_err(e)?;
                }
                Err(error) => {
                    if clear_gr_context_maps(g, t, root, ctx).is_ok() {
                        for (addr, size) in pa.into_iter().zip(ctx) {
                            g.mem.free(addr, size);
                        }
                    }
                    return Err(error);
                }
            }
        }
        let st = g.rm_control(client, subdevice, 0x2080_012b, p);
        ga10x_gsp::note(
            g.pci,
            b"client GR context promotion (channel, class, buffers, status)\0",
            u64::from(parent), u64::from(class), n as u64, u64::from(st.unwrap_or(u32::MAX)),
        );
        if st != Ok(0) {
            if st.is_ok() && clear_gr_context_maps(g, t, root, ctx).is_ok() {
                for (addr, size) in pa.into_iter().zip(ctx) {
                    g.mem.free(addr, size);
                }
            }
            return st;
        }
        g.gr_global_init = true;
        g.objs.tsg[t].ctx_promoted = true;
        g.objs.tsg[t].ctx_root = root;
        g.objs.tsg[t].ctx = pa;
        g.objs.tsg[t].ctx_size = ctx;
    }
    let result = g.rm_alloc(client, parent, object, class, params);
    ga10x_gsp::note(
        g.pci,
        b"client GR object RPC (channel, class, bytes, status)\0",
        u64::from(parent), u64::from(class), params.len() as u64, u64::from(result.unwrap_or(u32::MAX)),
    );
    if result == Ok(0) && root_has_graphics_trace() {
        trace_gr_context(g, t, client, parent);
    }
    result
}

fn root_has_graphics_trace() -> bool {
    unsafe extern "C" { fn nv_rs_ga10x_route_trace() -> bool; }
    unsafe { nv_rs_ga10x_route_trace() }
}

#[inline(never)]
fn trace_gr_context(g: &Ga10xGpu, group: usize, client: u32, channel: u32) {
    let Some(channel) = g.objs.chan.iter().find(|ch| ch.client == client && ch.handle == channel) else {
        return;
    };
    let main = g.objs.tsg[group].ctx[0];
    if main == 0 || channel.inst == 0 {
        return;
    }
    let mem = &g.mem;
    ga10x_gsp::note(g.pci, b"GR RAMIN (inst, root, WFI ptr, VEID)\0",
                   channel.inst, g.objs.tsg[group].ctx_root,
                   mem.rd64(channel.inst + 132 * 4),
                   u64::from(mem.rd32(channel.inst + 134 * 4)));
    ga10x_gsp::note(g.pci, b"GR main (PA, VA, patch VA, PM lo)\0",
                   main, gr_group_va(group), mem.rd64(main + 0x14),
                   u64::from(mem.rd32(main + 0x2c)));
    if g.gr_per_subctx_header {
        let header = main + g.objs.tsg[group].ctx_size[0] - u64::from(g.gr_max_subctx) * 0x1000;
        ga10x_gsp::note(g.pci, b"GR VEID0 header (PA, CTL, main VA hi, lo)\0",
                       header, u64::from(mem.rd32(header + 0xc)),
                       u64::from(mem.rd32(header + 0x78)),
                       u64::from(mem.rd32(header + 0x7c)));
    }
}

// ---- channel queries and controls the kernel side answers ----
/// A channel of `client` whose USERD or error notifier is the client's memory object `memory`: `(channel, firmware parent)`.
pub(crate) fn channel_using_memory(g: &Ga10xGpu, client: u32, memory: u32) -> Option<(u32, u32)> {
    if memory == 0 {
        return None;
    }
    g.objs
        .chan
        .iter()
        .find(|c| {
            c.handle != 0 && c.client == client && (c.userd_mem == memory || c.err_mem == memory || c.err_context == memory)
        })
        .map(|c| (c.handle, c.parent))
}

#[inline(never)]
pub(crate) fn channel_chid(g: &mut Ga10xGpu, client: u32, object: u32) -> Option<u32> {
    let c = g.objs.chan(client, object)?;
    Some(g.objs.chan[c].chid)
}

pub(crate) fn set_work_submit_token_index(
    g: &mut Ga10xGpu, client: u32, object: u32, index: u32,
) -> nv_rs_abi::NvStatus {
    use nv_rs_core::rmapi::status;
    let Some(slot) = g.objs.chan(client, object) else {
        return status::INVALID_OBJECT_HANDLE;
    };
    let ch = &mut g.objs.chan[slot];
    if index == 0 {
        return status::INVALID_ARGUMENT;
    }
    if ch.err == 0 {
        return status::OBJECT_NOT_FOUND;
    }
    if (u64::from(index) + 1) * 16 > ch.err_size {
        return status::OUT_OF_RANGE;
    }
    ch.err_index = index;
    status::OK
}

fn ptimer(g: &Ga10xGpu) -> u64 {
    let r = g.mem.regs;
    loop {
        let hi = r.rd(0x9410);
        let lo = r.rd(0x9400);
        if r.rd(0x9410) == hi {
            return u64::from(hi) << 32 | u64::from(lo);
        }
    }
}

/// `NVC36F_CTRL_CMD_GPFIFO_GET_WORK_SUBMIT_TOKEN`: `NV_CTRL_VF_DOORBELL` RUNLIST_ID (22:16) | VECTOR (11:0) = ChID
/// (`kfifoGenerateWorkSubmitTokenHal_GA100`). As `kchannelNotifyWorkSubmitToken`, the token also goes into the
/// channel's error notifier at the configured `NvNotification` slot (1 by default):
/// timeStamp (PTIMER ns), info32 = token, info16 = 0, status = IN_PROGRESS | 0x7fff, the status written last. libcuda
/// reads the token there and rings the doorbell only once it has it.
#[inline(never)]
pub(crate) fn work_submit_token(g: &mut Ga10xGpu, client: u32, object: u32) -> Option<u32> {
    let c = g.objs.chan(client, object)?;
    let ch = g.objs.chan[c];
    let t = g.objs.tsg(client, ch.tsg)?;
    let engine = if g.objs.tsg[t].engine != 0 {
        g.objs.tsg[t].engine
    } else {
        1
    } as usize;
    let token = if engine < g.runlist.len() && g.runlist_valid[engine] {
        u32::from(g.runlist[engine]) << 16 | (ch.chid & 0xfff)
    } else {
        // The host FIFO device table can omit firmware-owned media engines.
        // Ask physical RM for the actual token on that channel.
        let mut value = [0u8; 4];
        let result = g.rm_control(client, object, 0xc36f_0301, &mut value);
        let token = u32::from_le_bytes(value);
        ga10x_gsp::note(g.pci, b"firmware work-submit token (engine, channel, token, status)\0",
                       engine as u64, u64::from(object), u64::from(token),
                       u64::from(result.unwrap_or(u32::MAX)));
        if result != Ok(0) {
            return None;
        }
        token
    };
    if ch.err != 0 && (u64::from(ch.err_index) + 1) * 16 <= ch.err_size {
        let offset = ch.err_offset + u64::from(ch.err_index) * 16;
        // NvNotification: timestamp, info32, then info16 and status (written last).
        let ns = ptimer(g);
        let mut rec = [0u8; 12];
        let _ = fw::wr64(&mut rec, 0, ns);
        let _ = fw::wr32(&mut rec, 8, token);
        let tail = 0xffff_0000u32.to_le_bytes();
        unsafe {
            if nv_rs_rmapi_os_kernel_write(ch.err, offset, rec.as_ptr(), rec.len()) != 0 {
                return None;
            }
            core::sync::atomic::fence(core::sync::atomic::Ordering::Release);
            if nv_rs_rmapi_os_kernel_write(ch.err, offset + 12, tail.as_ptr(), tail.len()) != 0 {
                return None;
            }
        }
    }
    Some(token)
}

#[inline(never)]
pub(crate) fn trace_gr_progress(g: &Ga10xGpu, client: u32) {
    for channel in &g.objs.chan {
        if channel.client != client || channel.handle == 0 {
            continue;
        }
        let graphics = g.objs.tsg.iter().any(|group| {
            group.client == client && group.handle == channel.tsg && group.engine <= 1
        });
        if !graphics {
            continue;
        }
        ga10x_gsp::note(
            g.pci,
            b"GR USERD (ChID, GP_GET, GP_PUT, REF)\0",
            u64::from(channel.chid),
            u64::from(g.mem.rd32(channel.userd_pa + 34 * 4)),
            u64::from(g.mem.rd32(channel.userd_pa + 35 * 4)),
            u64::from(g.mem.rd32(channel.userd_pa + 18 * 4)),
        );
        let read = |dword: u64| u64::from(g.mem.rd32(channel.userd_pa + dword * 4));
        ga10x_gsp::note(
            g.pci,
            b"GR USERD pushbuffer (ChID, get, top-level get, put)\0",
            u64::from(channel.chid),
            read(24) << 32 | read(17),
            read(23) << 32 | read(22),
            read(19) << 32 | read(16),
        );
        break;
    }
}

/// UVM stops a channel before it unmaps the channel's context buffers (`uvm_va_space_destroy` ->
/// `remove_gpu_va_space`). NVIDIA's UVM (`nvGpuOpsStopChannel`) sends `NVA06F_CTRL_CMD_STOP_CHANNEL` (0xa06f0112,
/// bImmediate = 1) on the channel, then for a GR channel `NV2080_CTRL_CMD_GPU_EVICT_CTX` (0x2080012c: engineType GR0,
/// hClient, ChID 0, hChanClient, hObject; 20 bytes) on its session's subdevice, so the engine saves the context while
/// the buffers are still mapped. Here on the channel's own client and subdevice. Returns the first RM error.
#[inline(never)]
pub(crate) fn stop_channel(
    g: &mut Ga10xGpu,
    client: u32,
    subdevice: u32,
    handle: u32,
) -> Result<u32, i32> {
    let c = g.objs.chan(client, handle).ok_or(EINVAL)?;
    let tsg = g.objs.chan[c].tsg;
    let engine = g.objs.tsg(client, tsg).map_or(1, |t| {
        if g.objs.tsg[t].engine != 0 {
            g.objs.tsg[t].engine
        } else {
            1
        }
    });
    let mut p = [1u8];
    let st = g.rm_control(client, handle, 0xa06f_0112, &mut p)?;
    let mut st2 = 0u32;
    if engine == 1 && subdevice != 0 {
        let mut e = [0u8; 20];
        for (o, v) in [(0usize, 1u32), (4, client), (12, client), (16, handle)] {
            fw::wr32(&mut e, o, v).map_err(|_| EINVAL)?;
        }
        st2 = g.rm_control(client, subdevice, 0x2080_012c, &mut e)?;
    }
    if st != 0 || st2 != 0 {
        ga10x_gsp::error(
            g.pci,
            b"stop channel: STOP_CHANNEL, EVICT_CTX status (handle)\0",
            u64::from(st),
            u64::from(st2),
            u64::from(handle),
            0,
        );
    }
    Ok(if st != 0 { st } else { st2 })
}

/// UVM_REGISTER_CHANNEL: runlist, group index, and the context buffers UVM maps into the VA space, by PROMOTE_CTX
/// id (as NVIDIA's UVM bound them on this card: MAIN 0, PM 1, PATCH 2 of the group; BUNDLE_CB 3, PAGEPOOL 4,
/// ATTRIBUTE_CB 5, RTV_CB 6, FECS_EVENT 9 (system memory: bit 63 of the address), PRIV_ACCESS_MAP 10,
/// UNRESTRICTED_PRIV_ACCESS_MAP 11 of the GPU).
#[inline(never)]
pub(crate) fn channel_info(
    g: &mut Ga10xGpu,
    client: u32,
    handle: u32,
    ids: &mut [u32; 12],
    pa: &mut [u64; 12],
    size: &mut [u64; 12],
) -> Option<(u32, u32, usize)> {
    let c = g.objs.chan(client, handle)?;
    let t = g.objs.tsg(client, g.objs.chan[c].tsg)?;
    let tsg = g.objs.tsg[t];
    let engine = if tsg.engine != 0 { tsg.engine } else { 1 } as usize;
    let runlist = if engine < g.runlist.len() {
        u32::from(g.runlist[engine])
    } else {
        0
    };
    let mut k = 0usize;
    if tsg.ctx_promoted {
        for (id, sz) in [
            (0u32, fw::align_up(tsg.ctx_size[0], 0x1000)),
            (1, fw::align_up(tsg.ctx_size[1], 0x1000)),
            (2, fw::align_up(tsg.ctx_size[2], 0x1000)),
        ] {
            ids[k] = id;
            pa[k] = tsg.ctx[id as usize];
            size[k] = sz;
            k += 1;
        }
        for id in [3usize, 4, 5, 6, 9, 10, 11] {
            if g.gr_global_pa[id] == 0 {
                continue;
            }
            ids[k] = id as u32;
            pa[k] = g.gr_global_pa[id] | if id == 9 { 1 << 63 } else { 0 };
            size[k] = g.gr_global_size[id];
            k += 1;
        }
    }
    Some((runlist, t as u32, k))
}

/// The binding: PROMOTE_CTX with each buffer's GPU VA (bInitialize 0, bNonmapped 0) on the client's subdevice, as
/// NVIDIA's UVM `BindChannelResources` did (hChanClient = the channel's client, hObject = the channel).
#[inline(never)]
pub(crate) fn bind_channel(
    g: &mut Ga10xGpu,
    client: u32,
    subdevice: u32,
    handle: u32,
    ids: &[u32],
    vas: &[u64],
) -> Result<u32, i32> {
    let n = ids.len().min(vas.len());
    if n > 16 {
        return Err(EINVAL);
    }
    let mut pb = crate::ga10x_mem::params(0x230)?;
    let p = &mut pb.get()[..0x230];
    let e = |_| EINVAL;
    fw::wr32(p, 0x00, 1).map_err(e)?;
    fw::wr32(p, 0x0c, client).map_err(e)?;
    fw::wr32(p, 0x10, handle).map_err(e)?;
    fw::wr32(p, 0x28, n as u32).map_err(e)?;
    for i in 0..n {
        fw::wr64(p, 0x30 + 0x20 * i + 0x08, vas[i]).map_err(e)?;
        fw::wr16(p, 0x30 + 0x20 * i + 0x1c, ids[i] as u16).map_err(e)?;
    }
    g.rm_control(client, subdevice, 0x2080_012b, p)
}

/// Controls whose answer NVIDIA's kernel side shapes from GSP-RM's: `NV2080_CTRL_CMD_GPU_GET_ENGINES_V2`
/// (0x20800170: only the engines it exposes) and `NV2080_CTRL_CMD_CE_GET_ALL_CAPS` (0x20802a0a: the exposed CEs
/// present, the first two non-GR CEs given SYSMEM_READ and SYSMEM_WRITE).
#[inline(never)]
pub(crate) fn kernel_view(g: &mut Ga10xGpu, cmd: u32, p: &mut [u8]) {
    let r620 = g.wire_abi() == GspAbiVersion::R620;
    if !r620 && g.mem.info.engine_caps[0] == 0 {
        return;
    }
    if cmd == 0x2080_0170 && p.len() >= 4 {
        let n = (fw::rd32(p, 0).unwrap_or(0) as usize).min((p.len() - 4) / 4);
        let mut k = 0usize;
        for i in 0..n {
            let t = fw::rd32(p, 4 + 4 * i).unwrap_or(0);
            let exposed = if r620 {
                t != 0x26
                    && Ga10xGpu::copy_engine_index(t)
                        .is_none_or(|index| g.copy_engine_available(index))
            } else {
                g.mem.engine_exposed(t)
            };
            if exposed {
                let _ = fw::wr32(p, 4 + 4 * k, t);
                k += 1;
            }
        }
        for i in k..n {
            let _ = fw::wr32(p, 4 + 4 * i, 0);
        }
        let _ = fw::wr32(p, 0, k as u32);
    } else if cmd == 0x2080_2a0a && p.len() >= 0x88 {
        let (mut present, mut rd, mut wr) = (0u64, None, None);
        for i in 0..64usize {
            let exposed = if r620 {
                g.copy_engine_available(i as u32)
            } else {
                i < 10 && g.mem.engine_exposed(9 + i as u32)
            };
            if !exposed {
                p[2 * i] = 0;
                p[2 * i + 1] = 0;
                continue;
            }
            if !r620 && p[2 * i] == 0 && p[2 * i + 1] == 0 {
                continue;
            }
            present |= 1 << i;
            if p[2 * i] & 0x01 == 0 {
                if rd.is_none() {
                    rd = Some(i);
                } else if wr.is_none() {
                    wr = Some(i);
                }
            }
        }
        if let Some(i) = rd {
            p[2 * i] |= 0x04; // SYSMEM_READ
        }
        if let Some(i) = wr {
            p[2 * i] |= 0x08; // SYSMEM_WRITE
        }
        let _ = fw::wr64(p, 0x80, present);
    }
}

/// `NV0080_CTRL_CMD_DMA_SET_PAGE_DIRECTORY` (0x00801813 on the device: physAddress, numEntries, flags (APERTURE 1:0
/// 0 = video memory, 1 = coherent system; ALL_CHANNELS 3), hVASpace, chId, subDeviceId (instance + 1), pasid; 0x20
/// bytes; as NVIDIA's UVM: 4 entries, flags 8, subDeviceId 1, pasid 0xffffffff).
#[inline(never)]
pub(crate) fn set_page_directory(
    g: &mut Ga10xGpu,
    client: u32,
    device: u32,
    vas: u32,
    root: u64,
    sysmem: bool,
) -> Result<u32, i32> {
    let mut p = [0u8; 0x20];
    let e = |_| EINVAL;
    fw::wr64(&mut p, 0, root).map_err(e)?;
    fw::wr32(&mut p, 0x08, 4).map_err(e)?;
    fw::wr32(&mut p, 0x0c, (1 << 3) | u32::from(sysmem)).map_err(e)?;
    fw::wr32(&mut p, 0x10, vas).map_err(e)?;
    fw::wr32(&mut p, 0x18, 1).map_err(e)?;
    fw::wr32(&mut p, 0x1c, u32::MAX).map_err(e)?;
    g.rm_control(client, device, 0x0080_1813, &mut p)
}

/// `NV0080_CTRL_CMD_DMA_UNSET_PAGE_DIRECTORY` (0x00801814: hVASpace, subDeviceId).
#[inline(never)]
pub(crate) fn unset_page_directory(
    g: &mut Ga10xGpu,
    client: u32,
    device: u32,
    vas: u32,
) -> Result<u32, i32> {
    let mut p = [0u8; 8];
    fw::wr32(&mut p, 0, vas).map_err(|_| EINVAL)?;
    fw::wr32(&mut p, 4, 1).map_err(|_| EINVAL)?;
    g.rm_control(client, device, 0x0080_1814, &mut p)
}

/// `NV2080_CTRL_CMD_TIMER_GET_GPU_CPU_TIME_CORRELATION_INFO` for the CPU clocks, as NVIDIA's kernel side
/// (`subdevice_ctrl_timer_kernel.c`): GSP-RM cannot read them. Params (264 B): cpuClkId u8, sampleCount u8,
/// samples[16] { u64 cpuTime, u64 gpuTime } at +8. `None`: the GSP's own clock, GSP-RM answers.
#[inline(never)]
pub(crate) fn time_correlation(g: &mut Ga10xGpu, p: &mut [u8]) -> Option<u32> {
    if p.len() < 264 {
        return Some(ST_INVALID_ARGUMENT);
    }
    let (id, n) = (p[0], usize::from(p[1]));
    if id >> 4 == 1 {
        return None;
    }
    if id >> 4 != 0 || n > 16 {
        return Some(ST_INVALID_ARGUMENT);
    }
    let clock = match id & 0xf {
        1 => 1, // OSTIME: microseconds since the epoch
        2 => 2, // TSC
        3 => 3, // PLATFORM_API: CLOCK_MONOTONIC_RAW, ns
        _ => return Some(ST_NOT_SUPPORTED),
    };
    for i in 0..n {
        let o = 8 + 16 * i;
        if clock == 3 {
            // the GPU time between two CPU reads, the pair with the shortest gap of three
            let r = g.mem.regs;
            let (mut best, mut cpu, mut gpu) = (u64::MAX, 0u64, 0u64);
            for _ in 0..3 {
                let hi = r.rd(0x9410);
                let a = unsafe { nv_rs_os_cpu_clock(3) };
                let lo = r.rd(0x9400);
                let b = unsafe { nv_rs_os_cpu_clock(3) };
                if r.rd(0x9410) != hi || b < a {
                    continue;
                }
                if b - a < best {
                    best = b - a;
                    cpu = a + (b - a) / 2;
                    gpu = u64::from(hi) << 32 | u64::from(lo);
                }
            }
            if best == u64::MAX {
                cpu = unsafe { nv_rs_os_cpu_clock(3) };
                gpu = ptimer(g);
            }
            let _ = fw::wr64(p, o, cpu);
            let _ = fw::wr64(p, o + 8, gpu);
        } else {
            let _ = fw::wr64(p, o, unsafe { nv_rs_os_cpu_clock(clock) });
            let _ = fw::wr64(p, o + 8, ptimer(g));
        }
    }
    Some(0)
}

// ---- object lifetime ----

/// An object of the GPU went away in GSP-RM: its kernel-side state and memory go.
#[inline(never)]
pub(crate) fn obj_free(g: &mut Ga10xGpu, client: u32, object: u32) {
    if let Some(c) = g.objs.chan(client, object) {
        chan_release(g, c);
    }
    if let Some(i) = g
        .objs
        .share
        .iter()
        .position(|s| s.handle == object && s.client == client)
    {
        share_release(g, i);
    }
    if let Some(t) = g.objs.tsg(client, object) {
        tsg_release(g, t);
    }
    if let Some(i) = g
        .objs
        .vas
        .iter()
        .position(|v| v.handle == object && v.client == client)
    {
        vas_release(g, i);
    }
}

/// A client went away in GSP-RM (with everything below it).
#[inline(never)]
pub(crate) fn client_free(g: &mut Ga10xGpu, client: u32) {
    for i in 0..MAX_CHAN {
        if g.objs.chan[i].handle != 0 && g.objs.chan[i].client == client {
            chan_release(g, i);
        }
    }
    for i in 0..MAX_SHARE {
        if g.objs.share[i].handle != 0 && g.objs.share[i].client == client {
            share_release(g, i);
        }
    }
    for i in 0..MAX_TSG {
        if g.objs.tsg[i].handle != 0 && g.objs.tsg[i].client == client {
            tsg_release(g, i);
        }
    }
    for i in 0..MAX_VAS {
        if g.objs.vas[i].handle != 0 && g.objs.vas[i].client == client {
            vas_release(g, i);
        }
    }
}

/// The GPU's GSP-RM session ends: all kernel-side object state goes.
#[inline(never)]
pub(crate) fn release_all(g: &mut Ga10xGpu) {
    for i in 0..MAX_CHAN {
        if g.objs.chan[i].handle != 0 {
            chan_release(g, i);
        }
    }
    for i in 0..MAX_TSG {
        if g.objs.tsg[i].handle != 0 {
            tsg_release(g, i);
        }
    }
    for i in 0..MAX_SHARE {
        if g.objs.share[i].handle != 0 {
            g.objs.share[i].handle = 0;
        }
    }
    for i in 0..MAX_VAS {
        if g.objs.vas[i].handle != 0 {
            vas_release(g, i);
        }
    }
    let fecs = g.gr_global_pa[9];
    g.sys.free(fecs, g.gr_global_size[9]);
    g.gr_global_pa[9] = 0;
}
