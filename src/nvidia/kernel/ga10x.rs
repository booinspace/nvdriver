//! GA10x GPUs run by GSP-RM: the per-GPU state, its lifetime, and the RM RPCs the kernel side sends.
//!
//! A GA10x GPU is booted at its first runtime open (`gsp_bringup::boot_gsp_rm`) and stays up until the GPU is
//! removed (`nv_rs_rmapi_gpu_remove`); later opens find it running. The state is published in a slot table that
//! escapes read without a lock: a slot is reserved (`BOOTING`) before the boot, its fields are written, and only
//! then is it marked `ACTIVE` with release ordering; readers load the state with acquire ordering and see a slot
//! only once it is complete. Teardown marks the slot `ENDING` first. Everything else (RPCs, the kernel-side
//! memory, the object tables) runs under the RM API node's lock, or in the boot before the slot is published.
use core::ffi::c_void;
use core::ptr;
use core::sync::atomic::{AtomicPtr, AtomicU32, Ordering};

use crate::ga10x_events::Events;
use crate::ga10x_gsp::{
    self, Ga10xGsp, Heap, PciInfo, EBUSY, EINVAL, EIO, ENODEV, ENOMEM, EREMOTEIO,
};
use crate::ga10x_mem::Ga10xMem;
use crate::ga10x_objects::{GoldenTemps, Objects, SysPool};
use nv_rs_core::gpu::ga10x_gsp::{self as fw, function};
use nv_rs_core::gpu::gsp_rpc::{
    GspAbiVersion, FREE_PAYLOAD_BYTES, RM_ALLOC_HEADER_BYTES, RM_CONTROL_HEADER_BYTES,
};

unsafe extern "C" {
    fn nv_rs_ga10x_gsp_enabled() -> bool;
    fn nv_rs_pci_gpu_id(pci: *mut c_void) -> u32;
    fn nv_rs_ga10x_pci_info(pci: *mut c_void, info: *mut PciInfo) -> i32;
    fn nv_rs_runtime_park(pci: *mut c_void);
    fn nv_rs_rm_api_lock();
    fn nv_rs_rm_api_unlock();
    fn nv_rs_rmapi_node_lock();
    fn nv_rs_rmapi_node_unlock();
}

const MAX_GPUS: usize = 8;
const FREE: u32 = 0;
const BOOTING: u32 = 1;
const ACTIVE: u32 = 2;
const ENDING: u32 = 3;

struct Slot {
    state: AtomicU32,
    gpu_id: AtomicU32,
    gpu: AtomicPtr<Ga10xGpu>,
}

#[allow(clippy::declare_interior_mutable_const)]
const EMPTY: Slot = Slot {
    state: AtomicU32::new(FREE),
    gpu_id: AtomicU32::new(0),
    gpu: AtomicPtr::new(ptr::null_mut()),
};
static SLOTS: [Slot; MAX_GPUS] = [EMPTY; MAX_GPUS];

/// GR context buffers of a GA102 by `NV0080_CTRL_FIFO_GET_ENGINE_CONTEXT_PROPERTIES_ENGINE_ID` (GRAPHICS 0,
/// GRAPHICS_PM 9, PATCH 0x10, BUNDLE_CB 0x11, PAGEPOOL_GLOBAL 0x12, ATTRIBUTE_CB 0x13, RTV_CB_GLOBAL 0x14,
/// FECS_EVENT 0x17, PRIV_ACCESS_MAP 0x18), from GSP-RM.
pub(crate) const GR_ENGINE_IDS: usize = 0x1a;

/// One GA10x GPU. Valid all-zero.
pub(crate) struct Ga10xGpu {
    pub gpu_id: u32,
    pub pci: *mut c_void,
    gsp: *mut Ga10xGsp,
    pub mem: Ga10xMem,
    pub sys: SysPool,
    pub objs: Objects,
    pub ev: Events,
    pub display: crate::ga10x_display::Display,
    /// One RPC's parameters and reply (`fw::MAX_RPC_PAYLOAD` + header room).
    scratch: *mut u8,
    pub gr_size: [u32; GR_ENGINE_IDS],
    pub gr_align: [u32; GR_ENGINE_IDS],
    /// `NV2080_CTRL_GR_INFO_INDEX_MAX_SUBCTX_COUNT` (`0x20800a2a` engine 0 offset `0x164`).
    pub gr_max_subctx: u32,
    /// `NV2080_CTRL_CMD_INTERNAL_STATIC_KGR_GET_PER_SUBCTX_HEADER_SUPPORT` (`0x20800a48` engine 0).
    pub gr_per_subctx_header: bool,
    /// The GPU's global GR buffers by PROMOTE_CTX id: BUNDLE_CB 3, PAGEPOOL 4, ATTRIBUTE_CB 5, RTV_CB 6 (video
    /// memory), FECS_EVENT 9 (system memory), PRIV_ACCESS_MAP 10, UNRESTRICTED_PRIV_ACCESS_MAP 11 (video memory).
    pub gr_global_pa: [u64; 12],
    pub gr_global_size: [u64; 12],
    pub gr_global_init: bool,
    pub golden_done: bool,
    /// A golden attempt whose client free failed: its temporaries, kept until a later free of that client succeeds.
    pub golden_held: GoldenTemps,
    /// Runlist of each RM engine type (`NV2080_ENGINE_TYPE`: GR0 1, COPY0.. 9..), from GSP-RM's device info.
    pub runlist: [u8; 0x40],
    pub runlist_valid: [bool; 0x40],
    pub stubbed_ce_mask: u32,
    gc6_blockers: u32,
}

const SCRATCH_BYTES: usize = fw::MAX_ELEMENT_BYTES;

impl Ga10xGpu {
    pub fn wire_abi(&self) -> GspAbiVersion {
        unsafe { &*self.gsp }.wire_abi()
    }

    pub fn firmware_manages_contexts(&self) -> bool {
        unsafe { &*self.gsp }.firmware_manages_contexts()
    }

    // (hUserdMemory, userdOffset, shift of fields from engineType onwards).
    pub fn channel_offsets(&self) -> (usize, usize, usize) {
        match self.wire_abi() {
            GspAbiVersion::R620 => (0x24, 0x48, 8),
            _ => (0x20, 0x40, 0),
        }
    }

    pub fn gc6_blocker(&mut self, action: u32) -> u32 {
        use nv_rs_core::rmapi::status;
        unsafe extern "C" {
            fn nv_rs_pci_power_hold_active(pci: *mut c_void) -> i32;
            fn nv_rs_pci_power_put(pci: *mut c_void);
        }
        match action {
            1 if self.gc6_blockers != u32::MAX => {
                if unsafe { nv_rs_pci_power_hold_active(self.pci) } != 0 {
                    return status::INVALID_STATE.0;
                }
                self.gc6_blockers += 1;
            }
            2 if self.gc6_blockers != 0 => {
                self.gc6_blockers -= 1;
                unsafe { nv_rs_pci_power_put(self.pci) };
            }
            _ => return status::INVALID_ARGUMENT.0,
        }
        status::OK.0
    }

    pub fn copy_engine_index(engine: u32) -> Option<u32> {
        match engine {
            0x09..=0x12 => Some(engine - 0x09),
            0x34..=0x3d => Some(engine - 0x34 + 10),
            _ => None,
        }
    }

    pub fn copy_engine_available(&self, index: u32) -> bool {
        let engine = match index {
            0..=9 => 0x09 + index,
            10..=19 => 0x34 + index - 10,
            _ => return false,
        };
        self.runlist_valid[engine as usize] && self.stubbed_ce_mask & (1 << index) == 0
    }

    pub fn boot_id(&self) -> nv_rs_core::gpu::chip_arch::BootId {
        if self.gsp.is_null() {
            return nv_rs_core::gpu::chip_arch::BootId::from_pmc_boot(0, 0);
        }
        unsafe { (*self.gsp).boot_id }
    }

    /// Exact per-GPU `(main, pm, patch)` GR context buffer sizes matching 580.178.04
    /// `kgraphicsGetMainCtxBufferSize_IMPL` + `kgrctxAlloc{MainCtx,Pm,Patch}Buffer_IMPL`:
    /// `0x20800a32` (`gr_size[0]`, `gr_size[9]`, `gr_size[0x10]`), plus the per-subcontext header
    /// pages (`align_up(main, 4K) + max_subctx * 4K`) when `0x20800a48` reports
    /// `bPerSubctxHeaderSupported` and `0x20800a2a` (`+0x164`) reports `max_subctx`.
    /// Falls back to architecture defaults only when a queried slot is 0.
    pub fn ctx_sizes(&self) -> [u64; 3] {
        let fallback = self
            .boot_id()
            .arch_family()
            .map(crate::ga10x_objects::ctx_sizes_for_family)
            .unwrap_or([0x19_6000, 0x1_1b00, 0x5000]);
        let main = if self.gr_size[0] != 0 {
            fw::main_ctx_buffer_size(
                self.gr_size[0],
                self.gr_max_subctx,
                self.gr_per_subctx_header,
            )
        } else {
            fallback[0]
        };
        let pick = |queried: u32, fb: u64| {
            if queried != 0 {
                u64::from(queried)
            } else {
                fb
            }
        };
        [
            main,
            pick(self.gr_size[9], fallback[1]),
            pick(self.gr_size[0x10], fallback[2]),
        ]
    }

    /// Returns `(gpfifo_channel_class, gr_3d_class)` for golden context capture across all GSP-RM
    /// generations (Turing through Blackwell/Rubin).
    pub fn golden_classes(&self) -> (u32, u32) {
        use nv_rs_core::gpu::chip_arch::ArchFamily;
        let Some(profile) = self.boot_id().profile() else {
            return (0xc56f, 0xc797);
        };
        match profile.family {
            ArchFamily::Turing => (0xc46f, 0xc597),
            ArchFamily::Ampere if profile.boot42_impl == 0x0 => (0xc56f, 0xc697),
            ArchFamily::Ampere => (0xc56f, 0xc797),
            ArchFamily::Ada => (0xc56f, 0xc997),
            ArchFamily::Hopper => (0xc86f, 0xcb97),
            ArchFamily::Blackwell1 | ArchFamily::Blackwell2 | ArchFamily::Rubin => (0xc96f, 0xcd97),
            _ => (0xc56f, 0xc797),
        }
    }

    fn scratch(&mut self, len: usize) -> Result<&mut [u8], i32> {
        if len > SCRATCH_BYTES {
            return Err(EINVAL);
        }
        let s = unsafe { core::slice::from_raw_parts_mut(self.scratch, SCRATCH_BYTES) };
        fw::zero(&mut s[..len]);
        Ok(&mut s[..len])
    }

    /// The RPC with the payload in `scratch[..tx_len]`; the reply replaces it. `(rpc_result, reply bytes)`.
    fn rpc_scratch(&mut self, function: u32, tx_len: usize) -> Result<(u32, usize), i32> {
        let s = unsafe { core::slice::from_raw_parts_mut(self.scratch, SCRATCH_BYTES) };
        let gsp = unsafe { &mut *self.gsp };
        gsp.rpc_inplace(function, s, tx_len)
    }

    /// `GSP_RM_ALLOC` (`rpc_gsp_rm_alloc_v03_00`): the RM status, with the parameters GSP-RM wrote back.
    #[inline(never)]
    pub fn rm_alloc(
        &mut self,
        client: u32,
        parent: u32,
        object: u32,
        class: u32,
        params: &mut [u8],
    ) -> Result<u32, i32> {
        let h = RM_ALLOC_HEADER_BYTES;
        // R620 adds trailing fields to these allocation structures. The
        // legacy prefix keeps its layout. The fields owned by kernel RM
        // start zeroed, so GSP RM can assign the channel-group ID itself.
        let len = if self.wire_abi() == GspAbiVersion::R620 {
            match (class, params.len()) {
                (0xa06c, 20) => 32,
                (0x9067, 12) => 16,
                (_, len) => len,
            }
        } else {
            params.len()
        };
        let b = self.scratch(h + len)?;
        let w = |b: &mut [u8], o, v| fw::wr32(b, o, v).map_err(|_| EINVAL);
        w(b, 0, client)?;
        w(b, 4, parent)?;
        w(b, 8, object)?;
        w(b, 12, class)?;
        w(b, 20, len as u32)?;
        fw::copy(&mut b[h..], params);
        let (res, n) = self.rpc_scratch(function::GSP_RM_ALLOC, h + len)?;
        let b = unsafe { core::slice::from_raw_parts(self.scratch, SCRATCH_BYTES) };
        let st = if res != 0 {
            res
        } else {
            fw::rd32(b, 16).unwrap_or(0x40)
        };
        if len > 0 && n >= h + len {
            fw::copy(params, &b[h..h + len]);
        }
        Ok(st)
    }

    /// `GSP_RM_CONTROL` (`rpc_gsp_rm_control_v03_00`): the RM status; the parameters come back only on success (on
    /// an error the caller keeps its own answer).
    #[inline(never)]
    pub fn rm_control(
        &mut self,
        client: u32,
        object: u32,
        cmd: u32,
        params: &mut [u8],
    ) -> Result<u32, i32> {
        let h = RM_CONTROL_HEADER_BYTES;
        let len = params.len();
        let b = self.scratch(h + len)?;
        let w = |b: &mut [u8], o, v| fw::wr32(b, o, v).map_err(|_| EINVAL);
        w(b, 0, client)?;
        w(b, 4, object)?;
        w(b, 8, cmd)?;
        w(b, 16, len as u32)?;
        fw::copy(&mut b[h..], params);
        let (res, n) = self.rpc_scratch(function::GSP_RM_CONTROL, h + len)?;
        let b = unsafe { core::slice::from_raw_parts(self.scratch, SCRATCH_BYTES) };
        let st = if res != 0 {
            res
        } else {
            fw::rd32(b, 12).unwrap_or(0x40)
        };
        if st == 0 && len > 0 && n >= h + len {
            fw::copy(params, &b[h..h + len]);
        }
        Ok(st)
    }

    /// `FREE` (`rpc_free_v03_00`): the RM status.
    #[inline(never)]
    pub fn rm_free(&mut self, client: u32, parent: u32, object: u32) -> Result<u32, i32> {
        let b = self.scratch(FREE_PAYLOAD_BYTES)?;
        for (o, v) in [(0usize, client), (4, parent), (8, object)] {
            fw::wr32(b, o, v).map_err(|_| EINVAL)?;
        }
        let (res, _) = self.rpc_scratch(function::FREE, FREE_PAYLOAD_BYTES)?;
        let b = unsafe { core::slice::from_raw_parts(self.scratch, SCRATCH_BYTES) };
        Ok(if res != 0 {
            res
        } else {
            fw::rd32(b, 12).unwrap_or(0x40)
        })
    }

    /// DUP_OBJECT carries the seven inline NVOS55 words.
    pub fn rm_dup_object(&mut self, params: &[u8]) -> Result<u32, i32> {
        const LEN: usize = 28;
        if params.len() < LEN {
            return Err(EINVAL);
        }
        let bytes = self.scratch(LEN)?;
        fw::copy(bytes, &params[..LEN]);
        let (status, _) = self.rpc_scratch(function::DUP_OBJECT, LEN)?;
        let reply = unsafe { core::slice::from_raw_parts(self.scratch, LEN) };
        Ok(if status == 0 { fw::rd32(reply, 24).unwrap_or(0x40) } else { status })
    }

    /// A control on GSP-RM's internal subdevice (the kernel side's own queries); RM errors as `EREMOTEIO`.
    #[inline(never)]
    fn internal_control(&mut self, cmd: u32, params: &mut [u8]) -> Result<(), i32> {
        let (c, s) = (self.mem.info.client, self.mem.info.subdevice);
        match self.rm_control(c, s, cmd, params)? {
            0 => Ok(()),
            st => {
                ga10x_gsp::error(
                    self.pci,
                    b"internal control failed (command, status)\0",
                    u64::from(cmd),
                    u64::from(st),
                    0,
                    0,
                );
                Err(EREMOTEIO)
            }
        }
    }

    // ---- facts from GSP-RM at boot ----
    #[inline(never)]
    fn static_info(&mut self) -> Result<fw::StaticInfo, i32> {
        if let Some(info) = unsafe { &*self.gsp }.r620_static_info() {
            let (heap_base, heap_limit) = info.client_heap.ok_or(EIO)?;
            return Ok(fw::StaticInfo {
                fb_length: info.fb_length,
                bar1_pde: info.bar1_pde_base,
                bar2_pde: info.bar2_pde_base,
                split_vas: info.split_vas,
                client: info.internal_client,
                device: info.internal_device,
                subdevice: info.internal_subdevice,
                uuid: info.uuid,
                heap_base,
                heap_limit,
                // The R620 host view uses the FIFO device table and the CE stub mask.
                engine_caps: [0; 3],
            });
        }
        let b = self.scratch(fw::static_info::BYTES)?;
        let _ = b;
        let (res, n) = self.rpc_scratch(function::GET_GSP_STATIC_INFO, fw::static_info::BYTES)?;
        if res != 0 || n < fw::static_info::BYTES {
            ga10x_gsp::error(
                self.pci,
                b"GET_GSP_STATIC_INFO (result, length)\0",
                u64::from(res),
                n as u64,
                0,
                0,
            );
            return Err(EIO);
        }
        let b = unsafe { core::slice::from_raw_parts(self.scratch, SCRATCH_BYTES) };
        let s = fw::parse_static_info(&b[..fw::static_info::BYTES]).map_err(|_| EIO)?;
        ga10x_gsp::note(
            self.pci,
            b"static info: FB length, heap base, limit, BAR1 root\0",
            s.fb_length,
            s.heap_base,
            s.heap_limit,
            s.bar1_pde,
        );
        ga10x_gsp::note(
            self.pci,
            b"static info: internal client, device, subdevice, engineCaps[0]\0",
            u64::from(s.client),
            u64::from(s.device),
            u64::from(s.subdevice),
            u64::from(s.engine_caps[0]),
        );
        Ok(s)
    }

    /// `NV2080_CTRL_CMD_INTERNAL_STATIC_KGR_GET_CONTEXT_BUFFERS_INFO` (0x20800a32): `engineContextBuffersInfo[8][0x1a]`
    /// of { size, alignment }; GR0's kept. Also queries `0x20800a2a` (`max_subctx` at `+0x164`) and
    /// `0x20800a48` (`bPerSubctxHeaderSupported`) as in `kgraphicsLoadStaticInfo_KERNEL`. Then the global buffers.
    #[inline(never)]
    fn gr_buffer_info(&mut self) -> Result<(), i32> {
        // INTERNAL_STATIC_KGR_GET_INFO is eight engines of index/value
        // pairs. R620 extends NV0080_CTRL_GR_INFO_MAX_SIZE from 58 to 63.
        let info_size = if self.wire_abi() == GspAbiVersion::R620 {
            8 * 63 * 8
        } else {
            8 * 58 * 8
        };
        let mut p = crate::ga10x_mem::params(info_size)?;
        self.internal_control(0x2080_0a32, &mut p.get()[..0x680])?;
        {
            let b = p.get();
            for i in 0..GR_ENGINE_IDS {
                self.gr_size[i] = fw::rd32(b, 8 * i).unwrap_or(0);
                self.gr_align[i] = fw::rd32(b, 8 * i + 4).unwrap_or(0);
            }
        }
        let (client, subdevice) = (self.mem.info.client, self.mem.info.subdevice);
        let info = &mut p.get()[..info_size];
        fw::zero(info);
        let info_status = self.rm_control(client, subdevice, 0x2080_0a2a, info)?;
        if info_status == 0 {
            self.gr_max_subctx = fw::rd32(info, 0x164).unwrap_or(0);
        }
        let props = &mut p.get()[..8];
        fw::zero(props);
        let props_status = self.rm_control(client, subdevice, 0x2080_0a48, props)?;
        if props_status == 0 {
            self.gr_per_subctx_header = fw::rd8(props, 0).unwrap_or(0) != 0;
        }
        ga10x_gsp::note(
            self.pci,
            b"GR0 subcontexts (info status, PDB status, count, separate headers)\0",
            u64::from(info_status), u64::from(props_status),
            u64::from(self.gr_max_subctx), u64::from(self.gr_per_subctx_header),
        );
        let ctx = self.ctx_sizes();
        ga10x_gsp::note(
            self.pci,
            b"GR0 context buffers: main, PM, patch, FECS event\0",
            ctx[0],
            ctx[1],
            ctx[2],
            u64::from(self.gr_size[0x17]),
        );
        const IDS: [usize; 6] = [3, 4, 5, 6, 10, 11];
        const ENG: [usize; 6] = [0x11, 0x12, 0x13, 0x14, 0x18, 0x18];
        for i in 0..6 {
            let sz = fw::align_up(u64::from(self.gr_size[ENG[i]]), 0x1000);
            self.gr_global_size[IDS[i]] = sz;
            if sz != 0 {
                let align = u64::from(self.gr_align[ENG[i]]).max(0x1000);
                self.gr_global_pa[IDS[i]] = self.mem.alloc(sz, align).ok_or(ENOMEM)?;
            }
        }
        let fecs = fw::align_up(u64::from(self.gr_size[0x17]), 0x1000);
        self.gr_global_size[9] = fecs;
        if fecs != 0 {
            self.gr_global_pa[9] = self.sys.alloc(fecs)?;
        }
        Ok(())
    }

    /// `NV2080_CTRL_CMD_FIFO_GET_DEVICE_INFO_TABLE` (0x20801112): baseIndex, numEntries, bMore, then 32 entries of
    /// The R620 entry extends engineData from 16 to 18 words.
    #[inline(never)]
    fn device_info(&mut self) -> Result<(), i32> {
        const ENTRIES: usize = 32;
        let abi = self.wire_abi();
        let stride = match abi {
            GspAbiVersion::R580 => 100,
            GspAbiVersion::R620 => 108,
        };
        let len = 0xc + ENTRIES * stride;
        let mut p = crate::ga10x_mem::params(len)?;
        for base in (0..256).step_by(ENTRIES) {
            let b = p.get();
            fw::zero(b);
            fw::wr32(b, 0, base).map_err(|_| EINVAL)?;
            self.internal_control(0x2080_1112, &mut b[..len])?;
            let n = fw::rd32(b, 4).unwrap_or(0).min(ENTRIES as u32);
            for i in 0..n as usize {
                let e = 0xc + stride * i;
                let engine = fw::rd32(b, e + 8).unwrap_or(u32::MAX);
                let rl = fw::rd32(b, e + 12).unwrap_or(u32::MAX);
                let mc = fw::rd32(b, e + 32).unwrap_or(u32::MAX); // ENGINE_INFO_TYPE_MC
                // Media engine numbers differ between RM_ENGINE_TYPE and
                // the NV2080_ENGINE_TYPE supplied by a channel allocation.
                // The MC engine index identifies the physical engine in both.
                let public_engine = match mc {
                    38..=40 => 0x1b + mc - 38, // NVENC0..2
                    65..=72 => 0x13 + mc - 65, // NVDEC0..7
                    81 => 0x33, // OFA0
                    82 => 0x3e, // OFA1
                    _ => engine,
                };
                let index = public_engine as usize;
                if index < self.runlist.len() && rl < 128 {
                    self.runlist[index] = rl as u8;
                    self.runlist_valid[index] = true;
                }
                ga10x_gsp::note(self.pci, b"FIFO device (engine, MC, NV2080 engine, runlist)\0",
                                 u64::from(engine), u64::from(mc), u64::from(public_engine), u64::from(rl));
            }
            if fw::rd8(b, 8).unwrap_or(0) == 0 {
                break;
            }
        }
        ga10x_gsp::note(
            self.pci,
            b"runlists: GR0, CE2, CE3\0",
            u64::from(self.runlist[1]),
            u64::from(self.runlist[0xb]),
            u64::from(self.runlist[0xc]),
            0,
        );
        Ok(())
    }
    #[inline(never)]
    fn boot_rm(&mut self) -> Result<(), i32> {
        let info = self.static_info()?;
        let mut pci = PciInfo::default();
        if unsafe { nv_rs_ga10x_pci_info(self.pci, &mut pci) } != 0 {
            return Err(ENODEV);
        }
        self.mem.init(self.pci, info, pci.bar[1], pci.bar_len[1])?;
        ga10x_gsp::note(
            self.pci,
            b"heap split: user video memory to, kernel-side from, to\0",
            self.mem.client_last,
            self.mem.int_floor,
            self.mem.int_top,
            0,
        );
        self.mem.bar1_identity()?;
        self.sys.open(self.pci)?;
        self.gr_buffer_info()?;
        self.device_info()?;
        if self.wire_abi() == GspAbiVersion::R620 {
            let mut stubbed = [0u8; 4];
            self.internal_control(0x2080_2a06, &mut stubbed)?;
            self.stubbed_ce_mask = u32::from_le_bytes(stubbed);
            ga10x_gsp::note(self.pci, b"stubbed CEs (mask)\0", u64::from(self.stubbed_ce_mask), 0, 0, 0);
        }
        // events are an optimization (libcuda falls back to its own timeouts): a failure only turns them off
        if let Err(e) = crate::ga10x_events::setup(self) {
            ga10x_gsp::error(self.pci, b"events off (error)\0", e as u64, 0, 0, 0);
        }
        Ok(())
    }

    /// Everything goes: the kernel-side objects, the events, the memory, then GSP-RM itself.
    #[inline(never)]
    fn teardown(&mut self) {
        while self.gc6_blockers != 0 {
            self.gc6_blocker(2);
        }
        crate::ga10x_events::stop(self);
        crate::ga10x_objects::release_all(self);
        for i in [3usize, 4, 5, 6, 10, 11] {
            let (pa, sz) = (self.gr_global_pa[i], self.gr_global_size[i]);
            self.mem.free(pa, sz);
        }
        self.mem.fini();
        if !self.gsp.is_null() {
            let gsp = unsafe { &mut *self.gsp };
            gsp.fini();
            if gsp.dma_closed() {
                // GSP-RM and the falcons are stopped: the system memory of the GPU's objects can go too
                self.display.release_after_shutdown();
                self.sys.close();
                drop(unsafe { Heap::from_raw(self.gsp) });
            } else {
                ga10x_gsp::error(
                    self.pci,
                    b"GSP-RM not confirmed stopped: its system memory is kept\0",
                    0,
                    0,
                    0,
                    0,
                );
            }
            self.gsp = ptr::null_mut();
        }
        ga10x_gsp::free(self.scratch);
        self.scratch = ptr::null_mut();
    }
}

// ---- the slot table ----

/// The GA10x GPU `gpu_id`, once published.
pub(crate) fn get(gpu_id: u32) -> Option<&'static mut Ga10xGpu> {
    for s in SLOTS.iter() {
        if s.state.load(Ordering::Acquire) == ACTIVE && s.gpu_id.load(Ordering::Relaxed) == gpu_id {
            let p = s.gpu.load(Ordering::Relaxed);
            if !p.is_null() {
                return Some(unsafe { &mut *p });
            }
        }
    }
    None
}

/// `f` on every published GA10x GPU. The caller holds the RM API node's lock (a GPU is freed only under it).
pub(crate) fn each_active(mut f: impl FnMut(&mut Ga10xGpu)) {
    for s in SLOTS.iter() {
        if s.state.load(Ordering::Acquire) == ACTIVE {
            let p = s.gpu.load(Ordering::Relaxed);
            if !p.is_null() {
                f(unsafe { &mut *p });
            }
        }
    }
}

/// Module parameter `ga10x_gsp` (default on): off sends a GA10x GPU down gsp_bringup's own path.
pub(crate) fn gsp_enabled() -> bool {
    unsafe { nv_rs_ga10x_gsp_enabled() }
}

/// Whether any GA10x GPU is published.
pub(crate) fn any_active() -> bool {
    SLOTS
        .iter()
        .any(|s| s.state.load(Ordering::Acquire) == ACTIVE)
}

pub(crate) fn is_ga10x(gpu_id: u32) -> bool {
    get(gpu_id).is_some()
}
#[inline(never)]
fn boot(pci: *mut c_void, gpu_id: u32) -> Result<(), i32> {
    // reserve a slot first: a second boot cannot take it, and readers do not see it until it is complete
    let slot = SLOTS
        .iter()
        .find(|s| {
            s.state
                .compare_exchange(FREE, BOOTING, Ordering::AcqRel, Ordering::Relaxed)
                .is_ok()
        })
        .ok_or(-28)?;
    // first opens are serialized per GPU; if two ever race anyway, at least one sees the other here and backs off
    // instead of booting GSP-RM twice (SeqCst: each store is ordered before the other side's loads)
    slot.gpu_id.store(gpu_id, Ordering::SeqCst);
    let twin = SLOTS.iter().any(|o| {
        !ptr::eq(o, slot)
            && o.state.load(Ordering::SeqCst) != FREE
            && o.gpu_id.load(Ordering::SeqCst) == gpu_id
    });
    if twin {
        slot.state.store(FREE, Ordering::Release);
        return Err(EBUSY);
    }
    let r = (|| -> Result<*mut Ga10xGpu, i32> {
        // Safety: Ga10xGpu is valid all-zero (integers, bools, raw pointers, and the all-zero parts below).
        let mut h = unsafe { Heap::<Ga10xGpu>::zeroed() }.ok_or(ENOMEM)?;
        let g = h.get();
        g.gpu_id = gpu_id;
        g.pci = pci;
        g.scratch = ga10x_gsp::alloc_zeroed(SCRATCH_BYTES);
        if g.scratch.is_null() {
            return Err(ENOMEM);
        }
        g.gsp = ga10x_gsp::boot(pci)
            .inspect_err(|_| ga10x_gsp::free(g.scratch))?
            .into_raw();
        if let Err(e) = g.boot_rm() {
            ga10x_gsp::error(
                pci,
                b"kernel-side RM setup failed: GSP-RM unloaded (error)\0",
                e as u64,
                0,
                0,
                0,
            );
            g.teardown();
            return Err(e);
        }
        Ok(h.into_raw())
    })();
    match r {
        Ok(p) => {
            slot.gpu.store(p, Ordering::Relaxed);
            slot.state.store(ACTIVE, Ordering::Release);
            Ok(())
        }
        Err(e) => {
            slot.state.store(FREE, Ordering::Release);
            Err(e)
        }
    }
}

/// The facts nvdriver's RM API node needs about the GPU: the user video-memory range and the UUID.
#[inline(never)]
fn publish_facts(gpu_id: u32) {
    // the GPU is looked up and read under the lock: its removal (`end`) frees it under the same lock
    unsafe { nv_rs_rmapi_node_lock() };
    if let Some(g) = get(gpu_id) {
        let (base, last, uuid) = (g.mem.info.heap_base, g.mem.client_last, g.mem.info.uuid);
        unsafe { crate::rmapi_node::ga10x_facts(gpu_id, base, last, g.mem.info.fb_length, uuid) };
    }
    unsafe { nv_rs_rmapi_node_unlock() };
}

/// The first runtime open of a GA10x GPU (`boot_gsp_rm`): GSP-RM up (or already up), the facts published, then the
/// runtime thread parks like nvdriver's GV100 one; GSP-RM stays up until the GPU is removed.
#[inline(never)]
pub(crate) fn open(pci: *mut c_void, level: u32) -> Result<(), i32> {
    let gpu_id = unsafe { nv_rs_pci_gpu_id(pci) };
    if get(gpu_id).is_none() {
        boot(pci, gpu_id)?;
    }
    publish_facts(gpu_id);
    if level >= 9 {
        unsafe {
            nv_rs_rm_api_lock();
            nv_rs_runtime_park(pci);
            nv_rs_rm_api_unlock();
        }
    }
    Ok(())
}

/// The GPU goes away (`nv_rs_rmapi_gpu_remove`, under the RM API node's lock): GSP-RM unloads, all state goes.
#[inline(never)]
pub(crate) fn end(gpu_id: u32) {
    for s in SLOTS.iter() {
        if s.gpu_id.load(Ordering::Relaxed) != gpu_id
            || s.state
                .compare_exchange(ACTIVE, ENDING, Ordering::AcqRel, Ordering::Relaxed)
                .is_err()
        {
            continue;
        }
        let p = s.gpu.swap(ptr::null_mut(), Ordering::AcqRel);
        if let Some(mut h) = unsafe { Heap::from_raw(p) } {
            h.get().teardown();
            drop(h);
        }
        s.state.store(FREE, Ordering::Release);
    }
}

/// Every GA10x GPU ends (module unload).
pub(crate) fn end_all() {
    for s in SLOTS.iter() {
        if s.state.load(Ordering::Acquire) == ACTIVE {
            end(s.gpu_id.load(Ordering::Relaxed));
        }
    }
}

pub(crate) fn status_to_errno(st: u32) -> i32 {
    if st == 0 {
        0
    } else {
        EREMOTEIO
    }
}
