//! GA10x (GA102) GSP-RM 580.178.04 on real hardware: the boot and the RPC transport.
//!
//! Boot order (nouveau `ga102_gsp` / `r535_gsp_oneinit`, checked call by call against NVIDIA's open 580.178.04 kernel
//! modules on an RTX 3090): the VBIOS is read through the PROM window and FWSEC located in it; the bootloader, the
//! GSP-RM image (`.fwimage` of `gsp_ga10x.bin` in 2 MiB runs under a radix3 table), the LibOS arguments and the two
//! message queues go to system memory; `GSP_SET_SYSTEM_INFO` and `SET_REGISTRY` are queued; FWSEC-FRTS runs on the
//! GSP falcon and carves WPR2; the GSP core is reset into RISC-V and Booter Load runs on SEC2 with the WPR metadata;
//! GSP-RM then runs the CPU sequencer through us and sends `GSP_INIT_DONE`. Unload: `UNLOADING_GUEST_DRIVER`,
//! FWSEC-SB, Booter Unload, then both falcons are reset before any system memory GSP-RM or the falcons used is freed.
//!
//! The parsing and layouts are in `nv_rs_core::gpu::ga10x_gsp`; this file holds the register sequences and the
//! memory. Every caller after boot holds the RM API node's lock (rmapi_node.c), which serializes the RPCs.
use core::ffi::c_void;
use core::ptr::{self, NonNull};

use crate::dma::LinuxDma;
use nv_rs_core::dma::{Backend, Backing, DeviceMapping};
use nv_rs_core::gpu::ga10x_gsp::{self as fw, function, GSP_PAGE};
use nv_rs_core::gpu::gmcapi;
use nv_rs_core::gpu::gsp_image::GspFirmware;
use nv_rs_core::gpu::gsp_image::{self, GspFwRelease};
use nv_rs_core::gpu::gsp_rpc::GspAbiVersion;
use nv_rs_core::gpu::gsp_sequencer::Command;

unsafe extern "C" {
    fn nv_rs_pci_read32_irq(pci: *mut c_void, offset: u64, value: *mut u32) -> i32;
    fn nv_rs_pci_write32_irq(pci: *mut c_void, offset: u64, value: u32) -> i32;
    fn nv_rs_pci_bus_master(pci: *mut c_void, enable: bool) -> i32;
    fn nv_rs_pci_widen_dma(pci: *mut c_void, bits: u32) -> i32;
    fn nv_rs_os_busy_us(microseconds: u32);
    fn nv_rs_os_sleep_us(microseconds: u32);
    fn nv_rs_clock_monotonic_ns() -> u64;
    fn nv_rs_clock_store_alloc(bytes: usize) -> *mut c_void;
    fn nv_rs_clock_store_free(pointer: *mut c_void) -> i32;
    fn nv_rs_firmware_request(
        pci: *mut c_void,
        name: *const u8,
        data: *mut *const u8,
        size: *mut usize,
        handle: *mut *mut c_void,
    ) -> i32;
    fn nv_rs_firmware_release(handle: *mut c_void);
    fn nv_rs_ga10x_note(pci: *mut c_void, what: *const u8, a: u64, b: u64, c: u64, d: u64);
    fn nv_rs_ga10x_error(pci: *mut c_void, what: *const u8, a: u64, b: u64, c: u64, d: u64);
    fn nv_rs_ga10x_text(
        pci: *mut c_void,
        what: *const u8,
        a: u32,
        b: u32,
        c: u32,
        text: *const u8,
        len: u32,
    );
    fn nv_rs_ga10x_cfg_read32(pci: *mut c_void, offset: u32, value: *mut u32) -> i32;
    fn nv_rs_ga10x_cfg_write32(pci: *mut c_void, offset: u32, value: u32) -> i32;
    fn nv_rs_ga10x_pci_info(pci: *mut c_void, info: *mut PciInfo) -> i32;
    fn nv_rs_ga10x_fill_acpi_sysinfo(pci: *mut c_void, sysinfo: *mut u8, len: u32);
    fn nv_rs_unlock_ada_tensor() -> bool;
    fn nv_rs_force_pcie_gen() -> u32;
    fn nv_rs_vram_limit_mb() -> u32;
}

/// Thin `RegisterIo` adapter over the PCI IRQ-safe MMIO helpers for core `gsp_boot` routines.
struct PciRegIo(*mut c_void);

impl nv_rs_core::gpu::registers::RegisterIo for PciRegIo {
    fn read32(&mut self, offset: u32) -> Result<u32, nv_rs_abi::NvStatus> {
        let mut v = 0u32;
        if unsafe { nv_rs_pci_read32_irq(self.0, u64::from(offset), &mut v) } != 0 {
            return Err(nv_rs_abi::NvStatus(0x40));
        }
        Ok(v)
    }
    fn write32(&mut self, offset: u32, value: u32) -> Result<(), nv_rs_abi::NvStatus> {
        if unsafe { nv_rs_pci_write32_irq(self.0, u64::from(offset), value) } != 0 {
            return Err(nv_rs_abi::NvStatus(0x40));
        }
        Ok(())
    }
}

pub(crate) const EIO: i32 = -5;
pub(crate) const E2BIG: i32 = -7;
pub(crate) const ENOMEM: i32 = -12;
pub(crate) const EBUSY: i32 = -16;
pub(crate) const ENODEV: i32 = -19;
pub(crate) const EINVAL: i32 = -22;
pub(crate) const ENOSPC: i32 = -28;
pub(crate) const EOPNOTSUPP: i32 = -95;
pub(crate) const ETIMEDOUT: i32 = -110;
pub(crate) const EREMOTEIO: i32 = -121;

const GSP: u32 = 0x11_0000;
const SEC2: u32 = 0x84_0000;
/// falcon2 / RISC-V registers: falcon base + 0x1000.
const RV: u32 = 0x1000;
const QUEUE_BYTES: u64 = 0x4_0000;
const STATUS_QUEUE_BYTES_620: u64 = 0x8_0000;
const RPC_CMD_HEAD: u32 = GSP + 0xc00;
const RPC_CMD_TAIL: u32 = GSP + 0xc04;
const RPC_MSG_HEAD: u32 = GSP + 0xc80;
const RPC_MSG_TAIL: u32 = GSP + 0xc84;
const IMAGE_RUN: u64 = 0x20_0000;
const MAX_IMAGE_RUNS: usize = 48;
const VBIOS_BYTES: usize = 0x10_0000;
const RPC_TIMEOUT_MS: u64 = 10_000;
const INIT_DONE_TIMEOUT_MS: u64 = 15_000;

fn fw_errno(e: fw::Error) -> i32 {
    match e {
        fw::Error::Unsupported => EOPNOTSUPP,
        fw::Error::NotFound => -2,
        _ => EINVAL,
    }
}

/// The facts `GSP_SET_SYSTEM_INFO` and the kernel side need from Linux's PCI device.
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub(crate) struct PciInfo {
    pub bar: [u64; 6],
    pub bar_len: [u64; 6],
    pub io_bars: u32,
    pub vendor: u16,
    pub device: u16,
    pub subsystem_vendor: u16,
    pub subsystem_device: u16,
    pub revision: u8,
    pub flr_supported: u8,
    pub bar0_64b: u8,
    pub behind_bridge: u8,
    pub dev_id: u32,
    pub max_user_va: u64,
    pub page_size: u64,
    pub domain: u32,
    pub link_cap: u32,
    pub is_passthru: u8,
    pub pad2: [u8; 3],
    pub chipset_l1ss: u32,
}

impl PciInfo {
    fn nvidia_domain_bus_device(self) -> u64 {
        (u64::from(self.domain) << 32)
            | u64::from(self.dev_id & 0xff00)
            | u64::from((self.dev_id >> 3) & 0x1f)
    }
}

// ---- logging: a static message and up to four values ----

pub(crate) fn note(pci: *mut c_void, what: &'static [u8], a: u64, b: u64, c: u64, d: u64) {
    unsafe { nv_rs_ga10x_note(pci, what.as_ptr(), a, b, c, d) };
}

pub(crate) fn error(pci: *mut c_void, what: &'static [u8], a: u64, b: u64, c: u64, d: u64) {
    unsafe { nv_rs_ga10x_error(pci, what.as_ptr(), a, b, c, d) };
}

pub(crate) fn now_ns() -> u64 {
    unsafe { nv_rs_clock_monotonic_ns() }
}

pub(crate) fn sleep_us(us: u32) {
    unsafe { nv_rs_os_sleep_us(us) };
}

pub(crate) fn busy_us(us: u32) {
    unsafe { nv_rs_os_busy_us(us) };
}

/// Busy-polls `cond` for up to `us` microseconds (short waits).
pub(crate) fn poll_busy(us: u64, mut cond: impl FnMut() -> bool) -> bool {
    let end = now_ns() + us * 1000;
    loop {
        if cond() {
            return true;
        }
        if now_ns() > end {
            return cond();
        }
        busy_us(1);
    }
}

/// Sleeping poll for up to `us` microseconds (process context).
pub(crate) fn poll_sleep(us: u64, mut cond: impl FnMut() -> bool) -> bool {
    let end = now_ns() + us * 1000;
    loop {
        if cond() {
            return true;
        }
        if now_ns() > end {
            return cond();
        }
        sleep_us(20);
    }
}

// ---- BAR0 ----

/// BAR0 of a GA10x GPU. The lock-free accessors: every user is serialized by the boot (before the GPU is published)
/// or by the RM API node's lock; the interrupt handler touches only its own interrupt registers.
#[derive(Clone, Copy)]
pub(crate) struct Regs(pub *mut c_void);

impl Regs {
    pub fn rd(&self, a: u32) -> u32 {
        let mut v = u32::MAX;
        unsafe { nv_rs_pci_read32_irq(self.0, u64::from(a), &mut v) };
        v
    }

    pub fn wr(&self, a: u32, v: u32) {
        unsafe { nv_rs_pci_write32_irq(self.0, u64::from(a), v) };
    }

    pub fn mask(&self, a: u32, m: u32, v: u32) -> u32 {
        let o = self.rd(a);
        self.wr(a, (o & !m) | v);
        o
    }
}

// ---- heap ----

/// `bytes` of zeroed kernel memory (kvzalloc), or null.
pub(crate) fn alloc_zeroed(bytes: usize) -> *mut u8 {
    unsafe { nv_rs_clock_store_alloc(bytes) }.cast()
}

pub(crate) fn free(p: *mut u8) {
    if !p.is_null() {
        let _ = unsafe { nv_rs_clock_store_free(p.cast()) };
    }
}

/// Zeroed heap memory for `T` (kvzalloc): kept off the 1 KiB kernel stack frames. `T` must be valid all-zero.
pub(crate) struct Heap<T>(NonNull<T>);

impl<T> Heap<T> {
    /// # Safety
    /// The all-zero bit pattern must be a valid `T`.
    pub unsafe fn zeroed() -> Option<Self> {
        unsafe {
            NonNull::new(nv_rs_clock_store_alloc(core::mem::size_of::<T>()).cast::<T>()).map(Self)
        }
    }

    pub fn get(&mut self) -> &mut T {
        unsafe { self.0.as_mut() }
    }

    pub fn into_raw(self) -> *mut T {
        let p = self.0.as_ptr();
        core::mem::forget(self);
        p
    }

    /// # Safety
    /// `p` came from [`Heap::into_raw`] and is not used again.
    pub unsafe fn from_raw(p: *mut T) -> Option<Self> {
        NonNull::new(p).map(Self)
    }
}

impl<T> Drop for Heap<T> {
    fn drop(&mut self) {
        unsafe {
            ptr::drop_in_place(self.0.as_ptr());
            let _ = nv_rs_clock_store_free(self.0.as_ptr().cast());
        }
    }
}

/// A heap byte buffer.
pub(crate) struct Bytes {
    p: NonNull<u8>,
    len: usize,
}

impl Bytes {
    pub fn zeroed(len: usize) -> Result<Self, i32> {
        let p = unsafe { nv_rs_clock_store_alloc(len) }.cast::<u8>();
        Ok(Self {
            p: NonNull::new(p).ok_or(ENOMEM)?,
            len,
        })
    }

    pub fn get(&mut self) -> &mut [u8] {
        unsafe { core::slice::from_raw_parts_mut(self.p.as_ptr(), self.len) }
    }
}

impl Drop for Bytes {
    fn drop(&mut self) {
        let _ = unsafe { nv_rs_clock_store_free(self.p.as_ptr().cast()) };
    }
}

// ---- DMA buffers ----

/// One coherent system-memory buffer of a [`LinuxDma`] context; `live` false = none (valid all-zero).
#[derive(Clone, Copy)]
pub(crate) struct DmaBuf {
    pub backing: Backing,
    pub mapping: DeviceMapping,
    pub live: bool,
}

impl DmaBuf {
    /// Allocates into `self` (no move of the descriptor: large moves lower to `memcpy`).
    #[inline(never)]
    pub fn alloc_into(&mut self, dma: &mut LinuxDma, bytes: u64) -> Result<(), i32> {
        let backing = dma
            .allocate(fw::align_up(bytes, GSP_PAGE), GSP_PAGE)
            .map_err(|e| e.0)?;
        match dma.map(&backing) {
            Ok(mapping) => {
                self.backing = backing;
                self.mapping = mapping;
                self.live = true;
                Ok(())
            }
            Err(e) => {
                let _ = dma.release(&backing);
                Err(e.0)
            }
        }
    }

    pub fn addr(&self) -> u64 {
        self.mapping.address
    }

    pub fn free(&mut self, dma: &mut LinuxDma) {
        if self.live {
            let _ = dma.unmap(&self.backing, &self.mapping);
            let _ = dma.release(&self.backing);
            self.live = false;
        }
    }

    pub fn write(&self, dma: &mut LinuxDma, off: u64, src: &[u8]) -> Result<(), i32> {
        unsafe { dma.write_backing(&self.backing, off, src) }.map_err(|e| e.0)
    }

    pub fn read(&self, dma: &mut LinuxDma, off: u64, dst: &mut [u8]) -> Result<(), i32> {
        unsafe { dma.read_backing(&self.backing, off, dst) }.map_err(|e| e.0)
    }

    pub fn rd32(&self, dma: &LinuxDma, off: u64) -> u32 {
        unsafe { dma.read_shared_word(&self.backing, &self.mapping, off) }.unwrap_or(0)
    }

    pub fn wr32(&self, dma: &LinuxDma, off: u64, v: u32) -> Result<(), i32> {
        unsafe { dma.write_shared_word(&self.backing, &self.mapping, off, v) }.map_err(|e| e.0)
    }
}

/// A heavy-secure ucode ready to run: its image in system memory and where its signatures are.
#[derive(Clone, Copy)]
struct Hs {
    buf: DmaBuf,
    ucode: fw::HsUcode,
    /// Where the signatures are: 1 = the VBIOS copy, 2 = Booter Load, 3 = Booter Unload; 0 = none.
    sig_src: u8,
    sigs_off: u32,
    patched: bool,
}

use nv_rs_core::gpu::gsp_ucode::{
    BOOTER_LOAD_GA102 as BOOTER_LOAD, BOOTER_UNLOAD_GA102 as BOOTER_UNLOAD,
};

const HS_NAMES: [&[u8]; 4] = [
    b"booter-load (halted, mbox0, mbox1, falcon)\0",
    b"booter-unload (halted, mbox0, mbox1, falcon)\0",
    b"fwsec-sb (halted, mbox0, mbox1, falcon)\0",
    b"fwsec-frts (halted, mbox0, mbox1, falcon)\0",
];

/// The VBIOS copy as a slice (not tied to a borrow of the state, so DMA writes can follow while it is in use).
fn rom_slice(p: *mut u8) -> &'static [u8] {
    if p.is_null() {
        return &[];
    }
    unsafe { core::slice::from_raw_parts(p, VBIOS_BYTES) }
}

enum QueueMessage {
    Rpc(fw::RpcReply),
    Gmcapi(usize),
}

/// One GA10x GPU's GSP-RM: boot state, system memory, queues.
pub(crate) struct Ga10xGsp {
    pub pci: *mut c_void,
    pub regs: Regs,
    dma: LinuxDma,
    dma_open: bool,
    bus_master: bool,
    pub layout: fw::FbLayout,
    wpr: nv_rs_core::gpu::gsp_boot::GspFwWprMeta,
    queues: fw::Queues,
    vb: fw::VbiosFwsec,
    fwsec: fw::Fwsec,
    vbios: *mut u8,
    booter_load: Hs,
    booter_unload: Hs,
    fwsec_sb: Hs,
    frts: Hs,
    boot: DmaBuf,
    boot_code: u32,
    boot_data: u32,
    boot_manifest: u32,
    sig: DmaBuf,
    sig_len: u64,
    radix3: DmaBuf,
    image: [DmaBuf; MAX_IMAGE_RUNS],
    image_len: u64,
    ucodes_radix3: DmaBuf,
    ucodes: [DmaBuf; MAX_IMAGE_RUNS],
    ucodes_len: u64,
    wpr_meta: DmaBuf,
    libos: DmaBuf,
    logs: [DmaBuf; 8],
    oom_report: DmaBuf,
    rm_state_monitor: DmaBuf,
    rmargs: DmaBuf,
    shm: DmaBuf,
    /// Persistent 4 KiB coherent DMA page programmed into `NV_PFB_NISO_FLUSH_SYSMEM_ADDR(_HI)`
    /// (`0x100c10`/`0x100c40`) before GSP launch to prevent strict-IOMMU `IO_PAGE_FAULT`.
    sysmem_flush: DmaBuf,
    /// One element's worth of scratch, for building and for receiving.
    elem: *mut u8,
    cmdq_seq: u32,
    rpc_seq: u32,
    cmdq_head: u32,
    msgq_tail: u32,
    seq_save: [u32; 8],
    /// (function, sequence) of requests whose replies were not waited for or timed out: dropped when they come.
    stale: [(u32, u32); 8],
    stale_next: usize,
    pub running: bool,
    pub in_lockdown: bool,
    pub last_os_error: u32,
    seq_mismatch: u32,
    pub boot_id: nv_rs_core::gpu::chip_arch::BootId,
    pub fw_family: nv_rs_core::gpu::gsp_boot::GspFirmwareChipFamily,
    abi: GspAbiVersion,
    firmware_620_73: bool,
    started_r620: bool,
    r620_static_info: core::mem::MaybeUninit<gmcapi::GspStaticInfo>,
    has_r620_static_info: bool,
}

impl Ga10xGsp {
    fn new_into(g: &mut Self, pci: *mut c_void) {
        g.pci = pci;
        g.regs = Regs(pci);
    }

    pub fn r620_static_info(&self) -> Option<gmcapi::GspStaticInfo> {
        if self.has_r620_static_info {
            // The flag is set only after storing the validated GSP_INIT reply.
            Some(*unsafe { self.r620_static_info.assume_init_ref() })
        } else {
            None
        }
    }

    pub fn wire_abi(&self) -> GspAbiVersion {
        self.abi
    }

    pub fn firmware_manages_contexts(&self) -> bool {
        use nv_rs_core::gpu::chip_arch::ArchFamily;
        unsafe extern "C" { fn nv_rs_ga10x_firmware_contexts_enabled() -> bool; }
        self.abi == GspAbiVersion::R620
            && self.boot_id.arch_family() == Some(ArchFamily::Ampere)
            && self.boot_id.implementation == 2
            && unsafe { nv_rs_ga10x_firmware_contexts_enabled() }
    }

    fn note(&self, what: &'static [u8], a: u64, b: u64, c: u64, d: u64) {
        note(self.pci, what, a, b, c, d);
    }

    fn error(&self, what: &'static [u8], a: u64, b: u64, c: u64, d: u64) {
        error(self.pci, what, a, b, c, d);
    }

    fn rd(&self, a: u32) -> u32 {
        self.regs.rd(a)
    }

    fn wr(&self, a: u32, v: u32) {
        self.regs.wr(a, v)
    }

    fn fwr(&self, b: u32, o: u32, v: u32) {
        self.regs.wr(b + o, v)
    }

    fn frd(&self, b: u32, o: u32) -> u32 {
        self.regs.rd(b + o)
    }

    fn fmask(&self, b: u32, o: u32, m: u32, v: u32) {
        self.regs.mask(b + o, m, v);
    }

    // ---- falcon (nouveau nvkm/falcon/{ga102,gm200}.c) ----

    fn flcn_select(&self, b: u32) -> Result<(), i32> {
        if self.frd(b, RV + 0x668) & 0x10 != 0 {
            self.fwr(b, RV + 0x668, 0);
            if !poll_busy(10_000, || self.frd(b, RV + 0x668) & 1 != 0) {
                return Err(ETIMEDOUT);
            }
        }
        Ok(())
    }

    fn flcn_wait_scrub(&self, b: u32) -> Result<(), i32> {
        let _ = self.frd(b, 0x040);
        if !poll_busy(20_000, || self.frd(b, 0x0f4) & 0x1000 == 0) {
            return Err(ETIMEDOUT);
        }
        Ok(())
    }

    fn flcn_reset_eng(&self, b: u32) -> Result<(), i32> {
        let _ = self.frd(b, 0x0f4);
        let _ = poll_busy(150, || self.frd(b, 0x0f4) & 0x8000_0000 != 0);
        self.fmask(b, 0x3c0, 1, 1);
        busy_us(10);
        self.fmask(b, 0x3c0, 1, 0);
        self.flcn_wait_scrub(b)
    }
    #[inline(never)]
    fn flcn_reset(&self, b: u32) -> Result<(), i32> {
        self.flcn_select(b)?;
        self.fmask(b, 0x048, 3, 0);
        self.fwr(b, 0x014, 0xffff_ffff);
        self.flcn_reset_eng(b)?;
        self.flcn_reset_eng(b)?;
        self.flcn_select(b)?;
        self.flcn_wait_scrub(b)?;
        self.fwr(b, 0x084, self.rd(0));
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    #[inline(never)]
    fn flcn_dma_wr(
        &self,
        b: u32,
        dma_addr: u64,
        dma_base: u32,
        imem: bool,
        mem_base: u32,
        len: u32,
        sec: bool,
    ) -> Result<(), i32> {
        if len == 0 || len & 255 != 0 {
            return Err(EINVAL);
        }
        let mut cmd = (8u32 - 2) << 8; // 256-byte blocks
        let (mut dst, mut src) = (mem_base, dma_base);
        let mut addr = dma_addr;
        let mut start = 0u32;
        if !imem {
            start = dma_base;
            addr += u64::from(dma_base);
        }
        if imem {
            cmd |= 0x10;
        }
        if sec {
            cmd |= 0x04;
        }
        self.fwr(b, 0x110, (addr >> 8) as u32);
        self.fwr(b, 0x128, ((addr >> 40) as u32) & 0x1ff);
        let mut left = len;
        while left >= 256 {
            self.fwr(b, 0x114, dst);
            self.fwr(b, 0x11c, src - start);
            self.fwr(b, 0x118, cmd);
            if !poll_busy(10_000, || self.frd(b, 0x118) & 2 != 0) {
                return Err(ETIMEDOUT);
            }
            src += 256;
            dst += 256;
            left -= 256;
        }
        Ok(())
    }

    /// Picks the signature for this card's fuses and writes it into the image (once).
    #[inline(never)]
    fn hs_patch(&mut self, which: u8) -> Result<(), i32> {
        let (patched, sig_src, sigs_off) = {
            let h = self.hs(which);
            (h.patched, h.sig_src, h.sigs_off)
        };
        if patched {
            return Ok(());
        }
        let u = self.hs(which).ucode;
        let reg = u.fuse_register().map_err(fw_errno)?;
        let fuse = self.rd(reg);
        let idx = u.signature_index(fuse).map_err(|e| {
            self.error(
                b"ucode signature: no match for the fuses (fuse register, value, versions)\0",
                u64::from(reg),
                u64::from(fuse),
                u64::from(u.fuse_ver),
                0,
            );
            fw_errno(e)
        })?;
        let size = u.sig_size as usize;
        let at = sigs_off as usize + idx as usize * size;
        let src: &[u8] = match sig_src {
            1 => rom_slice(self.vbios),
            2 => BOOTER_LOAD,
            3 => BOOTER_UNLOAD,
            _ => return Err(EINVAL),
        };
        let sig = fw::span(src, at, size).map_err(fw_errno)?;
        let (backing, mapping) = {
            let h = self.hs(which);
            (h.buf.backing, h.buf.mapping)
        };
        let buf = DmaBuf {
            backing,
            mapping,
            live: true,
        };
        buf.write(&mut self.dma, u64::from(u.sig_base_img), sig)?;
        self.note(
            b"ucode signature patched (engine, ucode, index of count)\0",
            u64::from(u.engine_id),
            u64::from(u.ucode_id),
            u64::from(idx),
            u64::from(u.sig_count),
        );
        self.hs(which).patched = true;
        Ok(())
    }

    fn hs(&mut self, which: u8) -> &mut Hs {
        match which {
            0 => &mut self.booter_load,
            1 => &mut self.booter_unload,
            2 => &mut self.fwsec_sb,
            _ => &mut self.frts,
        }
    }

    /// Loads and runs a heavy-secure ucode on falcon `b` (nouveau `nvkm_falcon_fw_boot`, `ga102_flcn_fw_{load,boot}`).
    /// Returns the mailboxes after it halted.
    #[inline(never)]
    fn hs_run(
        &mut self,
        b: u32,
        which: u8,
        mbox0: u32,
        mbox1: Option<u32>,
    ) -> Result<(u32, u32), i32> {
        let u = self.hs(which).ucode;
        let addr = self.hs(which).buf.addr();
        let name = usize::from(which.min(3));
        self.flcn_reset(b)?;
        self.fmask(b, 0x624, 0x80, 0x80);
        self.fwr(b, 0x10c, 0);
        self.fmask(b, 0x600, 0x10007, (1 << 2) | 1);
        self.flcn_dma_wr(
            b,
            addr,
            u.imem_base_img,
            true,
            u.imem_base,
            u.imem_size,
            true,
        )?;
        self.flcn_dma_wr(
            b,
            addr,
            u.dmem_base_img,
            false,
            u.dmem_base,
            u.dmem_size,
            false,
        )?;
        self.fwr(b, RV + 0x210, u.dmem_sign);
        self.fwr(b, RV + 0x19c, u.engine_id);
        self.fwr(b, RV + 0x198, u.ucode_id);
        self.fwr(b, RV + 0x180, 1);
        self.fwr(b, 0x040, mbox0);
        if let Some(m1) = mbox1 {
            self.fwr(b, 0x044, m1);
        }
        self.fwr(b, 0x104, u.boot_addr);
        self.fwr(b, 0x100, 2);
        let halted = poll_sleep(2_000_000, || self.frd(b, 0x100) & 0x10 != 0);
        let (m0, m1) = (self.frd(b, 0x040), self.frd(b, 0x044));
        self.note(
            HS_NAMES[name],
            u64::from(halted),
            u64::from(m0),
            u64::from(m1),
            u64::from(b),
        );
        if !halted {
            return Err(ETIMEDOUT);
        }
        Ok((m0, m1))
    }
    #[inline(never)]
    fn run(
        &mut self,
        which: u8,
        b: u32,
        mbox0: u32,
        mbox1: Option<u32>,
    ) -> Result<(u32, u32), i32> {
        self.hs_patch(which)?;
        self.hs_run(b, which, mbox0, mbox1)
    }

    // ---- VBIOS and FWSEC ----
    #[inline(never)]
    fn vbios_load(&mut self) -> Result<(), i32> {
        let p = unsafe { nv_rs_clock_store_alloc(VBIOS_BYTES) }.cast::<u8>();
        if p.is_null() {
            return Err(ENOMEM);
        }
        self.vbios = p;
        let mut c50 = 0u32;
        unsafe { nv_rs_ga10x_cfg_read32(self.pci, 0x50, &mut c50) };
        if c50 & 1 != 0 {
            unsafe { nv_rs_ga10x_cfg_write32(self.pci, 0x50, c50 & !1) }; // PROM readable (ROM shadow off)
        }
        let rom = unsafe { core::slice::from_raw_parts_mut(p, VBIOS_BYTES) };
        let mut i = 0usize;
        while i < VBIOS_BYTES {
            let v = self.rd(0x30_0000 + i as u32).to_le_bytes();
            rom[i] = v[0];
            rom[i + 1] = v[1];
            rom[i + 2] = v[2];
            rom[i + 3] = v[3];
            i += 4;
        }
        if c50 & 1 != 0 {
            unsafe { nv_rs_ga10x_cfg_write32(self.pci, 0x50, c50) };
        }
        let rom: &[u8] = rom;
        self.vb = fw::find_fwsec(rom).map_err(|e| {
            self.error(
                b"VBIOS: no FWSEC (error)\0",
                e as u64,
                u64::from(fw::rd16(rom, 0).unwrap_or(0)),
                0,
                0,
            );
            fw_errno(e)
        })?;
        self.fwsec = fw::parse_fwsec(rom, &self.vb).map_err(|e| {
            self.error(
                b"VBIOS: FWSEC descriptor refused (error, desc)\0",
                e as u64,
                u64::from(self.vb.desc),
                0,
                0,
            );
            fw_errno(e)
        })?;
        self.note(
            b"VBIOS: image0, image 0xe0 at, FWSEC desc, ucode id\0",
            u64::from(self.vb.image0_size),
            u64::from(self.vb.imaged_addr),
            u64::from(self.vb.desc),
            u64::from(self.fwsec.ucode.ucode_id),
        );
        Ok(())
    }

    /// FWSEC from the VBIOS with its DMEM patched for `cmd`, in a new system-memory image, into slot `which`
    /// (2 = FWSEC-SB, 3 = FWSEC-FRTS).
    #[inline(never)]
    fn fwsec_build(&mut self, cmd: u32, which: u8) -> Result<(), i32> {
        let (rom_image, rom_image_len, interface, rom_sigs) = (
            self.fwsec.rom_image,
            self.fwsec.rom_image_len,
            self.fwsec.interface,
            self.fwsec.rom_sigs,
        );
        let u = self.fwsec.ucode;
        {
            let (h, dma) = self.hs_and_dma(which);
            h.patched = false;
            h.sig_src = 1;
            h.sigs_off = rom_sigs;
            h.ucode = u;
            h.buf.alloc_into(dma, u64::from(u.image_len))?;
        }
        let r = (|| -> Result<(), i32> {
            let rom = rom_slice(self.vbios);
            let image =
                fw::span(rom, rom_image as usize, rom_image_len as usize).map_err(fw_errno)?;
            let dmem_len = (rom_image_len - u.imem_size) as usize;
            if dmem_len > fw::MAX_ELEMENT_BYTES {
                return Err(E2BIG);
            }
            let elem = unsafe { core::slice::from_raw_parts_mut(self.elem, fw::MAX_ELEMENT_BYTES) };
            let dmem = &mut elem[..dmem_len];
            fw::copy(dmem, &image[u.imem_size as usize..]);
            let cmd_off = fw::patch_fwsec_dmem(dmem, interface, cmd, self.layout.frts_addr)
                .map_err(|e| {
                    self.error(
                        b"FWSEC: DMEM mapper refused (error, command)\0",
                        e as u64,
                        u64::from(cmd),
                        0,
                        0,
                    );
                    fw_errno(e)
                })?;
            let (h, dma) = self.hs_and_dma(which);
            h.buf.write(dma, 0, &image[..u.imem_size as usize])?;
            h.buf.write(dma, u64::from(u.dmem_base_img), dmem)?;
            self.note(
                b"FWSEC built (command, cmd buffer at DMEM, IMEM, DMEM)\0",
                u64::from(cmd),
                u64::from(cmd_off),
                u64::from(u.imem_size),
                dmem_len as u64,
            );
            Ok(())
        })();
        if r.is_err() {
            let (h, dma) = self.hs_and_dma(which);
            h.buf.free(dma);
        }
        r
    }

    /// Booter Load (slot 0) or Unload (slot 1) in a new system-memory image.
    /// Uses bundled GA102 images for `Ga10x`, and loads per-family firmware via
    /// `request_firmware` (patching its fuse signature immediately) for Turing, GA100, and Ada.
    #[inline(never)]
    fn booter_build(&mut self, which: u8) -> Result<(), i32> {
        use nv_rs_core::gpu::gsp_boot::GspFirmwareChipFamily;
        if self.fw_family == GspFirmwareChipFamily::Ga10x && self.abi == GspAbiVersion::R580 {
            let blob = if which == 1 {
                BOOTER_UNLOAD
            } else {
                BOOTER_LOAD
            };
            return self.booter_build_from_blob(which, blob, false);
        }
        let (load_name, unload_name) = if self.abi == GspAbiVersion::R620 {
            if self.firmware_620_73 {
                (
                    "nvidia/620.73.04/ga102-booter-load.bin",
                    "nvidia/620.73.04/ga102-booter-unload.bin",
                )
            } else {
                (
                    "nvidia/620.70.06/ga102-booter-load.bin",
                    "nvidia/620.70.06/ga102-booter-unload.bin",
                )
            }
        } else {
            nv_rs_core::gpu::gsp_ucode::booter_firmware_names(self.fw_family).ok_or(EOPNOTSUPP)?
        };
        let path = if which == 1 { unload_name } else { load_name };
        let (data, size, handle) = self.request_fw_path(path)?;
        let blob = unsafe { core::slice::from_raw_parts(data, size) };
        let res = self.booter_build_from_blob(which, blob, true);
        unsafe { nv_rs_firmware_release(handle) };
        res
    }

    #[inline(never)]
    fn request_fw_path(&mut self, path: &str) -> Result<(*const u8, usize, *mut c_void), i32> {
        let raw = path.as_bytes();
        if raw.is_empty() || raw.len() >= 96 {
            return Err(EINVAL);
        }
        let mut buf = core::mem::MaybeUninit::<[u8; 96]>::uninit();
        let dst = buf.as_mut_ptr().cast::<u8>();
        for (i, &b) in raw.iter().enumerate() {
            unsafe { ptr::write_volatile(dst.add(i), b) };
        }
        unsafe { ptr::write_volatile(dst.add(raw.len()), 0) };
        let (mut data, mut size, mut handle) = (ptr::null(), 0usize, ptr::null_mut());
        let rc = unsafe {
            nv_rs_firmware_request(
                self.pci,
                dst.cast_const(),
                &mut data,
                &mut size,
                &mut handle,
            )
        };
        if rc != 0 || data.is_null() {
            if !handle.is_null() {
                unsafe { nv_rs_firmware_release(handle) };
            }
            return Err(if rc != 0 { rc } else { EIO });
        }
        Ok((data, size, handle))
    }

    #[inline(never)]
    fn booter_build_from_blob(
        &mut self,
        which: u8,
        blob: &[u8],
        patch_now: bool,
    ) -> Result<(), i32> {
        let b = fw::parse_booter(blob).map_err(fw_errno)?;
        let data =
            fw::span(blob, b.data_off as usize, b.ucode.image_len as usize).map_err(fw_errno)?;
        let (h, dma) = self.hs_and_dma(which);
        h.patched = false;
        h.sig_src = if which == 1 { 3 } else { 2 };
        h.sigs_off = b.sigs_off;
        h.ucode = b.ucode;
        h.buf.alloc_into(dma, u64::from(b.ucode.image_len))?;
        if let Err(e) = h.buf.write(dma, 0, data) {
            h.buf.free(dma);
            return Err(e);
        }
        if patch_now {
            let u = b.ucode;
            let reg = u.fuse_register().map_err(fw_errno)?;
            let fuse = self.rd(reg);
            let idx = u.signature_index(fuse).map_err(fw_errno)?;
            let size = u.sig_size as usize;
            let at = b.sigs_off as usize + idx as usize * size;
            let sig = fw::span(blob, at, size).map_err(fw_errno)?;
            let (h, dma) = self.hs_and_dma(which);
            h.buf.write(dma, u64::from(u.sig_base_img), sig)?;
            h.patched = true;
        }
        Ok(())
    }

    /// A ucode slot and the DMA context, borrowed together.
    fn hs_and_dma(&mut self, which: u8) -> (&mut Hs, &mut LinuxDma) {
        let h = match which {
            0 => &mut self.booter_load,
            1 => &mut self.booter_unload,
            2 => &mut self.fwsec_sb,
            _ => &mut self.frts,
        };
        (h, &mut self.dma)
    }

    // ---- GSP-RM image, bootloader, LibOS, queues ----
    #[inline(never)]
    fn bootloader_load(&mut self) -> Result<(), i32> {
        if let Some(u) = nv_rs_core::gpu::gsp_ucode::bootloader_for(self.fw_family) {
            self.boot.alloc_into(&mut self.dma, u.image.len() as u64)?;
            self.boot.write(&mut self.dma, 0, u.image)?;
            self.boot_code = u.code_offset;
            self.boot_data = u.data_offset;
            self.boot_manifest = u.manifest_offset;
            return Ok(());
        }
        let path = nv_rs_core::gpu::gsp_ucode::bootloader_firmware_name(self.fw_family);
        let (data, size, handle) = self.request_fw_path(path)?;
        let bytes = unsafe { core::slice::from_raw_parts(data, size) };
        let res = (|| {
            let (img, code_off, data_off, manifest_off) =
                fw::parse_riscv_bootloader(bytes).map_err(fw_errno)?;
            self.boot.alloc_into(&mut self.dma, img.len() as u64)?;
            self.boot.write(&mut self.dma, 0, img)?;
            self.boot_code = code_off;
            self.boot_data = data_off;
            self.boot_manifest = manifest_off;
            Ok(())
        })();
        unsafe { nv_rs_firmware_release(handle) };
        res
    }
    #[inline(never)]
    fn gsprm_load(&mut self) -> Result<(), i32> {
        for &release in gsp_image::releases_for_abi(self.abi) {
            let Some(name) = gsp_image::firmware_filename_for_release(self.fw_family, release)
            else {
                continue;
            };
            match self.request_fw_path(name) {
                Ok((data, size, handle)) => {
                    self.firmware_620_73 = release == GspFwRelease::V620_73_04;
                    let result = self
                        .gsprm_copy(unsafe { core::slice::from_raw_parts(data, size) }, release);
                    unsafe { nv_rs_firmware_release(handle) };
                    return result;
                }
                Err(-2) => continue,
                Err(error) => return Err(error),
            }
        }
        self.error(
            b"gsp firmware: no image matching the selected ABI\0",
            0,
            0,
            0,
            0,
        );
        Err(-2)
    }

    #[inline(never)]
    fn gsprm_copy(&mut self, file: &[u8], release: GspFwRelease) -> Result<(), i32> {
        let elf = GspFirmware::parse(file).map_err(|_| EINVAL)?;
        if !elf.validate_version(release.fw_version()) {
            self.error(
                b"gsp firmware: .fwversion does not match requested release\0",
                0,
                0,
                0,
                0,
            );
            return Err(EINVAL);
        }
        let image = elf.fwimage().ok_or(EINVAL)?;
        let profile = self.boot_id.profile().ok_or(EOPNOTSUPP)?;
        let sig = elf.signature_for(&profile, false).ok_or(EINVAL)?;
        let (page, runs) = Self::copy_radix3(
            &mut self.dma,
            &mut self.radix3,
            &mut self.image,
            self.elem,
            image,
        )?;
        self.image_len = image.len() as u64;
        self.sig_len = fw::align_up(sig.len() as u64, 256);
        self.sig.alloc_into(&mut self.dma, self.sig_len)?;
        self.sig.write(&mut self.dma, 0, sig)?;
        self.note(
            b"gsp_ga10x.bin: .fwimage bytes, pages, runs, signature bytes\0",
            self.image_len,
            page,
            runs as u64,
            sig.len() as u64,
        );
        Ok(())
    }

    #[inline(never)]
    fn copy_radix3(
        dma: &mut LinuxDma,
        table: &mut DmaBuf,
        image_runs: &mut [DmaBuf; MAX_IMAGE_RUNS],
        scratch: *mut u8,
        image: &[u8],
    ) -> Result<(u64, usize), i32> {
        let r3 = fw::Radix3::new(image.len() as u64).map_err(fw_errno)?;
        let runs = (image.len() as u64).div_ceil(IMAGE_RUN) as usize;
        if runs > MAX_IMAGE_RUNS {
            return Err(E2BIG);
        }
        table.alloc_into(dma, r3.table_bytes())?;
        let table_dma = table.addr();
        {
            let elem = unsafe { core::slice::from_raw_parts_mut(scratch, fw::MAX_ELEMENT_BYTES) };
            let upper = &mut elem[..2 * GSP_PAGE as usize];
            fw::zero(upper);
            r3.write_upper(upper, table_dma).map_err(fw_errno)?;
            table.write(dma, 0, upper)?;
        }
        // the image in 2 MiB runs; each run's pages into level 2 (one table page at a time)
        let mut page = 0u64;
        for (run, buf) in image_runs[..runs].iter_mut().enumerate() {
            let off = run as u64 * IMAGE_RUN;
            let len = (image.len() as u64 - off).min(IMAGE_RUN);
            buf.alloc_into(dma, len)?;
            let chunk = &image[off as usize..(off + len) as usize];
            buf.write(dma, 0, chunk)?;
            let base = buf.addr();
            let pages = len.div_ceil(GSP_PAGE);
            let elem = unsafe { core::slice::from_raw_parts_mut(scratch, fw::MAX_ELEMENT_BYTES) };
            let ptes = &mut elem[..(pages * 8) as usize];
            for i in 0..pages {
                fw::wr64(ptes, (i * 8) as usize, base + i * GSP_PAGE).map_err(fw_errno)?;
            }
            table.write(dma, r3.l2_entry(page), ptes)?;
            page += pages;
        }
        Ok((page, runs))
    }

    #[inline(never)]
    fn load_ucodes_620(&mut self) -> Result<(), i32> {
        let path = if self.firmware_620_73 {
            "nvidia/620.73.04/ucodes_ga10x.bin"
        } else {
            "nvidia/620.70.06/ucodes_ga10x.bin"
        };
        let (data, size, handle) = self.request_fw_path(path)?;
        let bytes = unsafe { core::slice::from_raw_parts(data, size) };
        let result = if bytes.starts_with(b"NVUCODES") {
            Self::copy_radix3(
                &mut self.dma,
                &mut self.ucodes_radix3,
                &mut self.ucodes,
                self.elem,
                bytes,
            )
        } else {
            Err(EINVAL)
        };
        unsafe { nv_rs_firmware_release(handle) };
        let (pages, runs) = result?;
        self.ucodes_len = size as u64;
        self.note(
            b"ucodes_ga10x.bin: bytes, pages, runs\0",
            self.ucodes_len,
            pages,
            runs as u64,
            0,
        );
        Ok(())
    }
    #[inline(never)]
    fn libos_init(&mut self) -> Result<(), i32> {
        self.libos.alloc_into(&mut self.dma, GSP_PAGE)?;
        let r620 = self.abi == GspAbiVersion::R620;
        let regions: &[(&[u8], u64)] = &[
            (b"LOGINIT", fw::LIBOS_LOG_BYTES),
            (b"LOGINTR", fw::LIBOS_LOG_BYTES),
            (b"LOGRM", fw::LIBOS_LOG_BYTES),
            (b"LOGMNOC", fw::LIBOS_LOG_BYTES),
            (b"LOGDBG", fw::LIBOS_LOG_BYTES),
            (b"LOGROOT", GSP_PAGE),
            (b"LOGRMON", GSP_PAGE),
            (b"LOGKRNL", fw::LIBOS_LOG_BYTES),
        ];
        let regions = if r620 { regions } else { &regions[..3] };
        let elem = unsafe { core::slice::from_raw_parts_mut(self.elem, fw::MAX_ELEMENT_BYTES) };
        let args = &mut elem[..GSP_PAGE as usize];
        fw::zero(args);
        for (i, (name, size)) in regions.iter().copied().enumerate() {
            self.logs[i].alloc_into(&mut self.dma, size)?;
            let log_dma = self.logs[i].addr();
            fw::write_libos_arg(args, i, fw::libos_id8(name), log_dma, size).map_err(fw_errno)?;
            if r620 {
                self.logs[i].write(&mut self.dma, 8, &log_dma.to_le_bytes())?;
                continue;
            }
            let ptes = unsafe {
                core::slice::from_raw_parts_mut(
                    self.elem.add(GSP_PAGE as usize),
                    (fw::LIBOS_LOG_BYTES / GSP_PAGE * 8 + 8) as usize,
                )
            };
            fw::zero(ptes);
            fw::write_log_ptes(ptes, log_dma, fw::LIBOS_LOG_BYTES).map_err(fw_errno)?;
            self.logs[i].write(&mut self.dma, 0, ptes)?;
        }
        self.queues = match self.abi {
            GspAbiVersion::R580 => fw::Queues::new(QUEUE_BYTES),
            GspAbiVersion::R620 => fw::Queues::with_status_size(QUEUE_BYTES, STATUS_QUEUE_BYTES_620),
        };
        self.shm
            .alloc_into(&mut self.dma, self.queues.total_bytes())?;
        self.rmargs.alloc_into(&mut self.dma, GSP_PAGE)?;
        fw::write_libos_arg(
            args,
            regions.len(),
            fw::libos_id8(b"RMARGS"),
            self.rmargs.addr(),
            GSP_PAGE,
        )
        .map_err(fw_errno)?;
        if r620 {
            const OOM_REPORT_BYTES: u64 = 16 * 1024;
            self.oom_report.alloc_into(&mut self.dma, OOM_REPORT_BYTES)?;
            self.rm_state_monitor.alloc_into(&mut self.dma, GSP_PAGE)?;
            fw::write_libos_arg(
                args,
                regions.len() + 1,
                fw::libos_id8(b"OOMRPT"),
                self.oom_report.addr(),
                OOM_REPORT_BYTES,
            )
            .map_err(fw_errno)?;
        }
        self.libos.write(&mut self.dma, 0, args)?;
        // the PTE array and the command queue header (the first 2 pages of the shared memory)
        let q = self.queues;
        let head = &mut elem[..(q.cmdq + GSP_PAGE) as usize];
        fw::zero(head);
        let shm_dma = self.shm.addr();
        q.write_headers_abi(head, shm_dma, self.abi).map_err(fw_errno)?;
        self.shm.write(&mut self.dma, 0, head)?;
        let rm = &mut elem[..GSP_PAGE as usize];
        fw::zero(rm);
        if self.abi == GspAbiVersion::R620 {
            q.write_rm_args_620(
                rm,
                shm_dma,
                self.rm_state_monitor.addr(),
                self.ucodes_radix3.addr(),
                self.ucodes_len,
            )
            .map_err(fw_errno)?;
            self.wr(RPC_CMD_HEAD, 0);
        } else {
            q.write_rm_args(rm, shm_dma).map_err(fw_errno)?;
        }
        self.rmargs.write(&mut self.dma, 0, rm)?;
        self.note(
            b"LibOS args, queues (dma, PTEs, entries)\0",
            self.libos.addr(),
            shm_dma,
            q.ptes,
            u64::from(q.count),
        );
        Ok(())
    }

    // ---- RPC transport (nouveau r535/rpc.c) ----
    #[inline(never)]
    fn push(&mut self, function: u32, payload: &[u8], rpc_seq: u32) -> Result<(), i32> {
        let abi = self.abi;
        if payload.len() > fw::max_rpc_payload(abi) {
            return Err(E2BIG);
        }
        let elem = unsafe { core::slice::from_raw_parts_mut(self.elem, fw::MAX_ELEMENT_BYTES) };
        let len = fw::frame_element_abi(elem, function, payload, rpc_seq, self.cmdq_seq, abi)
            .map_err(fw_errno)?;

        self.push_element(len)
    }

    #[inline(never)]
    fn push_element(&mut self, len: usize) -> Result<(), i32> {
        if self.abi == GspAbiVersion::R620 {
            return self.push_element_620(len);
        }
        self.cmdq_seq = self.cmdq_seq.wrapping_add(1);
        let q = self.queues;
        let cnt = q.count;
        let mut wptr = self.shm.rd32(&self.dma, q.cmdq_write_ptr());
        if wptr >= cnt {
            return Err(EIO);
        }
        let (mut off, mut left) = (0usize, len);
        while left > 0 {
            let end = now_ns() + 1_000_000_000;
            let free = loop {
                let rptr = self.shm.rd32(&self.dma, q.cmdq_read_ptr()) % cnt;
                let mut free = rptr + cnt - wptr - 1;
                if free >= cnt {
                    free -= cnt;
                }
                if free >= 1 {
                    break free;
                }
                if now_ns() > end {
                    return Err(ETIMEDOUT);
                }
                sleep_us(10);
            };
            let step = free.min(cnt - wptr);
            let size = left.min(step as usize * GSP_PAGE as usize);
            let elem = unsafe { core::slice::from_raw_parts(self.elem, fw::MAX_ELEMENT_BYTES) };
            self.shm
                .write(&mut self.dma, q.cmdq_entry(wptr), &elem[off..off + size])?;
            wptr += (size as u64).div_ceil(GSP_PAGE) as u32;
            if wptr == cnt {
                wptr = 0;
            }
            off += size;
            left -= size;
        }
        self.shm.wr32(&self.dma, q.cmdq_write_ptr(), wptr)?;
        self.wr(RPC_CMD_HEAD, 0);
        Ok(())
    }

    #[inline(never)]
    fn push_element_620(&mut self, len: usize) -> Result<(), i32> {
        let q = self.queues;
        let pages = len.div_ceil(GSP_PAGE as usize) as u32;
        if !poll_sleep(1_000_000, || {
            let used = self.cmdq_head.wrapping_sub(self.rd(RPC_CMD_TAIL));
            used <= q.count - pages
        }) {
            return Err(ETIMEDOUT);
        }
        let elem = unsafe { core::slice::from_raw_parts(self.elem, len) };
        for (offset, page) in elem.chunks(GSP_PAGE as usize).enumerate() {
            let slot = self.cmdq_head.wrapping_add(offset as u32) % q.count;
            self.shm.write(&mut self.dma, q.cmdq_entry(slot), page)?;
        }
        self.cmdq_head = self.cmdq_head.wrapping_add(pages);
        self.wr(RPC_CMD_HEAD, self.cmdq_head);
        Ok(())
    }

    fn msgq_used(&self) -> u32 {
        let q = self.queues;
        if self.abi == GspAbiVersion::R620 {
            let used = self.rd(RPC_MSG_HEAD).wrapping_sub(self.msgq_tail);
            return if used <= q.status_count { used } else { 0 };
        }
        let w = self.shm.rd32(&self.dma, q.msgq_write_ptr()) % q.count;
        let r = self.shm.rd32(&self.dma, q.msgq_read_ptr()) % q.count;
        (w + q.count - r) % q.count
    }

    fn msgq_read_slot(&self) -> u32 {
        let q = self.queues;
        if self.abi == GspAbiVersion::R620 {
            return self.msgq_tail % q.status_count;
        }
        self.shm.rd32(&self.dma, q.msgq_read_ptr()) % q.status_count
    }

    fn msgq_consume(&mut self, pages: u32) -> Result<(), i32> {
        let q = self.queues;
        if self.abi == GspAbiVersion::R620 {
            self.msgq_tail = self.msgq_tail.wrapping_add(pages);
            self.wr(RPC_MSG_TAIL, self.msgq_tail);
            return Ok(());
        }
        let slot = (self.msgq_read_slot() + pages) % q.status_count;
        self.shm.wr32(&self.dma, q.msgq_read_ptr(), slot)
    }

    #[inline(never)]
    fn link_status_queue_620(&mut self) -> Result<(), i32> {
        let q = self.queues;
        if !poll_sleep(4_000_000, || {
            self.shm.rd32(&self.dma, q.msgq) & 0xffff == 2
                && self.shm.rd32(&self.dma, q.msgq + 4) == q.status_bytes() as u32
                && self.shm.rd32(&self.dma, q.msgq + 8) == GSP_PAGE as u32
                && self.shm.rd32(&self.dma, q.msgq + 12) == q.status_count
                && self.shm.rd32(&self.dma, q.msgq + 16) == GSP_PAGE as u32
        }) {
            self.error(
                b"GSP status queue did not link (version, size, count, entry offset)\0",
                u64::from(self.shm.rd32(&self.dma, q.msgq)),
                u64::from(self.shm.rd32(&self.dma, q.msgq + 4)),
                u64::from(self.shm.rd32(&self.dma, q.msgq + 12)),
                u64::from(self.shm.rd32(&self.dma, q.msgq + 16)),
            );
            return Err(ETIMEDOUT);
        }
        self.wr(RPC_MSG_TAIL, 0);
        Ok(())
    }

    /// One message into the element scratch (its RPC header and payload from offset 0). `Ok(None)`: none within
    /// `timeout_us`, or a malformed one was dropped. A message that cannot be dropped either (its element header's
    /// page count is no good) stops the transport: every later RPC fails with ENODEV until the GPU is torn down.
    #[inline(never)]
    fn recv(&mut self, timeout_us: u64) -> Result<Option<QueueMessage>, i32> {
        if !poll_sleep(timeout_us, || self.msgq_used() >= 1) {
            return Ok(None);
        }
        let abi = self.abi;
        let hdr = fw::element_header_bytes(abi);
        let q = self.queues;
        let rptr = self.msgq_read_slot();
        let mut head = [0u8; fw::ELEMENT_HEADER_BYTES + fw::RPC_HEADER_BYTES];
        self.shm
            .read(&mut self.dma, q.msgq_entry(rptr), &mut head)?;
        let gmcapi_len = if abi == GspAbiVersion::R620 {
            match gmcapi::element_payload_len(&head) {
                Ok(len) => len,
                Err(_) => return self.drop_message(rptr, &head),
            }
        } else {
            None
        };
        let (message, len) = match gmcapi_len {
            Some(len) => (QueueMessage::Gmcapi(len), len),
            None => match fw::parse_reply_abi(&head, abi) {
                Ok(r) if (r.length as usize) <= fw::MAX_ELEMENT_BYTES - hdr => {
                    (QueueMessage::Rpc(r), r.length as usize)
                }
                _ => return self.drop_message(rptr, &head),
            },
        };
        let min_pages = (hdr + len).div_ceil(GSP_PAGE as usize) as u32;
        let pages = match fw::element_pages(&head, abi) {
            Ok(p) if p >= min_pages && p <= (fw::MAX_ELEMENT_BYTES / GSP_PAGE as usize) as u32 => p,
            _ => return self.drop_message(rptr, &head),
        };
        if !poll_sleep(1_000_000, || self.msgq_used() >= pages) {
            return self.drop_message(rptr, &head);
        }
        let total = (q.status_count - rptr) as usize * GSP_PAGE as usize - hdr;
        let first = len.min(total);
        let elem = unsafe { core::slice::from_raw_parts_mut(self.elem, fw::MAX_ELEMENT_BYTES) };
        self.shm.read(
            &mut self.dma,
            q.msgq_entry(rptr) + hdr as u64,
            &mut elem[..first],
        )?;
        if first < len {
            self.shm
                .read(&mut self.dma, q.msgq_entry(0), &mut elem[first..len])?;
        }
        self.msgq_consume(pages)?;
        Ok(Some(message))
    }

    /// A message whose RPC header is no good (length out of range, or longer than what GSP-RM wrote): skipped by the
    /// page count of its element header when that fits what is in the queue, so the queue keeps moving; otherwise the
    /// transport stops (`running` off), since the read pointer cannot be placed again.
    #[inline(never)]
    fn drop_message(&mut self, rptr: u32, head: &[u8]) -> Result<Option<QueueMessage>, i32> {
        let abi = self.abi;
        let elem_pages = fw::element_pages(head, abi).unwrap_or(0);
        let (length, function) = match fw::parse_reply_abi(head, abi) {
            Ok(r) => (r.length, r.function),
            Err(_) => (0, 0),
        };
        let max_pages = (fw::MAX_ELEMENT_BYTES / GSP_PAGE as usize) as u32;
        if elem_pages == 0 || elem_pages > max_pages || elem_pages > self.msgq_used() {
            self.error(
                b"msgq: bad message, cannot skip it: GSP-RM transport stopped (length, function, pages, rptr)\0",
                u64::from(length),
                u64::from(function),
                u64::from(elem_pages),
                u64::from(rptr),
            );
            self.running = false;
            return Err(ENODEV);
        }
        self.error(
            b"msgq: bad message dropped (length, function, pages, rptr)\0",
            u64::from(length),
            u64::from(function),
            u64::from(elem_pages),
            u64::from(rptr),
        );
        self.msgq_consume(elem_pages)?;
        Ok(None)
    }

    fn mark_stale(&mut self, function: u32, seq: u32) {
        self.stale[self.stale_next % self.stale.len()] = (function, seq);
        self.stale_next = self.stale_next.wrapping_add(1);
    }

    fn take_stale(&mut self, function: u32, seq: u32) -> bool {
        for s in self.stale.iter_mut() {
            if s.0 == function && s.0 != 0 && s.1 == seq {
                *s = (0, 0);
                return true;
            }
        }
        false
    }

    /// Waits for the reply to `function` (sequence `seq`), handling the events GSP-RM sends meanwhile. Replies left
    /// by requests that timed out or were sent without waiting are recognized by their sequence and dropped.
    #[inline(never)]
    fn wait(
        &mut self,
        function: u32,
        seq: u32,
        rx: &mut [u8],
        timeout_ms: u64,
    ) -> Result<(u32, usize), i32> {
        let end = now_ns() + timeout_ms * 1_000_000;
        loop {
            let left = end.saturating_sub(now_ns()) / 1000;
            if left == 0 {
                // which side stalled: GSP-RM not consuming commands, or replies not arriving
                let q = self.queues;
                let (cmd_r, cmd_w, msg_r, msg_w) =
                    if self.abi == GspAbiVersion::R620 {
                        (
                            self.rd(RPC_CMD_TAIL),
                            self.cmdq_head,
                            self.msgq_tail,
                            self.rd(RPC_MSG_HEAD),
                        )
                    } else {
                        (
                            self.shm.rd32(&self.dma, q.cmdq_read_ptr()),
                            self.shm.rd32(&self.dma, q.cmdq_write_ptr()),
                            self.shm.rd32(&self.dma, q.msgq_read_ptr()),
                            self.shm.rd32(&self.dma, q.msgq_write_ptr()),
                        )
                    };
                self.error(
                    b"rpc timeout (fn, seq, cmdq r|w, msgq r|w)\0",
                    u64::from(function),
                    u64::from(seq),
                    (u64::from(cmd_r) << 32) | u64::from(cmd_w),
                    (u64::from(msg_r) << 32) | u64::from(msg_w),
                );
                self.dump(b"rpc timeout regs\0");
                self.mark_stale(function, seq);
                return Err(ETIMEDOUT);
            }
            // whatever ends the wait early, the request stays known: its reply, if it still comes, is dropped
            let m = match self.recv(left) {
                Ok(Some(QueueMessage::Rpc(m))) => m,
                Ok(Some(QueueMessage::Gmcapi(len))) => {
                    let payload = unsafe { core::slice::from_raw_parts(self.elem, len) };
                    let handled = gmcapi::parse_message(payload)
                        .map_err(fw_errno)
                        .and_then(|event| self.gmcapi_event(event));
                    if let Err(error) = handled {
                        self.mark_stale(function, seq);
                        return Err(error);
                    }
                    continue;
                }
                Ok(None) => continue,
                Err(e) => {
                    self.mark_stale(function, seq);
                    return Err(e);
                }
            };
            let n = m.payload_len();
            if m.function == function {
                let event = function >= 0x1000;
                // a reply with another sequence answers another request (one given up on, or sent without
                // waiting): never this one's
                if !event && m.sequence != seq {
                    let known = self.take_stale(m.function, m.sequence);
                    if !known && self.seq_mismatch < 4 {
                        self.seq_mismatch += 1;
                        self.note(
                            b"rpc: reply to another request dropped (function, got, sent)\0",
                            u64::from(function),
                            u64::from(m.sequence),
                            u64::from(seq),
                            0,
                        );
                    }
                    continue;
                }
                let elem = unsafe { core::slice::from_raw_parts(self.elem, fw::MAX_ELEMENT_BYTES) };
                let c = n.min(rx.len());
                fw::copy(
                    &mut rx[..c],
                    &elem[fw::RPC_HEADER_BYTES..fw::RPC_HEADER_BYTES + c],
                );
                return Ok((m.result, n));
            }
            if self.take_stale(m.function, m.sequence) {
                // a reply to a request sent without waiting (GSP_SET_SYSTEM_INFO, SET_REGISTRY) or given up on:
                // dropped, but an error in it is worth seeing
                if m.result != 0 {
                    self.error(
                        b"rpc: dropped reply carried an error (function, result, private, seq)\0",
                        u64::from(m.function),
                        u64::from(m.result),
                        u64::from(m.result_private),
                        u64::from(m.sequence),
                    );
                }
                continue;
            }
            if let Err(e) = self.event(&m) {
                self.mark_stale(function, seq);
                return Err(e);
            }
        }
    }
    /// Read the FIFO and graphics context-switch diagnostics attached to an RC event.
    #[inline(never)]
    fn trace_rc_journal(&self, payload: &[u8]) {
        unsafe extern "C" { fn nv_rs_ga10x_route_trace() -> bool; }
        if !unsafe { nv_rs_ga10x_route_trace() } {
            return;
        }
        // rpc_rc_triggered_v17_02, followed by 8-byte aligned journal records.
        // Each record has a 40-byte RmRCCommonJournal_RECORD and a
        // RmRcDiag_RECORD with a 28-byte header and 200 16-byte entries.
        const JOURNAL_OFFSET: usize = 68;
        const RECORD_BYTES: usize = 3272;
        let bytes = fw::rd32(payload, 64).unwrap_or(0) as usize;
        let Some(journal) = payload.get(JOURNAL_OFFSET..JOURNAL_OFFSET + bytes) else {
            return;
        };
        self.note(b"PBDMA journal (bytes, instblock lo, hi, aperture)\0",
                  bytes as u64, u64::from(fw::rd32(payload, 48).unwrap_or(0)),
                  u64::from(fw::rd32(payload, 52).unwrap_or(0)),
                  u64::from(fw::rd32(payload, 56).unwrap_or(0)));
        let mmu_fault = matches!(fw::rd32(payload, 16), Ok(31 | 44));
        if mmu_fault {
            self.note(b"MMU fault (scope, MMU type, channel info)\0",
                      u64::from(fw::rd32(payload, 20).unwrap_or(0)),
                      u64::from(fw::rd32(payload, 36).unwrap_or(0)),
                      u64::from(fw::rd32(payload, 44).unwrap_or(0)), 0);
        }
        for record in journal.chunks_exact(RECORD_BYTES) {
            let count = usize::from(fw::rd16(record, 56).unwrap_or(0)).min(200);
            let kind = fw::rd16(record, 48).unwrap_or(0);
            self.note(b"PBDMA journal record (type, flags, entries)\0", u64::from(kind),
                      u64::from(fw::rd32(record, 52).unwrap_or(0)), count as u64, 0);
            if kind != 1 && !(mmu_fault && matches!(kind, 3 | 4)) {
                continue;
            }
            for i in 0..count {
                let at = 68 + 16 * i;
                let offset = fw::rd32(record, at).unwrap_or(0);
                let pbdma = (0x40000..0x41000).contains(&offset)
                    && matches!(offset & 0x7ff, 0x14 | 0x48 | 0x68 | 0x84 | 0x88 | 0x8c | 0x90 | 0x108 | 0x110 | 0x114);
                let gr = mmu_fault && (matches!(kind, 3 | 4)
                    || (0x400000..0x420000).contains(&offset));
                if !pbdma && !gr {
                    continue;
                }
                let word = |offset| u64::from(fw::rd32(record, at + offset).unwrap_or(0));
                self.note(b"RC journal entry (offset, tag, value, attr)\0",
                          word(0), word(4), word(8), word(12));
            }
        }
    }

    #[inline(never)]
    fn event(&mut self, m: &fw::RpcReply) -> Result<(), i32> {
        let n = m.payload_len();
        let elem = unsafe { core::slice::from_raw_parts(self.elem, fw::MAX_ELEMENT_BYTES) };
        let p = &elem[fw::RPC_HEADER_BYTES..fw::RPC_HEADER_BYTES + n];
        match m.function {
            function::EVENT_RUN_CPU_SEQUENCER => {
                if let Err(e) = self.run_sequencer(n) {
                    self.error(b"sequencer failed\0", e as u64, 0, 0, 0);
                }
            }
            function::EVENT_OS_ERROR_LOG => {
                // rpc_os_error_log_v17_00: exceptType, prevXid, runlistId, chid, errString
                if n >= 16 {
                    self.last_os_error = fw::rd32(p, 0).unwrap_or(0);
                    let text = &p[16..];
                    let len = text
                        .iter()
                        .position(|&c| c == 0)
                        .unwrap_or(text.len())
                        .min(256);
                    unsafe {
                        nv_rs_ga10x_text(
                            self.pci,
                            b"GSP-RM error log: Xid, runlist, chid\0".as_ptr(),
                            self.last_os_error,
                            fw::rd32(p, 8).unwrap_or(0),
                            fw::rd32(p, 12).unwrap_or(0),
                            text.as_ptr(),
                            len as u32,
                        )
                    };
                }
            }
            function::EVENT_RC_TRIGGERED => {
                // rpc_rc_triggered_v17_02: engine, chid, gfid, exceptLevel, exceptType, scope, ..., mmuFaultAddrLo / Hi
                if n >= 0x2c {
                    let r = |o| u64::from(fw::rd32(p, o).unwrap_or(0));
                    self.error(
                        b"GSP-RM: RC triggered (engine, chid, type, fault address)\0",
                        r(0),
                        r(4),
                        r(16),
                        r(32) << 32 | r(28),
                    );
                    if matches!(r(16), 31 | 32 | 44 | 45) {
                        self.trace_rc_journal(p);
                    }
                }
            }
            function::EVENT_MMU_FAULT_QUEUED => {
                self.error(b"GSP-RM: MMU fault queued\0", 0, 0, 0, 0)
            }
            function::EVENT_GSP_LOCKDOWN_NOTICE => {
                if n >= 4 {
                    self.in_lockdown = fw::rd32(p, 0).unwrap_or(0) != 0;
                    self.note(
                        b"GSP-RM: lockdown notice (lockdown)\0",
                        u64::from(self.in_lockdown),
                        0,
                        0,
                        0,
                    );
                }
            }
            function::EVENT_POST_EVENT => {
                unsafe extern "C" { fn nv_rs_ga10x_route_trace() -> bool; }
                if n >= 29 && unsafe { nv_rs_ga10x_route_trace() } {
                    let r = |offset| u64::from(fw::rd32(p, offset).unwrap_or(0));
                    self.note(b"GSP posted event (client, object, index, status)\0",
                              r(0), r(4), r(8), r(20));
                }
            }
            function::EVENT_GSP_POST_NOCAT_RECORD
            | function::EVENT_UCODE_LIBOS_PRINT
            | function::EVENT_PERF_BRIDGELESS_INFO_UPDATE
            | function::GSP_SET_SYSTEM_INFO
            | function::SET_REGISTRY => {}
            f => self.note(
                b"msg ignored (function, length, result)\0",
                u64::from(f),
                n as u64,
                u64::from(m.result),
                0,
            ),
        }
        Ok(())
    }

    /// One RPC: the request, then its reply (`(rpc_result, reply payload bytes)`; up to `rx.len()` copied).
    #[inline(never)]
    pub fn rpc(&mut self, function: u32, tx: &[u8], rx: &mut [u8]) -> Result<(u32, usize), i32> {
        if !self.running {
            return Err(ENODEV);
        }
        let seq = self.rpc_seq;
        self.rpc_seq = self.rpc_seq.wrapping_add(1);
        self.push(function, tx, seq)?;
        self.wait(function, seq, rx, RPC_TIMEOUT_MS)
    }

    /// One RPC with the request in `buf[..tx_len]`; the reply payload replaces it (`(rpc_result, reply bytes)`).
    #[inline(never)]
    pub fn rpc_inplace(
        &mut self,
        function: u32,
        buf: &mut [u8],
        tx_len: usize,
    ) -> Result<(u32, usize), i32> {
        if !self.running {
            return Err(ENODEV);
        }
        let tx_len = tx_len.min(buf.len());
        let seq = self.rpc_seq;
        self.rpc_seq = self.rpc_seq.wrapping_add(1);
        self.push(function, &buf[..tx_len], seq)?;
        self.wait(function, seq, buf, RPC_TIMEOUT_MS)
    }

    /// Whether the DMA context is closed: GSP-RM and the falcons are stopped and their system memory freed.
    pub fn dma_closed(&self) -> bool {
        !self.dma_open
    }

    /// A request whose reply is not waited for (it is dropped when it comes).
    #[inline(never)]
    fn send(&mut self, function: u32, tx: &[u8]) -> Result<(), i32> {
        let seq = self.rpc_seq;
        self.rpc_seq = self.rpc_seq.wrapping_add(1);
        self.push(function, tx, seq)?;
        self.mark_stale(function, seq);
        Ok(())
    }

    // ---- the CPU sequencer (nouveau r535_gsp_msg_run_cpu_sequencer) ----

    fn reset_riscv(&self) -> Result<(), i32> {
        self.flcn_reset_eng(GSP)?;
        self.fmask(GSP, 0x1668, 0x111, 0x111);
        Ok(())
    }

    #[inline(never)]
    fn resume_riscv(&self) -> Result<(), i32> {
        self.reset_riscv()?;
        self.fwr(GSP, 0x040, self.libos.addr() as u32);
        self.fwr(GSP, 0x044, (self.libos.addr() >> 32) as u32);
        self.start_falcon(SEC2);
        if !poll_sleep(2_000_000, || self.rd(0x11_80f8) & 0x0400_0000 != 0) {
            return Err(ETIMEDOUT);
        }
        let status = self.frd(SEC2, 0x040);
        if status != 0 {
            self.error(b"core resume: SEC2 mailbox0\0", u64::from(status), 0, 0, 0);
            return Err(EIO);
        }
        self.fwr(GSP, 0x080, 0);
        if self.frd(GSP, RV + 0x388) & 0x80 == 0 {
            return Err(EIO);
        }
        Ok(())
    }

    fn start_falcon(&self, base: u32) {
        let cpuctl = if self.frd(base, 0x100) & 0x40 != 0 { 0x130 } else { 0x100 };
        self.fwr(base, cpuctl, 2);
    }

    #[inline(never)]
    fn hs_transfer(&self, source: u64, offset: u32, dest: u32, len: u32, command: u32) -> Result<(), i32> {
        // The request refers to physical VRAM. Commit the DMA aperture only
        // after validating both ranges and waiting for the Falcon DMA queue.
        let bytes = len.checked_add(255).ok_or(EINVAL)? & !255;
        let start = source.checked_add(u64::from(offset)).ok_or(EINVAL)?;
        if bytes == 0 || bytes > 0x40000 || source & 255 != 0 || offset & 255 != 0
            || dest & 255 != 0 || dest.checked_add(bytes).is_none_or(|end| end > 0x40000)
            || start.checked_add(u64::from(bytes)).is_none_or(|end| end > self.layout.fb_size)
            || offset.checked_add(bytes).is_none()
        {
            return Err(EINVAL);
        }
        if !poll_sleep(20_000, || self.frd(GSP, 0x118) & 1 == 0) {
            return Err(ETIMEDOUT);
        }
        self.fwr(GSP, 0x110, (source >> 8) as u32);
        self.fwr(GSP, 0x128, ((source >> 40) as u32) & 0x1ff);
        for delta in (0..bytes).step_by(256) {
            if !poll_sleep(20_000, || self.frd(GSP, 0x118) & 1 == 0) {
                return Err(ETIMEDOUT);
            }
            self.fwr(GSP, 0x114, dest + delta);
            self.fwr(GSP, 0x11c, offset + delta);
            self.fwr(GSP, 0x118, command | 0x600);
        }
        if !poll_sleep(20_000, || self.frd(GSP, 0x118) & 2 != 0) {
            return Err(ETIMEDOUT);
        }
        Ok(())
    }

    #[inline(never)]
    fn exec_hs_binary_620(&self, hs: gmcapi::HsBinary) -> Result<(), i32> {
        self.note(
            b"GSP signed binary (ucode, engine, IMEM FB base, DMEM FB base)\0",
            u64::from(hs.ucode_id), u64::from(hs.engine_mask), hs.imem_phys, hs.dmem_phys,
        );
        self.note(
            b"GSP signed binary (IMEM VA, DMEM VA, IMEM bytes, DMEM bytes)\0",
            u64::from(hs.imem_va), u64::from(hs.dmem_va), u64::from(hs.imem_len), u64::from(hs.dmem_len),
        );
        if !poll_sleep(2_000_000, || self.frd(GSP, 0x040) & 0x8000_0000 != 0) {
            return Err(ETIMEDOUT);
        }
        self.flcn_reset(GSP)?;
        self.fmask(GSP, 0x624, 0x80, 0x80);
        self.fwr(GSP, 0x10c, 0);
        self.fmask(GSP, 0x600, 0x10007, 4); // physical local FB, BAR2 FN0
        self.hs_transfer(hs.imem_phys, hs.imem_va, hs.imem_pa, hs.imem_len, 0x14)?;
        let (offset, command) = if hs.dmem_va == u32::MAX { (0, 0) } else { (hs.dmem_va, 1 << 16) };
        self.hs_transfer(hs.dmem_phys, offset, hs.dmem_pa, hs.dmem_len, command)?;
        self.fwr(GSP, RV + 0x210, hs.signature_dmem);
        self.fwr(GSP, RV + 0x19c, hs.engine_mask);
        self.fwr(GSP, RV + 0x198, hs.ucode_id);
        self.fwr(GSP, RV + 0x180, 1);
        self.fwr(GSP, 0x040, 0xfe);
        self.fwr(GSP, 0x104, hs.imem_va);
        self.start_falcon(GSP);
        if !poll_sleep(2_000_000, || self.frd(GSP, 0x100) & 0x10 != 0) {
            return Err(ETIMEDOUT);
        }
        self.note(
            b"GSP signed binary finished (ucode, mailbox0, mailbox1)\0",
            u64::from(hs.ucode_id),
            u64::from(self.frd(GSP, 0x040)),
            u64::from(self.frd(GSP, 0x044)),
            0,
        );
        self.resume_riscv()
    }

    #[inline(never)]
    fn gmcapi_event(&self, event: gmcapi::Received<'_>) -> Result<(), i32> {
        use nv_rs_core::gpu::gsp_rpc::gmcapi_cmd;
        self.note(
            b"GMCAPI event (command, sequence, bytes)\0",
            u64::from(event.command), event.sequence, event.payload.len() as u64, 0,
        );
        match event.command {
            gmcapi_cmd::EXEC_HS_BINARY => {
                self.exec_hs_binary_620(gmcapi::HsBinary::parse(event.payload).map_err(fw_errno)?)
            }
            _ => Ok(()),
        }
    }
    #[inline(never)]
    fn run_sequencer(&mut self, n: usize) -> Result<(), i32> {
        let elem = unsafe { core::slice::from_raw_parts(self.elem, fw::MAX_ELEMENT_BYTES) };
        let p = &elem[fw::RPC_HEADER_BYTES..fw::RPC_HEADER_BYTES + n];
        let used = fw::rd32(p, 4).map_err(|_| EINVAL)? as usize;
        let stream = fw::span(p, 0x28, used * 4).map_err(|_| {
            self.error(
                b"sequencer: stream longer than the message (dwords, bytes)\0",
                used as u64,
                n as u64,
                0,
                0,
            );
            EINVAL
        })?;
        let (mut off, mut counts) = (0usize, [0u64; 4]);
        while off < stream.len() {
            let (cmd, len) = Command::decode(&stream[off..]).map_err(|_| {
                self.error(b"sequencer: bad command (offset)\0", off as u64, 0, 0, 0);
                EINVAL
            })?;
            off += len;
            match cmd {
                Command::RegWrite { addr, val } => {
                    self.wr(addr, val);
                    counts[0] += 1;
                }
                Command::RegModify { addr, mask, val } => {
                    self.regs.mask(addr, mask, val);
                    counts[1] += 1;
                }
                Command::RegPoll {
                    addr,
                    mask,
                    val,
                    timeout_us,
                    ..
                } => {
                    let us = if timeout_us != 0 {
                        u64::from(timeout_us)
                    } else {
                        4_000_000
                    };
                    let _ = self.rd(addr);
                    if !poll_sleep(us, || self.rd(addr) & mask == val) {
                        self.error(
                            b"sequencer: poll timed out (register, mask, value, now)\0",
                            u64::from(addr),
                            u64::from(mask),
                            u64::from(val),
                            u64::from(self.rd(addr)),
                        );
                    }
                    counts[2] += 1;
                }
                Command::DelayUs { val } => {
                    busy_us(val.min(10_000));
                    counts[3] += 1;
                }
                Command::RegStore { addr, index } => {
                    if let Some(s) = self.seq_save.get_mut(index as usize) {
                        *s = self.regs.rd(addr);
                    }
                    counts[3] += 1;
                }
                Command::CoreReset => {
                    let _ = self.flcn_reset(GSP);
                    self.fmask(GSP, 0x624, 0x80, 0x80);
                    self.fwr(GSP, 0x10c, 0);
                    counts[3] += 1;
                }
                Command::CoreStart => {
                    self.start_falcon(GSP);
                    counts[3] += 1;
                }
                Command::CoreWaitForHalt => {
                    let _ = poll_sleep(2_000_000, || self.frd(GSP, 0x100) & 0x10 != 0);
                    counts[3] += 1;
                }
                Command::CoreResume => {
                    self.resume_riscv()?;
                    counts[3] += 1;
                }
            }
        }
        self.note(
            b"sequencer: writes, modifies, polls, other\0",
            counts[0],
            counts[1],
            counts[2],
            counts[3],
        );
        Ok(())
    }

    // ---- boot ----
    #[inline(never)]
    fn fwsec_frts(&mut self) -> Result<(), i32> {
        if self.fw_family == nv_rs_core::gpu::gsp_boot::GspFirmwareChipFamily::Ga100 {
            // `_nv041327rm`: GA100 has no VBIOS FRTS carveout (`frts_size == 0`).
            return Ok(());
        }
        if (self.rd(0x1f_a828) >> 4) != 0 {
            self.error(
                b"WPR2 already up: not running FWSEC-FRTS (lo, hi)\0",
                u64::from(self.rd(0x1f_a824)),
                u64::from(self.rd(0x1f_a828)),
                0,
                0,
            );
            return Err(EBUSY);
        }
        self.fwsec_build(fw::FWSEC_CMD_FRTS, 3)?;
        let r = (|| -> Result<(), i32> {
            let (m0, m1) = self.run(3, GSP, 0, None)?;
            if m0 != 0 {
                self.error(
                    b"fwsec-frts: mailbox (mbox0, mbox1)\0",
                    u64::from(m0),
                    u64::from(m1),
                    0,
                    0,
                );
                return Err(EIO);
            }
            Ok(())
        })();
        let (h, dma) = self.hs_and_dma(3);
        h.buf.free(dma);
        let err = self.rd(0x1438) >> 16;
        let wpr2_lo = self.rd(0x1f_a824);
        let wpr2_hi = self.rd(0x1f_a828);
        self.note(
            b"fwsec-frts: result, error, WPR2 lo, hi\0",
            r.err().unwrap_or(0) as u64,
            u64::from(err),
            u64::from(wpr2_lo),
            u64::from(wpr2_hi),
        );
        r?;
        // Match `_nv041253rm` (`kgspExecuteFwsec`): verify both scratch error == 0 and WPR2 HI != 0.
        if err != 0 || (wpr2_hi >> 4) == 0 {
            return Err(EIO);
        }
        Ok(())
    }

    /// Everything up to the boot that needs no change on the card: the VBIOS, FWSEC, the FB layout, the Booters.
    #[inline(never)]
    fn init(&mut self) -> Result<(), i32> {
        use nv_rs_core::gpu::chip_arch::BootId;
        use nv_rs_core::gpu::gsp_boot::GspFirmwareChipFamily;
        let boot0 = self.rd(0);
        let boot42 = self.rd(0xa00);
        self.boot_id = BootId::from_pmc_boot(boot0, boot42);
        self.fw_family = GspFirmwareChipFamily::from_boot_id(&self.boot_id);
        self.abi = if self.fw_family == GspFirmwareChipFamily::Ga10x {
            crate::gsp_bringup::gsp_abi()
        } else {
            GspAbiVersion::R580
        };
        // Accept all FWSEC-FRTS + SEC2 Booter GSP-RM generations:
        // Turing (TU10x/TU11x), Ampere (GA100/GA10x), and Ada (AD10x).
        if self.fw_family.boot_mode().is_none() {
            self.error(
                b"PMC_BOOT_0: unsupported GSP booter family\0",
                u64::from(boot0),
                u64::from(boot42),
                0,
                0,
            );
            return Err(EOPNOTSUPP);
        }
        let wpr2_hi = self.rd(0x1f_a828);
        self.note(
            b"PMC_BOOT_0, GFW boot, WPR2 hi\0",
            u64::from(boot0),
            u64::from(self.rd(0x11_8234)),
            u64::from(wpr2_hi),
            0,
        );
        if self.abi == GspAbiVersion::R620 && wpr2_hi >> 4 != 0 {
            self.error(b"R620 boot refused: WPR2 already locked\0", u64::from(wpr2_hi), 0, 0, 0);
            return Err(EBUSY);
        }
        let e = unsafe { nv_rs_clock_store_alloc(fw::MAX_ELEMENT_BYTES) }.cast::<u8>();
        if e.is_null() {
            return Err(ENOMEM);
        }
        self.elem = e;
        if !self.is_fmc_boot() {
            self.vbios_load()?;
        }
        // Match `kmemsysReadUsableFbSize_GA102`: `NV_USABLE_FB_SIZE_IN_MB` (`0x1183a4`) reports
        // the exact usable FB size (e.g. 8188 MiB on RTX 4060 AD107 vs 8192 MiB in `0x100ce0`),
        // preventing `FWSEC-FRTS` error `0xbf`. Fall back to `read_vram_bytes_for_family` when
        // `0x1183a4` is unpopulated (e.g. Turing).
        let usable_fb_mb = self.rd(0x11_83a4);
        let raw_fb_mb = if usable_fb_mb != 0 && usable_fb_mb != u32::MAX {
            usable_fb_mb
        } else {
            self.boot_id
                .arch_family()
                .and_then(|fam| {
                    nv_rs_core::mmu::vram::read_vram_bytes_for_family(fam, |reg| Some(self.rd(reg)))
                })
                .map(|bytes| (bytes >> 20) as u32)
                .unwrap_or(0)
        };
        let vram_lim = unsafe { nv_rs_vram_limit_mb() };
        let fb_mb = (nv_rs_core::mmu::vram::clamp_vram_bytes(u64::from(raw_fb_mb) << 20, vram_lim)
            >> 20) as u32;
        let has_frts = !self.is_fmc_boot() && self.fw_family != GspFirmwareChipFamily::Ga100;
        self.layout =
            fw::fb_layout_for_family(fb_mb, self.rd(0x62_5f04), has_frts).map_err(|e| {
                self.error(b"usable FB size register\0", u64::from(fb_mb), 0, 0, 0);
                fw_errno(e)
            })?;
        if !self.is_fmc_boot() {
            if self.abi == GspAbiVersion::R580 {
                self.booter_build(0)?;
                self.booter_build(1)?;
            }
            self.fwsec_build(fw::FWSEC_CMD_SB, 2)?;
            // FWSEC-SB runs at unload, when the VBIOS copy is gone: its signature goes in now
            self.hs_patch(2)?;
        }
        Ok(())
    }
    #[inline(never)]
    fn gmcapi_init(&mut self) -> Result<(), i32> {
        let mut info = PciInfo::default();
        if unsafe { nv_rs_ga10x_pci_info(self.pci, &mut info) } != 0 {
            return Err(ENODEV);
        }
        let mut words = unsafe { Heap::<[u64; 128]>::zeroed() }.ok_or(ENOMEM)?;
        let (mirror_base, mirror_size) = fw::pci_config_mirror_for_family(self.fw_family);
        let registry_dwords: &[(&[u8], u32)] = if self.firmware_manages_contexts() {
            self.note(b"GSP-managed graphics context buffers\0", 0, 0, 0, 0);
            &[(b"RMSetClientRMAllocatedCtxBuffer", 0)]
        } else {
            &[]
        };
        let count = gmcapi::encode_system_info(
            &gmcapi::SystemInfo {
                pci_device_id: (u32::from(info.device) << 16) | u32::from(info.vendor),
                pci_sub_device_id: (u32::from(info.subsystem_device) << 16)
                    | u32::from(info.subsystem_vendor),
                pci_revision_id: u32::from(info.revision),
                gpu_phys_addr: info.bar[0],
                gpu_phys_fb_addr: info.bar[1],
                gpu_phys_inst_addr: info.bar[3],
                gpu_phys_io_addr: if info.io_bars & (1 << 5) != 0 {
                    info.bar[5]
                } else {
                    0
                },
                domain_bus_device_func: info.nvidia_domain_bus_device(),
                host_arch: if cfg!(target_arch = "aarch64") {
                    gmcapi::host_arch::AARCH64
                } else {
                    gmcapi::host_arch::X86_64
                },
                host_os_type: gmcapi::host_os_type::UNIX,
                pci_config_mirror: Some((mirror_base, mirror_size)),
                pcie: Some(gmcapi::PcieSystemInfo {
                    chipset_l1ss: info.chipset_l1ss,
                    link_cap: info.link_cap,
                    ..gmcapi::PcieSystemInfo::default()
                }),
                sys_timer_offset_ns: Some(0),
                max_user_va: info.max_user_va,
                host_page_size: info.page_size as u32,
                timeout_us_vgpu: 1_800_000,
                timeout_us_graphics_mode: 4_000_000,
                timeout_us_compute_mode: 30_000_000,
                pcie_flags: u64::from(info.behind_bridge != 0)
                    * gmcapi::pcie_flags::GPU_BEHIND_BRIDGE
                    | u64::from(info.flr_supported != 0) * gmcapi::pcie_flags::FLR_SUPPORTED
                    | u64::from(info.bar0_64b != 0) * gmcapi::pcie_flags::BAR0_64BIT,
                platform_flags: u64::from(info.is_passthru != 0)
                    * gmcapi::platform_flags::IS_PASSTHRU,
                feature_flags: gmcapi::feature_flags::DEFAULT_CHANNEL_INTERLEAVED_SCHED,
                registry_dwords,
                driver_name: b"NVRM",
                driver_version: if self.firmware_620_73 {
                    b"620.73.04"
                } else {
                    b"620.70.06"
                },
                ..gmcapi::SystemInfo::default()
            },
            words.get(),
        );
        let request = words.get().get(..count).ok_or(E2BIG)?;
        let sequence =
            self.send_gmcapi(gmcapi::CMD_GSP_INIT, gmcapi::STATIC_INFO_MAX_BYTES, request)?;
        self.note(
            b"GMCAPI GSP_INIT queued (sequence, words, command head, command tail)\0",
            sequence,
            count as u64,
            u64::from(self.cmdq_head),
            u64::from(self.rd(RPC_CMD_TAIL)),
        );
        self.wait_gmcapi_init(sequence)
    }

    #[inline(never)]
    fn send_gmcapi(&mut self, cmd: u32, response_bytes: u32, payload: &[u64]) -> Result<u64, i32> {
        let sequence = u64::from(self.rpc_seq);
        self.rpc_seq = self.rpc_seq.wrapping_add(1);
        let elem = unsafe { core::slice::from_raw_parts_mut(self.elem, fw::MAX_ELEMENT_BYTES) };
        let len = gmcapi::frame_command(elem, sequence, cmd, response_bytes, payload)
            .map_err(fw_errno)?;
        self.push_element(len)?;
        Ok(sequence)
    }

    #[inline(never)]
    fn wait_gmcapi_init(&mut self, sequence: u64) -> Result<(), i32> {
        let deadline = now_ns() + INIT_DONE_TIMEOUT_MS * 1_000_000;
        loop {
            let left = deadline.saturating_sub(now_ns()) / 1_000;
            if left == 0 {
                return Err(ETIMEDOUT);
            }
            match self.recv(left)? {
                Some(QueueMessage::Rpc(event)) => self.event(&event)?,
                Some(QueueMessage::Gmcapi(len)) => {
                    let payload = unsafe { core::slice::from_raw_parts(self.elem, len) };
                    let reply = gmcapi::parse_message(payload).map_err(fw_errno)?;
                    if !gmcapi::is_response(reply.command) {
                        self.gmcapi_event(reply)?;
                        continue;
                    }
                    if reply.sequence != sequence
                        || gmcapi::command_id(reply.command) != gmcapi::CMD_GSP_INIT
                    {
                        continue;
                    }
                    if reply.union_field != 0 {
                        self.error(
                            b"GMCAPI GSP_INIT returned status\0",
                            u64::from(reply.union_field),
                            0,
                            0,
                            0,
                        );
                        return Err(EREMOTEIO);
                    }
                    if reply.payload.len() % 8 != 0 {
                        return Err(EINVAL);
                    }
                    const REPLY_WORDS: usize = gmcapi::STATIC_INFO_MAX_BYTES as usize / 8;
                    let mut words =
                        unsafe { Heap::<[u64; REPLY_WORDS]>::zeroed() }.ok_or(ENOMEM)?;
                    let words = words
                        .get()
                        .get_mut(..reply.payload.len() / 8)
                        .ok_or(E2BIG)?;
                    for (word, chunk) in words.iter_mut().zip(reply.payload.chunks_exact(8)) {
                        *word = fw::rd64(chunk, 0).map_err(fw_errno)?;
                    }
                    let info = gmcapi::decode_static_info(words, &mut []).map_err(fw_errno)?;
                    self.note(
                        b"GMCAPI GSP_INIT reply (FB bytes, heap base, heap limit, keys)\0",
                        info.fb_length,
                        info.client_heap.map_or(0, |heap| heap.0),
                        info.client_heap.map_or(0, |heap| heap.1),
                        info.entries as u64,
                    );
                    if info.fb_length == 0 || info.client_heap.is_none() {
                        return Err(EIO);
                    }
                    self.r620_static_info.write(info);
                    self.has_r620_static_info = true;
                    return Ok(());
                }
                None => continue,
            }
        }
    }

    #[inline(never)]
    fn system_info(&mut self) -> Result<(), i32> {
        let mut info = PciInfo::default();
        if unsafe { nv_rs_ga10x_pci_info(self.pci, &mut info) } != 0 {
            return Err(ENODEV);
        }
        let (mirror_base, mirror_size) = fw::pci_config_mirror_for_family(self.fw_family);
        let bdf = info.nvidia_domain_bus_device();
        let s = fw::SystemInfo {
            bar0: info.bar[0],
            bar1: info.bar[1],
            bar3: info.bar[3],
            io: if info.io_bars & (1 << 5) != 0 {
                info.bar[5]
            } else {
                0
            },
            bdf,
            max_user_va: info.max_user_va,
            pci_config_mirror_base: mirror_base,
            pci_config_mirror_size: mirror_size,
            vendor: info.vendor,
            device: info.device,
            subsystem_vendor: info.subsystem_vendor,
            subsystem_device: info.subsystem_device,
            revision: info.revision,
            behind_bridge: info.behind_bridge != 0,
            flr_supported: info.flr_supported != 0,
            bar0_64b: info.bar0_64b != 0,
            is_passthru: info.is_passthru != 0,
            link_cap: info.link_cap,
            host_page_size: info.page_size,
        };
        let mut b = Bytes::zeroed(fw::SYSTEM_INFO_BYTES)?;
        fw::write_system_info(b.get(), &s).map_err(fw_errno)?;
        // acpiMethodData (_DOD, JT and Optimus _DSM) and bIsPrimary, as nouveau and OpenRM fill them on Optimus
        unsafe {
            nv_rs_ga10x_fill_acpi_sysinfo(
                self.pci,
                b.get().as_mut_ptr(),
                fw::SYSTEM_INFO_BYTES as u32,
            );
        }
        self.send(function::GSP_SET_SYSTEM_INFO, b.get())?;
        let mut r = Bytes::zeroed(256)?;
        let n = fw::write_registry(r.get()).map_err(fw_errno)?;
        self.send(function::SET_REGISTRY, &r.get()[..n])
    }
    #[inline]
    fn is_fmc_boot(&self) -> bool {
        self.fw_family.boot_mode() == Some(nv_rs_core::gpu::gsp_boot::GspBootMode::Fmc)
    }

    /// Programs a persistent 4 KiB coherent DMA page into `NV_PFB_NISO_FLUSH_SYSMEM_ADDR(_HI)`
    /// (`0x100c40`/`0x100c10`, matching `kmemsysProgramSysmemFlushBuffer_GA100`) so `SYS_MEMBAR`
    /// and GSP boot flushes never trigger strict-IOMMU (`AMD-Vi`/`DMAR`) `IO_PAGE_FAULT`.
    #[inline(never)]
    fn program_sysmem_flush(&mut self) -> Result<(), i32> {
        self.sysmem_flush.alloc_into(&mut self.dma, GSP_PAGE)?;
        let addr = self.sysmem_flush.addr();
        self.wr(0x10_0c40, (addr >> 40) as u32);
        self.wr(0x10_0c10, (addr >> 8) as u32);
        self.note(
            b"sysmem flush buffer programmed (dma, hi, lo)\0",
            addr,
            (addr >> 40) & 0xffff_ffff,
            (addr >> 8) & 0xffff_ffff,
            0,
        );
        Ok(())
    }

    /// Runs `SecurescrubUcode_AD10X` on SEC2 before `FWSEC-FRTS` on cold-boot Ada Lovelace
    /// (`kgspExecuteScrubberIfNeeded_AD102`: `NV_PGC6_BSI_SECURE_SCRATCH_15 <= 0x5fff_ffff`).
    #[inline(never)]
    fn run_ad10x_scrubber_if_needed(&mut self) -> Result<(), i32> {
        use nv_rs_core::gpu::gsp_boot::{ad102_scrubber_needed, GspFirmwareChipFamily};
        if self.fw_family != GspFirmwareChipFamily::Ad10x {
            return Ok(());
        }
        let mut io = PciRegIo(self.pci);
        if !ad102_scrubber_needed(&mut io).unwrap_or(false) {
            return Ok(());
        }
        let primary = nv_rs_core::gpu::gsp_ucode::scrubber_firmware_name(self.fw_family)
            .unwrap_or("nvidia/ad102/gsp/scrubber-580.bin");
        let (data, size, handle) = match self
            .request_fw_path(primary)
            .or_else(|_| self.request_fw_path("nvidia/ad102/sec2/scrubber-580.bin"))
        {
            Ok(fw) => fw,
            Err(e) => {
                self.note(
                    b"ad10x scrubber firmware not installed (errno, scratch15)\0",
                    e as u64,
                    u64::from(self.rd(0x11_80fc)),
                    0,
                    0,
                );
                return Ok(());
            }
        };
        let blob = unsafe { core::slice::from_raw_parts(data, size) };
        // Reuse slot 3 (`frts`) before `fwsec_frts()` builds into it.
        let build_res = self.booter_build_from_blob(3, blob, true);
        unsafe { nv_rs_firmware_release(handle) };
        build_res?;
        let run_res = self.run(3, SEC2, 0, Some(0));
        self.frts.buf.free(&mut self.dma);
        let (m0, m1) = run_res?;
        let scratch15 = self.rd(0x11_80fc);
        self.note(
            b"ad10x scrubber done (mbox0, mbox1, scratch15)\0",
            u64::from(m0),
            u64::from(m1),
            u64::from(scratch15),
            0,
        );
        // Match `_nv041258rm` (`kgspExecuteScrubberIfNeeded_AD102`): verify post-scrub `scratch15 > 0x5fff_ffff`.
        if m0 != 0 || scratch15 <= 0x5fff_ffff {
            return Err(EIO);
        }
        Ok(())
    }

    #[inline(never)]
    fn boot(&mut self) -> Result<(), i32> {
        self.bootloader_load()?;
        self.gsprm_load()?;
        if self.abi == GspAbiVersion::R620 {
            self.booter_build(0)?;
            self.booter_build(1)?;
            self.load_ucodes_620()?;
        }
        self.libos_init()?;
        self.program_sysmem_flush()?;
        if self.abi == GspAbiVersion::R580 {
            self.system_info()?;
        }
        let boot_len = self.boot.backing.bytes;
        self.layout
            .place_wpr2_abi(boot_len, self.image_len, self.abi)
            .map_err(fw_errno)?;
        self.note(
            b"WPR2: start, heap, ELF, FRTS\0",
            self.layout.wpr2_addr,
            self.layout.heap_addr,
            self.layout.elf_addr,
            self.layout.frts_addr,
        );
        let (radix3, boot, sig) = (self.radix3.addr(), self.boot.addr(), self.sig.addr());
        let (image_len, sig_len) = (self.image_len, self.sig_len);
        let (code, data, manifest) = (
            u64::from(self.boot_code),
            u64::from(self.boot_data),
            u64::from(self.boot_manifest),
        );
        if self.is_fmc_boot() {
            use nv_rs_core::gpu::gsp_boot::{
                calculate_wpr_heap_size, init_wpr_meta_gb10b, init_wpr_meta_gh100,
                wpr_params_for_profile, Gh100WprInputs,
            };
            let profile = self.boot_id.profile().ok_or(EOPNOTSUPP)?;
            let wp = wpr_params_for_profile(&profile, false);
            let heap_size = calculate_wpr_heap_size(
                self.layout.fb_size,
                0,
                wp.heap_min_mb,
                wp.heap_max_mb,
                wp.heap_max_mb,
                wp.heap_extra_bytes,
                0,
            );
            let inp = Gh100WprInputs {
                pmu_reserved_size: wp.pmu_reserved_size as u32,
                sysmem_addr_of_radix3_elf: radix3,
                size_of_radix3_elf: image_len,
                sysmem_addr_of_bootloader: boot,
                size_of_bootloader: boot_len,
                bootloader_code_offset: code,
                bootloader_data_offset: data,
                bootloader_manifest_offset: manifest,
                sysmem_addr_of_signature: sig,
                size_of_signature: sig_len,
                non_wpr_heap_size: wp.non_wpr_heap_size,
                gsp_fw_heap_size: heap_size,
                frts_size: wp.frts_size,
                vf_partition_count: 0,
                sysmem_addr_of_crash_report: 0,
                size_of_crash_report: 0,
                sriov_enabled: false,
            };
            self.wpr = if profile.boot42_impl == 0xb {
                init_wpr_meta_gb10b(&inp)
            } else {
                init_wpr_meta_gh100(&inp)
            };
        } else {
            let layout = &self.layout;
            layout.fill_wpr_meta(
                &mut self.wpr,
                radix3,
                image_len,
                boot,
                boot_len,
                code,
                data,
                manifest,
                sig,
                sig_len,
            );
        }
        let elem = unsafe { core::slice::from_raw_parts_mut(self.elem, fw::MAX_ELEMENT_BYTES) };
        let bytes = &mut elem[..256];
        fw::zero(bytes);
        self.wpr.write_le_bytes(bytes).ok_or(EINVAL)?;
        self.wpr_meta.alloc_into(&mut self.dma, GSP_PAGE)?;
        self.wpr_meta.write(&mut self.dma, 0, bytes)?;

        let t0 = now_ns();
        let meta_dma = self.wpr_meta.addr();
        // Opt-in pre-GSP Ada SM Speed-Select FP32-accumulate Tensor unlock (#173) on default ga10x_gsp=1 path.
        if unsafe { nv_rs_unlock_ada_tensor() } {
            let mut io = PciRegIo(self.pci);
            let st = nv_rs_core::gpu::ada_tensor_unlock::try_unlock_ada_tensor(&mut io);
            let tag = match st {
                nv_rs_core::gpu::ada_tensor_unlock::AdaUnlockStatus::Unlocked { .. } => 1u64,
                nv_rs_core::gpu::ada_tensor_unlock::AdaUnlockStatus::AlreadyUnlocked => 2,
                nv_rs_core::gpu::ada_tensor_unlock::AdaUnlockStatus::PlmLocked { .. } => 3,
                nv_rs_core::gpu::ada_tensor_unlock::AdaUnlockStatus::UnsupportedArch { .. } => 4,
                nv_rs_core::gpu::ada_tensor_unlock::AdaUnlockStatus::BusError => 5,
            };
            self.note(b"pre-GSP tensor speed-select (status)\0", tag, 0, 0, 0);
        }
        // Opt-in PCIe link-speed override (Gen1->Gen2/Gen3/Gen4 for CMP/legacy hosts, #168).
        let req_gen = unsafe { nv_rs_force_pcie_gen() };
        if let Some(target) = nv_rs_core::gpu::pcie_bif::PcieSpeed::from_raw(req_gen as u8) {
            if target >= nv_rs_core::gpu::pcie_bif::PcieSpeed::Gen2 {
                let mut io = PciRegIo(self.pci);
                let bif = nv_rs_core::gpu::pcie_bif::PcieBifState::new(
                    nv_rs_core::gpu::pcie_bif::PcieSpeed::Gen4,
                );
                if let Ok((before, after)) =
                    bif.force_link_speed_with_retrain(&mut io, target, target, sleep_us)
                {
                    self.note(
                        b"PCIe link speed override (before, target, after)\0",
                        before as u64,
                        target as u64,
                        after as u64,
                        0,
                    );
                }
            }
        }
        if self.is_fmc_boot() {
            // Hopper (GH100) & Blackwell (GB10x/GB20x): FMC BootROM handshake (`_nv041419rm` / `_nv041222rm`).
            let mut io = PciRegIo(self.pci);
            nv_rs_core::gpu::gsp_boot::reset_gsp_falcon_gh100(&mut io).map_err(|_| EIO)?;
            let args = nv_rs_core::gpu::gsp_boot::GspRiscvBootstrapArgs {
                class: nv_rs_core::gpu::gsp_boot::GspBootstrapClass::Gh100Blackwell,
                wpr_meta_dma: meta_dma,
                libos_args_dma: self.libos.addr(),
                bootloader_dma: boot,
                bootloader_code_offset: self.boot_code,
                bootloader_data_offset: self.boot_data,
                bootloader_manifest_offset: self.boot_manifest,
                os_version: 0,
                cc_scratch_val: 0,
            };
            nv_rs_core::gpu::gsp_boot::bootstrap_riscv_os_early(&mut io, &args).map_err(|_| EIO)?;
            let mut fmc_ok = false;
            let fmc_end = now_ns() + 5_000_000_000;
            loop {
                match nv_rs_core::gpu::gsp_boot::poll_gh100_bcr_boot_done(&mut io, meta_dma) {
                    Ok(true) => {
                        fmc_ok = true;
                        break;
                    }
                    Ok(false) => {}
                    Err(_) => {
                        self.dump(b"FMC boot error\0");
                        return Err(EIO);
                    }
                }
                if now_ns() > fmc_end {
                    break;
                }
                sleep_us(1000);
            }
            if !fmc_ok {
                self.dump(b"FMC boot timed out\0");
                return Err(ETIMEDOUT);
            }
            self.fwr(GSP, 0x040, self.libos.addr() as u32);
            self.fwr(GSP, 0x044, (self.libos.addr() >> 32) as u32);
            self.fwr(GSP, 0x080, 0);
        } else {
            self.run_ad10x_scrubber_if_needed()?;
            self.started_r620 = self.abi == GspAbiVersion::R620;
            self.fwsec_frts()?;
            self.reset_riscv().map_err(|e| {
                self.error(b"GSP reset into RISC-V\0", e as u64, 0, 0, 0);
                e
            })?;
            self.fwr(GSP, 0x040, self.libos.addr() as u32);
            self.fwr(GSP, 0x044, (self.libos.addr() >> 32) as u32);
            let (m0, m1) = self.run(0, SEC2, meta_dma as u32, Some((meta_dma >> 32) as u32))?;
            if m0 != 0 {
                self.error(
                    b"booter-load: mailbox (mbox0, mbox1)\0",
                    u64::from(m0),
                    u64::from(m1),
                    0,
                    0,
                );
                self.dump(b"booter-load failed\0");
                return Err(EIO);
            }
            self.fwr(GSP, 0x080, 0); // the bootloader's appVersion
            if self.frd(GSP, RV + 0x388) & 0x80 == 0 {
                self.dump(b"RISC-V not active after booter-load\0");
                return Err(EIO);
            }
        }
        if self.abi == GspAbiVersion::R620 {
            self.link_status_queue_620().inspect_err(|_| {
                self.dump(b"GSP status queue init failed\0");
                self.dump_boot_logs_620();
            })?;
            self.running = true;
            self.gmcapi_init().inspect_err(|_| {
                self.dump(b"GMCAPI GSP_INIT failed\0");
                self.note(
                    b"GSP queue pointers (command head, tail, status head, tail)\0",
                    u64::from(self.rd(RPC_CMD_HEAD)),
                    u64::from(self.rd(RPC_CMD_TAIL)),
                    u64::from(self.rd(RPC_MSG_HEAD)),
                    u64::from(self.rd(RPC_MSG_TAIL)),
                );
                self.dump_boot_logs_620();
            })?;
        } else {
            self.running = true;
            let seq = u32::MAX; // GSP_INIT_DONE is an event; it carries no sequence of ours
            let mut none = [0u8; 0];
            match self.wait(
                function::EVENT_GSP_INIT_DONE,
                seq,
                &mut none,
                INIT_DONE_TIMEOUT_MS,
            ) {
                Ok((res, _)) => {
                    self.note(
                        b"GSP-RM up: ms after booter-load, result\0",
                        (now_ns() - t0) / 1_000_000,
                        u64::from(res),
                        0,
                        0,
                    );
                    // GSP_INIT_DONE carries GSP-RM's init status: a failed init (e.g. NV_ERR_INVALID_STATE 0x40) answers
                    // no RPC afterwards, so the first one would only time out
                    if res != 0 {
                        self.running = false;
                        self.dump(b"GSP_INIT_DONE reported an error\0");
                        return Err(EIO);
                    }
                }
                Err(e) => {
                    self.running = false;
                    self.dump(b"no GSP_INIT_DONE\0");
                    return Err(e);
                }
            }
        }
        // the VBIOS copy is no longer needed (FWSEC-SB is built)
        if !self.vbios.is_null() {
            unsafe { nv_rs_clock_store_free(self.vbios.cast()) };
            self.vbios = ptr::null_mut();
        }
        Ok(())
    }
    #[inline(never)]
    fn dump(&self, when: &'static [u8]) {
        self.error(
            when,
            u64::from(self.rd(GSP + RV + 0x388)),
            u64::from(self.rd(GSP + RV + 0x400)),
            u64::from(self.rd(GSP + 0x040)),
            u64::from(self.rd(SEC2 + 0x040)),
        );
        self.error(
            b"  WPR2 lo, hi; FRTS error; 0x1180f8\0",
            u64::from(self.rd(0x1f_a824)),
            u64::from(self.rd(0x1f_a828)),
            u64::from(self.rd(0x1438)),
            u64::from(self.rd(0x11_80f8)),
        );
    }

    #[inline(never)]
    fn dump_boot_logs_620(&mut self) {
        let put = |index: usize| u64::from(self.logs[index].rd32(&self.dma, 0));
        self.note(b"LibOS log positions (init, RM, root, kernel)\0", put(0), put(2), put(5), put(7));
        self.note(
            b"GSP OOM report header (words 0-3)\0",
            u64::from(self.oom_report.rd32(&self.dma, 0)),
            u64::from(self.oom_report.rd32(&self.dma, 4)),
            u64::from(self.oom_report.rd32(&self.dma, 8)),
            u64::from(self.oom_report.rd32(&self.dma, 12)),
        );
        self.note(
            b"GSP RISC-V (PC, priv error status, info, address)\0",
            u64::from(self.rd(GSP + RV + 0x3ec)),
            u64::from(self.rd(GSP + RV + 0x500)),
            u64::from(self.rd(GSP + RV + 0x504)),
            u64::from(self.rd(GSP + RV + 0x508)),
        );
        self.dump_log_620(0, b"GSP LOGINIT (raw words)\0");
        self.dump_log_620(2, b"GSP LOGRM (raw words)\0");
        self.dump_log_620(7, b"GSP LOGKRNL (raw words)\0");
    }

    #[inline(never)]
    fn dump_log_620(&mut self, index: usize, label: &'static [u8]) {
        // These buffers have the 64 KiB LibOS layout: one put counter followed by
        // a ring of u64 values. Capture at most the last 96 words across wrap.
        let log = &self.logs[index];
        let mut head = [0u8; 8];
        if log.read(&mut self.dma, 0, &mut head).is_err() {
            return;
        }
        let put = u64::from_le_bytes(head);
        let capacity = fw::LIBOS_LOG_BYTES / 8 - 1;
        let start = put.saturating_sub(96);
        self.note(label, start, put, capacity, 0);
        let mut words = [0u64; 4];
        for i in start..put {
            let mut bytes = [0u8; 8];
            if log.read(&mut self.dma, (i % capacity + 1) * 8, &mut bytes).is_err() {
                return;
            }
            let slot = ((i - start) % 4) as usize;
            words[slot] = u64::from_le_bytes(bytes);
            if slot == 3 || i == put - 1 {
                self.note(label, words[0], words[1], words[2], words[3]);
                words = [0; 4];
            }
        }
    }

    // ---- unload ----

    /// GSP-RM unload, FWSEC-SB, Booter Unload; then both falcons are reset. Returns whether the falcons are known
    /// to be stopped (only then may the system memory they used be freed).
    #[inline(never)]
    fn unload(&mut self) -> bool {
        if self.abi == GspAbiVersion::R620 && !self.started_r620 {
            return true;
        }
        if self.rd(0) == u32::MAX {
            self.error(b"unload: BAR0 reads all-ones (device gone)\0", 0, 0, 0, 0);
            self.running = false;
            return true;
        }
        if self.running {
            let r = if self.abi == GspAbiVersion::R620 {
                self.suspend_620()
            } else {
                let un = [0u8; 8]; // bInPMTransition 0, bGc6Entering 0, newLevel 0
                let r = self.rpc(function::UNLOADING_GUEST_DRIVER, &un, &mut []);
                if poll_sleep(2_000_000, || self.frd(GSP, 0x040) == 0x8000_0000) {
                    Ok(())
                } else {
                    Err(r.err().unwrap_or(ETIMEDOUT))
                }
            };
            if let Err(error) = r {
                self.error(
                    b"unload: GSP did not report suspend (mailbox0, errno)\0",
                    u64::from(self.frd(GSP, 0x040)),
                    error as u64,
                    0,
                    0,
                );
            }
            self.running = false;
        }
        if !self.is_fmc_boot() && (self.rd(0x1f_a828) >> 4) != 0 && self.booter_unload.buf.live {
            let _ = self.flcn_reset(GSP);
            if self.fwsec_sb.buf.live {
                let r = self.run(2, GSP, 0, None);
                self.note(
                    b"fwsec-sb: result, status\0",
                    r.err().unwrap_or(0) as u64,
                    u64::from(self.rd(0x1400 + 0x15 * 4) & 0xffff),
                    0,
                    0,
                );
            }
            let r = self.run(1, SEC2, 0xff, Some(0xff)).and_then(|(mbox0, _)| {
                if mbox0 == 0 && self.rd(0x1f_a828) >> 4 == 0 {
                    Ok(())
                } else {
                    self.error(b"booter-unload did not clear WPR2 (mailbox0)\0", u64::from(mbox0), 0, 0, 0);
                    Err(EIO)
                }
            });
            self.note(
                b"booter-unload: result, WPR2 lo, hi\0",
                r.err().unwrap_or(0) as u64,
                u64::from(self.rd(0x1f_a824)),
                u64::from(self.rd(0x1f_a828)),
                0,
            );
        }
        if self.is_fmc_boot() {
            // Wait for GSP RISC-V core to halt/idle after UNLOADING_GUEST_DRIVER before resetting falcon.
            let _ = poll_sleep(500_000, || {
                self.frd(GSP, RV + 0x388) & 0x80 == 0 || self.frd(GSP, 0x040) == 0x8000_0000
            });
            let mut io = PciRegIo(self.pci);
            return nv_rs_core::gpu::gsp_boot::reset_gsp_falcon_gh100(&mut io).is_ok();
        }
        // the falcons must not touch system memory any more: both reset and their state checked
        let gsp = self.flcn_reset(GSP);
        let sec2 = self.flcn_reset(SEC2);
        if gsp.is_err() || sec2.is_err() {
            self.error(
                b"unload: falcon reset failed (GSP, SEC2): system memory kept\0",
                gsp.err().unwrap_or(0) as u64,
                sec2.err().unwrap_or(0) as u64,
                0,
                0,
            );
            return false;
        }
        true
    }

    #[inline(never)]
    fn suspend_620(&mut self) -> Result<(), i32> {
        self.send_gmcapi(gmcapi::CMD_GSP_SUSPEND, 0, &[0])?;
        let deadline = now_ns() + 2_000_000_000;
        while now_ns() < deadline {
            if self.frd(GSP, 0x040) & 0x8000_0000 != 0 {
                return Ok(());
            }
            if let Some(QueueMessage::Rpc(event)) = self.recv(1_000)? {
                self.event(&event)?;
            }
        }
        Err(ETIMEDOUT)
    }
    #[inline(never)]
    fn free_all(&mut self) {
        let dma = &mut self.dma;
        for hs in [
            &mut self.booter_load,
            &mut self.booter_unload,
            &mut self.fwsec_sb,
            &mut self.frts,
        ] {
            hs.buf.free(dma);
        }
        for b in [
            &mut self.boot,
            &mut self.sig,
            &mut self.radix3,
            &mut self.ucodes_radix3,
            &mut self.wpr_meta,
            &mut self.libos,
            &mut self.oom_report,
            &mut self.rm_state_monitor,
            &mut self.rmargs,
            &mut self.shm,
            &mut self.sysmem_flush,
        ] {
            b.free(dma);
        }
        for b in self.logs.iter_mut() {
            b.free(dma);
        }
        for b in self.image.iter_mut() {
            b.free(dma);
        }
        for b in self.ucodes.iter_mut() {
            b.free(dma);
        }
    }

    fn release_os(&mut self) {
        if !self.vbios.is_null() {
            unsafe { nv_rs_clock_store_free(self.vbios.cast()) };
            self.vbios = ptr::null_mut();
        }
        if !self.elem.is_null() {
            unsafe { nv_rs_clock_store_free(self.elem.cast()) };
            self.elem = ptr::null_mut();
        }
    }

    /// Ends GSP-RM and frees what can be freed: system memory only once the falcons are stopped (otherwise it is
    /// kept: a leak rather than a device writing into reused pages), then bus mastering and the DMA context.
    #[inline(never)]
    pub fn fini(&mut self) {
        let stopped = self.unload();
        if stopped {
            if self.bus_master {
                unsafe { nv_rs_pci_bus_master(self.pci, false) };
                self.bus_master = false;
            }
            // the falcons are stopped: point the flush registers away from the page before it is freed, so no stale
            // IOVA is left for a later flush (a fault under a translating IOMMU)
            if self.sysmem_flush.live && self.rd(0) != u32::MAX {
                self.wr(0x10_0c10, 0);
                self.wr(0x10_0c40, 0);
            }
            self.free_all();
            if self.dma_open && self.dma.close_in_place().is_ok() {
                self.dma_open = false;
            }
        }
        self.release_os();
    }
}

/// Boots GSP-RM on the GA102 at `pci`. On failure everything is undone (as far as the hardware allows).
pub(crate) fn boot(pci: *mut c_void) -> Result<Heap<Ga10xGsp>, i32> {
    // Safety: every field of Ga10xGsp is valid all-zero (integers, bools, raw pointers, `LinuxDma` = no context).
    let mut h = unsafe { Heap::<Ga10xGsp>::zeroed() }.ok_or(ENOMEM)?;
    let g = h.get();
    Ga10xGsp::new_into(g, pci);
    // GA10x addresses 47 bits. nvdriver's probe holds the device at 32 bits for its lifetime: widen the streaming
    // mask first, or the system memory of every client (mapped per page with the DMA API) would be bounced through
    // swiotlb. The coherent mask stays at the probe's width, so our own buffers come from below 4 GiB (a 47-bit context
    // is refused while the probe's 32-bit lease holds: the 32-bit one is taken then).
    let widen = unsafe { nv_rs_pci_widen_dma(pci, 47) };
    if widen != 0 {
        error(
            pci,
            b"DMA mask not widened to 47 bits (error): staying at the probe's\0",
            widen as u64,
            0,
            0,
            0,
        );
    }
    let dma = match unsafe { LinuxDma::from_owned_pci(pci, 47) } {
        Ok(d) => Ok(d),
        Err(e) if e.0 == EBUSY => unsafe { LinuxDma::from_owned_pci(pci, 32) },
        Err(e) => Err(e),
    };
    g.dma = dma.map_err(|e| {
        error(pci, b"DMA context\0", e.0 as u64, 0, 0, 0);
        e.0
    })?;
    g.dma_open = true;
    unsafe { nv_rs_pci_bus_master(pci, true) };
    g.bus_master = true;
    let r = g.init().and_then(|()| g.boot());
    if let Err(e) = r {
        error(pci, b"boot failed\0", e as u64, 0, 0, 0);
        g.fini();
        if g.dma_open {
            // system memory kept on purpose (the falcons were not confirmed stopped): leak the state
            let _ = h.into_raw();
        }
        return Err(e);
    }
    Ok(h)
}
