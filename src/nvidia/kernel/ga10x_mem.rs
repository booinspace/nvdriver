//! GA10x kernel-side memory for a GPU run by GSP-RM 580.178.04.
//!
//! With GSP-RM, NVIDIA's kernel side keeps client video memory, page tables and CPU mappings; GSP-RM keeps the
//! engines. This is that memory side (NVIDIA: `gpu_gspclient.c`, `kern_bus_gm107.c`, `kern_gmmu_tu102.c`; nouveau
//! `r535_bar_bar1_init`, `r535_mmu_vaspace_new`):
//!  - facts from `GET_GSP_STATIC_INFO`: the FB regions, GSP-RM's BAR1 / BAR2 root page directories, its internal
//!    client / device / subdevice, the GPU UUID, the engines exposed;
//!  - video memory reached through the BAR0 window (`NV_PBUS_BAR0_WINDOW` 0x1700, 1 MiB at BAR0 0x700000;
//!    `kbusSetBAR0WindowVidOffset_GM107` is still the GA102 path);
//!  - an allocator for kernel-side objects at the top of the client heap (page tables, instance blocks, context
//!    buffers): 4 KiB pages, first fit in a bitmap, returned with their objects;
//!  - the BAR1 window: video memory 1:1 under GSP-RM's BAR1 root, 2 MiB pages (MMU format version 2: PDE =
//!    address >> 4 | aperture << 1, a 2 MiB PTE in the low half of a 16-byte PDE0 entry = address >> 4 | valid);
//!  - TLB invalidates through `NV_VIRTUAL_FUNCTION_PRIV_MMU_INVALIDATE` (`kgmmuCommitTlbInvalidate_TU102`);
//!  - VA spaces whose page tables the kernel side owns, with GSP-RM's server-reserved range.
//!
//! Callers hold the RM API node's lock, or are the boot before the GPU is published.
use core::ffi::c_void;

use crate::ga10x_gsp::{Bytes, Regs, EINVAL, EIO, ENOMEM, ENOSPC, ETIMEDOUT};
use nv_rs_core::gpu::ga10x_gsp as fw;

unsafe extern "C" {
    fn nv_rs_ga10x_bar0_fill32(pci: *mut c_void, offset: u64, value: u32, count: u32) -> i32;
    fn nv_rs_pci_bar1_map(pci: *mut c_void, offset: u64, bytes: u64) -> i32;
    fn nv_rs_pci_bar1_unmap(pci: *mut c_void);
    fn nv_rs_pci_bar1_read32(pci: *mut c_void, offset: u64, value: *mut u32) -> i32;
    fn nv_rs_pci_bar1_write32(pci: *mut c_void, offset: u64, value: u32) -> i32;
}

const PBUS_BAR0_WINDOW: u32 = 0x1700;
const PRAMIN: u32 = 0x70_0000;
const VF_MMU_INVALIDATE_PDB: u32 = 0xb8_0000 + 0x30a0;
const VF_MMU_INVALIDATE_UPDB: u32 = 0xb8_0000 + 0x30a4;
const VF_MMU_INVALIDATE: u32 = 0xb8_0000 + 0x30b0;

/// Kernel-side video memory: 512 MiB at the top of the client heap.
pub(crate) const INTERNAL_BYTES: u64 = 512 << 20;
const INTERNAL_PAGES: usize = (INTERNAL_BYTES >> 12) as usize;

/// `SPLIT_VAS_SERVER_RM_MANAGED_VA_START` / `_SIZE`: GSP-RM's range in a kernel-managed VA space.
pub(crate) use nv_rs_core::rmapi::vaspace::{
    GSP_SERVER_VA_BYTES as SPLIT_VAS_SIZE, GSP_SERVER_VA_START as SPLIT_VAS_START,
};

/// MMU v2 PDE to video memory: address 53:8 = pa >> 12 (pa >> 4), aperture 2:1 = 1.
pub(crate) const fn pde_vid(pa: u64) -> u64 {
    (pa >> 4) | 0x2
}

/// MMU v2 PTE to video memory: valid, aperture 0, kind 0 (pitch).
pub(crate) const fn pte_vid(pa: u64) -> u64 {
    (pa >> 4) | 0x1
}

/// The memory side of one GA10x GPU. Valid all-zero.
pub(crate) struct Ga10xMem {
    pub regs: Regs,
    pub info: fw::StaticInfo,
    pub bar1_phys: u64,
    pub bar1_size: u64,
    /// User video memory nvdriver's allocator hands out: [heap_base, client_last].
    pub client_last: u64,
    pub int_floor: u64,
    pub int_top: u64,
    map: *mut u64,
    pub int_used: u64,
    pub int_peak: u64,
    /// VRAM [0, bar1_mapped) is at BAR1 [0, bar1_mapped).
    pub bar1_mapped: u64,
}

impl Ga10xMem {
    #[inline(never)]
    pub fn init(
        &mut self,
        pci: *mut c_void,
        info: fw::StaticInfo,
        bar1_phys: u64,
        bar1_size: u64,
    ) -> Result<(), i32> {
        self.regs = Regs(pci);
        self.info = info;
        self.bar1_phys = bar1_phys;
        self.bar1_size = bar1_size;
        let heap = info.heap_limit - info.heap_base + 1;
        if heap < 2 * INTERNAL_BYTES {
            return Err(ENOSPC);
        }
        self.int_top = (info.heap_limit + 1) & !0x1f_ffff;
        self.int_floor = self.int_top - INTERNAL_BYTES;
        self.client_last = self.int_floor - 1;
        let p = crate::ga10x_gsp::alloc_zeroed(INTERNAL_PAGES / 8).cast::<u64>();
        if p.is_null() {
            return Err(ENOMEM);
        }
        self.map = p;
        Ok(())
    }

    pub fn fini(&mut self) {
        if !self.map.is_null() {
            crate::ga10x_gsp::free(self.map.cast());
            self.map = core::ptr::null_mut();
        }
    }

    // ---- video memory through the BAR0 window ----

    /// Points the 1 MiB window at `fb` (64 KiB steps); returns the BAR0 offset of `fb`.
    fn window(&self, fb: u64) -> u32 {
        let want = (fb >> 16) as u32; // TARGET (25:24) 0: video memory
        if self.regs.rd(PBUS_BAR0_WINDOW) != want {
            self.regs.wr(PBUS_BAR0_WINDOW, want);
            let _ = self.regs.rd(PBUS_BAR0_WINDOW);
        }
        PRAMIN + (fb & 0xffff) as u32
    }

    pub fn rd32(&self, fb: u64) -> u32 {
        let a = self.window(fb);
        self.regs.rd(a)
    }

    pub fn wr32(&self, fb: u64, v: u32) {
        let a = self.window(fb);
        self.regs.wr(a, v);
    }

    pub fn rd64(&self, fb: u64) -> u64 {
        let a = self.window(fb);
        u64::from(self.regs.rd(a)) | u64::from(self.regs.rd(a + 4)) << 32
    }

    pub fn wr64(&self, fb: u64, v: u64) {
        let a = self.window(fb);
        self.regs.wr(a, v as u32);
        self.regs.wr(a + 4, (v >> 32) as u32);
    }

    /// `bytes` (4-byte multiple) of `v` from `fb`.
    #[inline(never)]
    pub fn fill(&self, mut fb: u64, v: u32, mut bytes: u64) -> Result<(), i32> {
        while bytes > 0 {
            let a = self.window(fb);
            let n = bytes.min(0x10_0000 - (fb & 0xffff));
            let rc =
                unsafe { nv_rs_ga10x_bar0_fill32(self.regs.0, u64::from(a), v, (n / 4) as u32) };
            if rc != 0 {
                return Err(rc);
            }
            fb += n;
            bytes -= n;
        }
        Ok(())
    }

    // ---- kernel-side video memory: 4 KiB pages, first fit ----

    fn bit(&self, i: usize) -> bool {
        unsafe { *self.map.add(i / 64) >> (i % 64) & 1 != 0 }
    }

    fn set_bits(&mut self, start: usize, n: usize, on: bool) {
        for i in start..start + n {
            let w = unsafe { &mut *self.map.add(i / 64) };
            if on {
                *w |= 1 << (i % 64);
            } else {
                *w &= !(1 << (i % 64));
            }
        }
    }

    /// `size` bytes at an address aligned to `align` (a power of two), zeroed; `None` when the area is full.
    #[inline(never)]
    pub fn alloc(&mut self, size: u64, align: u64) -> Option<u64> {
        if self.map.is_null() || size == 0 {
            return None;
        }
        let n = (fw::align_up(size, 0x1000) >> 12) as usize;
        let step = (align.max(0x1000).next_power_of_two() >> 12) as usize;
        // the first page index whose address is aligned
        let floor_page = (self.int_floor >> 12) as usize;
        let r = (step - floor_page % step) % step;
        let mut i = r;
        while i + n <= INTERNAL_PAGES {
            match (i..i + n).find(|&k| self.bit(k)) {
                None => {
                    self.set_bits(i, n, true);
                    self.int_used += (n as u64) << 12;
                    self.int_peak = self.int_peak.max(self.int_used);
                    let pa = self.int_floor + ((i as u64) << 12);
                    if self.fill(pa, 0, (n as u64) << 12).is_err() {
                        self.free(pa, size);
                        return None;
                    }
                    return Some(pa);
                }
                Some(used) => {
                    // the first aligned index past the used page
                    let next = used + 1;
                    i = next + (r + step - next % step) % step;
                }
            }
        }
        crate::ga10x_gsp::error(
            self.regs.0,
            b"kernel-side video memory full (in use, wanted)\0",
            self.int_used,
            size,
            0,
            0,
        );
        None
    }

    /// Returns pages to the area; a range outside it or with free pages in it is refused (logged).
    #[inline(never)]
    pub fn free(&mut self, pa: u64, size: u64) {
        if pa == 0 || size == 0 || self.map.is_null() {
            return;
        }
        let size = fw::align_up(size, 0x1000);
        if pa < self.int_floor || pa + size > self.int_top || pa & 0xfff != 0 {
            crate::ga10x_gsp::error(
                self.regs.0,
                b"kernel-side free outside the area (pa, size)\0",
                pa,
                size,
                0,
                0,
            );
            return;
        }
        let start = ((pa - self.int_floor) >> 12) as usize;
        let n = (size >> 12) as usize;
        if (start..start + n).any(|k| !self.bit(k)) {
            crate::ga10x_gsp::error(
                self.regs.0,
                b"kernel-side free of pages not allocated (pa, size)\0",
                pa,
                size,
                0,
                0,
            );
            return;
        }
        self.set_bits(start, n, false);
        self.int_used -= size;
    }

    // ---- TLB ----

    fn invalidate_wait(&self) -> Result<(), i32> {
        if crate::ga10x_gsp::poll_busy(200_000, || self.regs.rd(VF_MMU_INVALIDATE) & (1 << 31) == 0)
        {
            Ok(())
        } else {
            Err(ETIMEDOUT)
        }
    }

    /// TLB invalidate of `pdb` (0 = every PDB).
    #[inline(never)]
    pub fn tlb_invalidate(&self, pdb: u64) -> Result<(), i32> {
        let mut v = (1u32 << 31) | 1; // TRIGGER, ALL_VA
        self.invalidate_wait()?;
        if pdb != 0 {
            // PDB ADDR 31:4 = address >> 12, aperture 1:1 = video memory; upper bits 19:0
            self.regs
                .wr(VF_MMU_INVALIDATE_PDB, ((pdb >> 12) as u32) << 4);
            self.regs
                .wr(VF_MMU_INVALIDATE_UPDB, ((pdb >> 40) as u32) & 0xf_ffff);
        } else {
            v |= 1 << 1; // ALL_PDB
        }
        self.regs.wr(VF_MMU_INVALIDATE, v);
        self.invalidate_wait()
    }

    // ---- BAR1 ----

    /// Maps video memory 1:1 into BAR1 under GSP-RM's BAR1 root (2 MiB pages), then checks a word both ways. The
    /// extent is published (`bar1_mapped`) only once the invalidate and the check succeeded; on any failure the
    /// tables go back.
    #[inline(never)]
    pub fn bar1_identity(&mut self) -> Result<(), i32> {
        let len = self
            .bar1_size
            .min(fw::align_up(self.info.fb_length, 512 << 20));
        let n_pd0 = (len >> 29) as usize; // one PD0 (256 x 2 MiB) per 512 MiB
        if n_pd0 == 0 || len > (512 << 30) {
            return Err(EINVAL);
        }
        let root = self.info.bar1_pde;
        let old = self.rd64(root);
        let pd2 = self.alloc(0x1000, 0x1000);
        let pd1 = self.alloc(0x1000, 0x1000);
        let pd0 = self.alloc((n_pd0 as u64) << 12, 0x1000);
        let (Some(pd2), Some(pd1), Some(pd0)) = (pd2, pd1, pd0) else {
            for p in [pd2, pd1].into_iter().flatten() {
                self.free(p, 0x1000);
            }
            if let Some(p) = pd0 {
                self.free(p, (n_pd0 as u64) << 12);
            }
            return Err(ENOMEM);
        };
        let mut va = 0u64;
        while va < len {
            self.wr64(pd0 + (va >> 21) * 16, pte_vid(va));
            va += 2 << 20;
        }
        for i in 0..n_pd0 as u64 {
            self.wr64(pd1 + 8 * i, pde_vid(pd0 + (i << 12)));
        }
        self.wr64(pd2, pde_vid(pd1));
        self.wr64(root, pde_vid(pd2));
        let _ = self.rd32(root);
        let r = self.tlb_invalidate(0).and_then(|()| self.bar1_check());
        if let Err(e) = r {
            self.wr64(root, old);
            let _ = self.tlb_invalidate(0);
            self.free(pd0, (n_pd0 as u64) << 12);
            self.free(pd1, 0x1000);
            self.free(pd2, 0x1000);
            crate::ga10x_gsp::error(
                self.regs.0,
                b"BAR1 window: check failed, taken back (error)\0",
                e as u64,
                0,
                0,
                0,
            );
            return Err(e);
        }
        self.bar1_mapped = len;
        crate::ga10x_gsp::note(
            self.regs.0,
            b"BAR1 window: VRAM 1:1 (bytes, PD2, PD1, PD0)\0",
            len,
            pd2,
            pd1,
            pd0,
        );
        Ok(())
    }

    /// A word written through the BAR0 window reads back through BAR1, and the other way round.
    #[inline(never)]
    fn bar1_check(&self) -> Result<(), i32> {
        let va = self.info.heap_base + 0x1000;
        let pci = self.regs.0;
        if unsafe { nv_rs_pci_bar1_map(pci, va, 0x1000) } != 0 {
            return Err(EIO);
        }
        self.wr32(va, 0x6a10_2b1a);
        let (mut got, mut flush) = (0u32, 0u32);
        unsafe {
            nv_rs_pci_bar1_read32(pci, 0, &mut got);
            nv_rs_pci_bar1_write32(pci, 4, 0x51de_0ba1);
            nv_rs_pci_bar1_read32(pci, 4, &mut flush);
            nv_rs_pci_bar1_unmap(pci);
        }
        let back = self.rd32(va + 4);
        self.wr32(va, 0);
        self.wr32(va + 4, 0);
        crate::ga10x_gsp::note(
            pci,
            b"BAR1 check: window->BAR1, BAR1->window (want 6a102b1a, 51de0ba1)\0",
            u64::from(got),
            u64::from(back),
            0,
            0,
        );
        if got == 0x6a10_2b1a && back == 0x51de_0ba1 {
            Ok(())
        } else {
            Err(EIO)
        }
    }

    // ---- VA spaces the kernel side manages ----

    /// The page directories of a new kernel-managed VA space down to the PD0 that covers GSP-RM's reserved range,
    /// and `NV90F1_CTRL_VASPACE_COPY_SERVER_RESERVED_PDES_PARAMS` (0xb8 bytes) for them: levels PD3 0x20 bytes
    /// (shift 47), PD2 / PD1 / PD0 0x1000 bytes (38 / 29 / 21), video memory, 2 MiB pages, as NVIDIA's kernel side
    /// sent them on this card. `pd[0]` is the root.
    #[inline(never)]
    pub fn vas_server_pdes(&mut self, params: &mut [u8], pd: &mut [u64; 4]) -> Result<(), i32> {
        const SHIFT: [u32; 4] = [47, 38, 29, 21];
        const SIZE: [u64; 4] = [0x20, 0x1000, 0x1000, 0x1000];
        let va = SPLIT_VAS_START;
        if params.len() < 0xb8 {
            return Err(EINVAL);
        }
        for i in 0..4 {
            match self.alloc(0x1000, 0x1000) {
                Some(p) => pd[i] = p,
                None => {
                    for &p in pd[..i].iter() {
                        self.free(p, 0x1000);
                    }
                    return Err(ENOMEM);
                }
            }
        }
        // PD3[48:47] -> PD2, PD2[46:38] -> PD1, PD1[37:29] -> PD0 (PD0's entries are GSP-RM's)
        for i in 0..3 {
            let index = (va >> SHIFT[i]) & if i == 0 { 0x3 } else { 0x1ff };
            self.wr64(pd[i] + 8 * index, pde_vid(pd[i + 1]));
        }
        fw::zero(&mut params[..0xb8]);
        let w = |p: &mut [u8], o: usize, v: u64| fw::wr64(p, o, v).map_err(|_| EINVAL);
        w(params, 0x08, 0x20_0000)?;
        w(params, 0x10, va)?;
        w(params, 0x18, va + SPLIT_VAS_SIZE - 1)?;
        fw::wr32(params, 0x20, 4).map_err(|_| EINVAL)?;
        for i in 0..4 {
            let l = 0x28 + 24 * i;
            w(params, l, pd[i])?;
            w(params, l + 8, SIZE[i])?;
            fw::wr32(params, l + 16, 1).map_err(|_| EINVAL)?;
            fw::wr32(params, l + 20, SHIFT[i]).map_err(|_| EINVAL)?;
        }
        Ok(())
    }

    /// The child table an MMU v2 directory entry points to, made (zeroed, from the kernel-side area) when absent.
    #[inline(never)]
    fn pde_child(&mut self, table: u64, off: u64) -> Option<u64> {
        let e = self.rd64(table + off);
        if (e >> 1) & 3 != 0 {
            return Some(((e >> 8) & ((1 << 46) - 1)) << 12);
        }
        let child = self.alloc(0x1000, 0x1000)?;
        self.wr64(table + off, pde_vid(child));
        Some(child)
    }

    /// Maps one 4 KiB page at `va` in the kernel-managed space with root `root` (PD3): PD3 (4 x 8 B, VA 48:47), PD2
    /// (512 x 8 B, 46:38), PD1 (512 x 8 B, 37:29), PD0 (256 x 16 B, 28:21; the small-page table in the upper 8
    /// bytes), PT (512 x 8 B, 20:12). `sys`: coherent system memory.
    #[inline(never)]
    pub fn map4k(&mut self, root: u64, va: u64, pa: u64, sys: bool) -> Result<(), i32> {
        let bits = if sys { (2 << 1) | (1 << 3) } else { 0 };
        self.write_pte(root, va, (pa >> 4) | 1 | bits, false, false)
    }

    /// MAIN and PM graphics context state uses a privileged video-memory PTE
    /// (MEMDESC_FLAGS_GPU_PRIVILEGED, NV_MMU_VER2_PTE_PRIVILEGE).
    pub fn map_gr_state(&mut self, root: u64, va: u64, pa: u64) -> Result<(), i32> {
        self.write_pte(root, va, pte_vid(pa) | (1 << 5), false, false)
    }

    /// Install a userspace mapping only into an unused PTE.
    #[inline(never)]
    pub fn map_client_page(
        &mut self, root: u64, va: u64, pa: u64, system: bool, kind: u8, big: bool,
    ) -> Result<(), i32> {
        let bits = if system { (2 << 1) | (1 << 3) } else { 0 };
        let pte = (pa >> 4) | 1 | bits | (u64::from(kind) << 56);
        self.write_pte(root, va, pte, true, big)
    }

    #[inline(never)]
    fn write_pte(&mut self, root: u64, va: u64, pte: u64, vacant: bool, big: bool) -> Result<(), i32> {
        let pd2 = self.pde_child(root, ((va >> 47) & 3) * 8).ok_or(ENOMEM)?;
        let pd1 = self
            .pde_child(pd2, ((va >> 38) & 0x1ff) * 8)
            .ok_or(ENOMEM)?;
        let pd0 = self
            .pde_child(pd1, ((va >> 29) & 0x1ff) * 8)
            .ok_or(ENOMEM)?;
        let directory_entry = ((va >> 21) & 0xff) * 16;
        if self.rd64(pd0 + directory_entry) & 1 != 0 {
            return Err(EINVAL); // This PDE already holds a 2 MiB leaf.
        }
        let pt = self.pde_child(pd0, directory_entry + pde_half(big)).ok_or(ENOMEM)?;
        let address = pt + pte_offset(va, big);
        if vacant && self.rd64(address) != 0 {
            return Err(EINVAL);
        }
        self.wr64(address, pte);
        Ok(())
    }

    /// Clear one 4 KiB mapping without allocating intermediate tables.
    pub fn unmap4k(&self, root: u64, va: u64) {
        self.unmap_client_page(root, va, false);
    }

    pub fn unmap_client_page(&self, root: u64, va: u64, big: bool) {
        let mut table = root;
        for off in [
            ((va >> 47) & 3) * 8,
            ((va >> 38) & 0x1ff) * 8,
            ((va >> 29) & 0x1ff) * 8,
            ((va >> 21) & 0xff) * 16 + pde_half(big),
        ] {
            if table < self.int_floor || table >= self.int_top {
                return;
            }
            let pde = self.rd64(table + off);
            if pde & 7 != 2 {
                return;
            }
            table = ((pde >> 8) & ((1 << 46) - 1)) << 12;
        }
        if table >= self.int_floor && table < self.int_top {
            self.wr64(table + pte_offset(va, big), 0);
        }
    }

    /// `GspStaticConfigInfo.engineCaps` by `NV2080_ENGINE_TYPE` (on an RTX 3090: GR0 1, COPY0..4 9..0xd, NVDEC0
    /// 0x13, NVENC0 0x1b, SW 0x22, SEC2 0x26, OFA 0x33). NVIDIA's kernel side exposes all but SEC2 and COPY4 (its
    /// GET_ENGINES_V2 and CE_GET_ALL_CAPS answers on this card; CE4 work faults with RC 71 when a client uses it).
    pub fn engine_exposed(&self, t: u32) -> bool {
        if t == 0x26 || t == 0xd || t >= 96 {
            return false;
        }
        self.info.engine_caps[(t / 32) as usize] & (1 << (t % 32)) != 0
    }
}

// MMU v2 uses the lower half of the dual PDE for 64 KiB leaves and
// the upper half for 4 KiB leaves. Both cover the same 2 MiB VA span.
const fn pde_half(big: bool) -> u64 {
    if big { 0 } else { 8 }
}

const fn pte_offset(va: u64, big: bool) -> u64 {
    let shift = if big { 16 } else { 12 };
    ((va & 0x1f_ffff) >> shift) * 8
}

/// A heap buffer for one GSP-RM parameter block (kept off the stack).
pub(crate) fn params(len: usize) -> Result<Bytes, i32> {
    Bytes::zeroed(len.max(16))
}
