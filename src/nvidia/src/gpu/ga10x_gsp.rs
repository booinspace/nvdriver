//! GA10x (Ampere GA102..GA107) GSP-RM 580.178.04 on real hardware: the parts that need no hardware.
//!
//! The live boot (`kernel/ga10x_gsp.rs`) runs FWSEC-FRTS from the VBIOS on the GSP falcon, Booter Load on SEC2, the
//! RISC-V bootloader and GSP-RM, then talks to GSP-RM through the shared-memory message queues. Everything here is
//! pure: locating FWSEC in the VBIOS, the FWSEC / Booter heavy-secure ucode layouts and their signature choice, the
//! FWSEC DMEM-mapper patch, the FB / WPR2 layout, the LibOS arguments, the queue headers and the RPC element framing,
//! the boot RPC payloads and the `GspStaticConfigInfo` fields the kernel side uses. Every read of firmware, VBIOS or
//! GSP-RM data is bounds-checked and fails with an [`Error`] instead of reading past the buffer.
//!
//! Sources, all MIT: nouveau (Linux 7.0 `drivers/gpu/drm/nouveau/nvkm`: `subdev/gsp/{fwsec,tu102,ga102}.c`,
//! `subdev/gsp/rm/r535/{gsp,rpc}.c`, `falcon/{fw,ga102}.c`, `subdev/bios/{base,bit,pmu}.c`), and the structure layouts
//! of NVIDIA's open-gpu-kernel-modules at tag 580.178.04 (`gsp_fw_wpr_meta.h`, `libos_init_args.h`,
//! `gsp_init_args.h`, `msgq_priv.h`, `message_queue_priv.h`, `gsp_static_config.h`, `rmRiscvUcode.h`,
//! `g_rpc-structures.h`, `nvfw/hs.h`). The sequence was checked call by call against NVIDIA's open 580.178.04 kernel
//! modules on an RTX 3090.

use super::gsp_rpc::{
    GspAbiVersion, RpcHeader as RpcHeaderV2, MCTP_MAGIC, MSG_ELEM_HDR_620_NO_ENC, NVDM_TYPE_RM_RPC,
};
use crate::gpu::gsp_boot::GspFwWprMeta;

/// Why a firmware image, the VBIOS or a GSP-RM message was refused.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    /// A record or range reaches past the buffer.
    Truncated,
    /// A signature or magic value is wrong.
    BadMagic,
    /// A version or layout this code does not know.
    Unsupported,
    /// A table entry that must exist is missing.
    NotFound,
    /// Values that do not fit together (sizes, alignments, overlapping regions).
    BadLayout,
}

pub type Result<T> = core::result::Result<T, Error>;

pub const GSP_PAGE: u64 = 0x1000;

// ---- bounds-checked little-endian access ----

pub fn rd8(b: &[u8], off: usize) -> Result<u8> {
    b.get(off).copied().ok_or(Error::Truncated)
}

pub fn rd16(b: &[u8], off: usize) -> Result<u16> {
    let end = off.checked_add(2).ok_or(Error::Truncated)?;
    let s = b.get(off..end).ok_or(Error::Truncated)?;
    Ok(u16::from_le_bytes([s[0], s[1]]))
}

pub fn rd32(b: &[u8], off: usize) -> Result<u32> {
    let end = off.checked_add(4).ok_or(Error::Truncated)?;
    let s = b.get(off..end).ok_or(Error::Truncated)?;
    Ok(u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
}

pub fn rd64(b: &[u8], off: usize) -> Result<u64> {
    Ok(u64::from(rd32(b, off)?)
        | u64::from(rd32(b, off.checked_add(4).ok_or(Error::Truncated)?)?) << 32)
}

pub fn wr8(b: &mut [u8], off: usize, v: u8) -> Result<()> {
    *b.get_mut(off).ok_or(Error::Truncated)? = v;
    Ok(())
}

pub fn wr16(b: &mut [u8], off: usize, v: u16) -> Result<()> {
    let end = off.checked_add(2).ok_or(Error::Truncated)?;
    let s = b.get_mut(off..end).ok_or(Error::Truncated)?;
    let v = v.to_le_bytes();
    s[0] = v[0];
    s[1] = v[1];
    Ok(())
}

pub fn wr32(b: &mut [u8], off: usize, v: u32) -> Result<()> {
    let end = off.checked_add(4).ok_or(Error::Truncated)?;
    let s = b.get_mut(off..end).ok_or(Error::Truncated)?;
    let v = v.to_le_bytes();
    s[0] = v[0];
    s[1] = v[1];
    s[2] = v[2];
    s[3] = v[3];
    Ok(())
}

pub fn wr64(b: &mut [u8], off: usize, v: u64) -> Result<()> {
    wr32(b, off, v as u32)?;
    wr32(
        b,
        off.checked_add(4).ok_or(Error::Truncated)?,
        (v >> 32) as u32,
    )
}

/// `b[off..off + len]`, or [`Error::Truncated`].
pub fn span(b: &[u8], off: usize, len: usize) -> Result<&[u8]> {
    b.get(off..off.checked_add(len).ok_or(Error::Truncated)?)
        .ok_or(Error::Truncated)
}

pub fn span_mut(b: &mut [u8], off: usize, len: usize) -> Result<&mut [u8]> {
    b.get_mut(off..off.checked_add(len).ok_or(Error::Truncated)?)
        .ok_or(Error::Truncated)
}

/// Byte loops instead of `copy_from_slice` / `fill` with run-time lengths: those lower to `memcpy` / `memset` calls,
/// which the kernel-module gate refuses.
pub fn copy(dst: &mut [u8], src: &[u8]) {
    for (d, s) in dst.iter_mut().zip(src.iter()) {
        *d = core::hint::black_box(*s);
    }
}

pub fn zero(dst: &mut [u8]) {
    for d in dst.iter_mut() {
        *d = core::hint::black_box(0);
    }
}

pub const fn align_up(v: u64, a: u64) -> u64 {
    (v + a - 1) & !(a - 1)
}

pub const fn align_down(v: u64, a: u64) -> u64 {
    v & !(a - 1)
}

/// Main GR context buffer size matching 580.178.04 `kgraphicsGetMainCtxBufferSize_IMPL`
/// (`bIncludeSubctxHeader = true`): when per-subcontext headers are supported (`0x20800a48`),
/// round `gr_size[0]` (`0x20800a32`) up to 4 KiB and append `max_subctx * 4 KiB`
/// (`0x20800a2a` offset `0x164`, `NV2080_CTRL_GR_INFO_INDEX_MAX_SUBCTX_COUNT`).
pub const fn main_ctx_buffer_size(base_size: u32, max_subctx: u32, per_subctx_header: bool) -> u64 {
    let base = base_size as u64;
    if per_subctx_header {
        align_up(base, GSP_PAGE) + ((max_subctx as u64) << 12)
    } else {
        base
    }
}

// ---- VBIOS: where FWSEC is ----

/// The FWSEC descriptor's place in the VBIOS read through the PROM window (nouveau `nvbios` + `nvkm_gsp_fwsec`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct VbiosFwsec {
    /// Size of PCI image 0; addresses past it are in the expansion image (type 0xe0).
    pub image0_size: u32,
    /// Offset of the first type-0xe0 image in the ROM, 0 = none.
    pub imaged_addr: u32,
    /// Offset of `FALCON_UCODE_DESC_V3` of FWSEC (application 0x85 of the falcon ucode table), raw ROM offset.
    pub desc: u32,
}

impl VbiosFwsec {
    /// A VBIOS address as the BIT tables give it, as a ROM offset (nouveau `nvbios_addr`).
    pub fn translate(&self, a: u32) -> u32 {
        if a >= self.image0_size && self.imaged_addr != 0 {
            (a - self.image0_size).saturating_add(self.imaged_addr)
        } else {
            a
        }
    }

    fn rd8(&self, rom: &[u8], a: u32) -> Result<u8> {
        rd8(rom, self.translate(a) as usize)
    }

    fn rd16(&self, rom: &[u8], a: u32) -> Result<u16> {
        Ok(u16::from(self.rd8(rom, a)?) | u16::from(self.rd8(rom, a.wrapping_add(1))?) << 8)
    }

    fn rd32(&self, rom: &[u8], a: u32) -> Result<u32> {
        Ok(u32::from(self.rd16(rom, a)?) | u32::from(self.rd16(rom, a.wrapping_add(2))?) << 16)
    }
}

const ROM_SIG: u16 = 0xaa55;
const NPDE: u32 = 0x4544_504e;
const FALCON_APP_FWSEC: u8 = 0x85;

/// Walks the PCI images, finds the BIT table, its falcon-ucode table (`'p'` version 2) and FWSEC's descriptor in
/// it. A truncated image record ends the image walk; the BIT entries and the falcon table entries are each checked
/// to fit before they are read.
pub fn find_fwsec(rom: &[u8]) -> Result<VbiosFwsec> {
    if rd16(rom, 0)? != ROM_SIG {
        return Err(Error::BadMagic);
    }
    let mut v = VbiosFwsec::default();
    let mut b = 0usize;
    for i in 0..16 {
        let Ok(sig) = rd16(rom, b) else { break };
        if sig != 0xaa55 && sig != 0xbb77 && sig != 0x4e56 {
            break;
        }
        let image = (|| -> Result<(u32, u8, bool)> {
            let p = b
                .checked_add(usize::from(rd16(rom, b + 0x18)?))
                .ok_or(Error::Truncated)?;
            let mut size = u32::from(rd16(rom, p + 0x10)?) * 512;
            let kind = rd8(rom, p + 0x14)?;
            let mut last = rd8(rom, p + 0x15)? & 0x80 != 0;
            let n = (p + usize::from(rd16(rom, p + 0xa)?) + 0xf) & !0xf;
            if kind != 0x70 && rd32(rom, n).ok() == Some(NPDE) {
                size = u32::from(rd16(rom, n + 8)?) * 512;
                last = rd8(rom, n + 0xa)? & 0x80 != 0;
            }
            Ok((size, kind, last))
        })();
        let Ok((size, kind, last)) = image else { break };
        if i == 0 {
            v.image0_size = size;
        } else if kind == 0xe0 && v.imaged_addr == 0 {
            v.imaged_addr = b as u32;
        }
        if last || size == 0 {
            break;
        }
        b = match b.checked_add(size as usize) {
            Some(n) if n < rom.len() => n,
            _ => break,
        };
    }
    // BIT: 0xff 0xb8 "BIT"
    let bit = rom
        .windows(5)
        .position(|w| w[0] == 0xff && w[1] == 0xb8 && w[2] == b'B' && w[3] == b'I' && w[4] == b'T')
        .ok_or(Error::NotFound)?;
    let entry_len = usize::from(rd8(rom, bit + 9)?);
    let entries = usize::from(rd8(rom, bit + 10)?);
    if entry_len < 6 {
        return Err(Error::Unsupported);
    }
    let mut table = 0u32;
    for i in 0..entries {
        let e = bit + 12 + i * entry_len;
        let ent = span(rom, e, 6)?;
        if ent[0] == b'p' && ent[1] == 2 && rd16(ent, 2)? >= 4 {
            table = v.rd32(rom, u32::from(rd16(ent, 4)?))?;
        }
    }
    if table == 0 {
        return Err(Error::NotFound);
    }
    let header = u32::from(v.rd8(rom, table + 1)?);
    let len = u32::from(v.rd8(rom, table + 2)?);
    let count = u32::from(v.rd8(rom, table + 3)?);
    if len < 6 {
        return Err(Error::Unsupported);
    }
    for i in 0..count {
        let e = table + header + i * len;
        if v.rd8(rom, e)? == FALCON_APP_FWSEC {
            let data = v.rd32(rom, e + 2)?;
            v.desc = v.translate(data);
            return Ok(v);
        }
    }
    Err(Error::NotFound)
}

// ---- heavy-secure ucode (FWSEC from the VBIOS, the Booters) ----

/// How one heavy-secure ucode loads and boots on a GA10x falcon (nouveau `nvkm_falcon_fw`): an image in system
/// memory, IMEM / DMEM ranges of it, where the chosen signature goes, the BROM parameters.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct HsUcode {
    /// Bytes of the image buffer (IMEM + DMEM, DMEM padded to 256).
    pub image_len: u32,
    pub imem_base_img: u32,
    pub imem_base: u32,
    pub imem_size: u32,
    pub dmem_base_img: u32,
    pub dmem_base: u32,
    pub dmem_size: u32,
    /// `NV_PFALCON2_FALCON_BROM_PARAADDR(0)`: DMEM offset of the signature.
    pub dmem_sign: u32,
    pub boot_addr: u32,
    pub fuse_ver: u32,
    pub engine_id: u32,
    pub ucode_id: u32,
    pub sig_count: u32,
    pub sig_size: u32,
    /// Where in the image the chosen signature is written.
    pub sig_base_img: u32,
}

impl HsUcode {
    fn check(&self) -> Result<()> {
        let img = u64::from(self.image_len);
        let imem_end = u64::from(self.imem_base_img) + u64::from(self.imem_size);
        let dmem_end = u64::from(self.dmem_base_img) + u64::from(self.dmem_size);
        let sig_end = u64::from(self.sig_base_img) + u64::from(self.sig_size);
        if self.imem_size == 0
            || self.dmem_size == 0
            || self.imem_size & 0xff != 0
            || self.dmem_size & 0xff != 0
            || imem_end > img
            || dmem_end > img
            || sig_end > img
            || self.sig_count == 0
            || self.sig_size == 0
        {
            return Err(Error::BadLayout);
        }
        Ok(())
    }

    /// The fuse register whose value picks the signature (nouveau `ga100_flcn_fw_signature` /
    /// `ga102_gsp_fwsec_signature`): `NV_FUSE_OPT_FPF_*_UCODE<ucode_id>_VERSION`.
    pub fn fuse_register(&self) -> Result<u32> {
        let id = self.ucode_id.checked_sub(1).ok_or(Error::BadLayout)?;
        if id >= 16 {
            return Err(Error::BadLayout);
        }
        if self.engine_id & 0x400 != 0 {
            Ok(0x8241c0 + id * 4) // GSP
        } else if self.engine_id & 0x1 != 0 {
            Ok(0x824140 + id * 4) // SEC2
        } else if self.engine_id & 0x4 != 0 {
            Ok(0x824100 + id * 4) // NVDEC
        } else {
            Err(Error::Unsupported)
        }
    }

    /// The index of the signature to patch in, from the fuse register's value.
    pub fn signature_index(&self, fuse: u32) -> Result<u32> {
        let fls = |x: u32| 32 - x.leading_zeros();
        if self.engine_id & 0x400 != 0 {
            // FWSEC: the signature versions form a bit set; the fuse's highest set bit + 1 selects one of them
            let mut regv = 1u32.checked_shl(fls(fuse)).unwrap_or(0);
            let mut sigv = self.fuse_ver;
            if regv & sigv == 0 {
                return Err(Error::NotFound);
            }
            let mut idx = 0u32;
            while regv & sigv & 1 == 0 {
                idx += sigv & 1;
                regv >>= 1;
                sigv >>= 1;
            }
            return if idx < self.sig_count {
                Ok(idx)
            } else {
                Err(Error::NotFound)
            };
        }
        let idx = if fuse != 0 {
            self.fuse_ver
                .checked_sub(fls(fuse))
                .ok_or(Error::NotFound)?
        } else {
            self.sig_count - 1
        };
        if idx < self.sig_count {
            Ok(idx)
        } else {
            Err(Error::NotFound)
        }
    }
}

/// FWSEC in the VBIOS (`FALCON_UCODE_DESC_V3`): its layout and where image, signatures and DMEM interface are.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Fwsec {
    pub ucode: HsUcode,
    /// ROM offset and length of IMEM + DMEM as stored (DMEM unpadded).
    pub rom_image: u32,
    pub rom_image_len: u32,
    /// ROM offset of the signatures (`sig_count` x 384 bytes).
    pub rom_sigs: u32,
    /// DMEM offset of the application interface table.
    pub interface: u32,
}

pub const FWSEC_SIG_BYTES: u32 = 96 * 4;
pub const FWSEC_CMD_FRTS: u32 = 0x15;
pub const FWSEC_CMD_SB: u32 = 0x19;

pub fn parse_fwsec(rom: &[u8], v: &VbiosFwsec) -> Result<Fwsec> {
    let d = v.desc as usize;
    let hdr = rd32(rom, d)?;
    let size = hdr >> 16;
    if hdr & 1 == 0 || (hdr >> 8) & 0xff != 3 || size < 0x2c {
        return Err(Error::Unsupported);
    }
    let pkc = rd32(rom, d + 8)?;
    let interface = rd32(rom, d + 12)?;
    let imem_phys = rd32(rom, d + 16)?;
    let imem_load = rd32(rom, d + 20)?;
    let dmem_phys = rd32(rom, d + 28)?;
    let dmem_load = rd32(rom, d + 32)?;
    let engine_id = u32::from(rd16(rom, d + 36)?);
    let ucode_id = u32::from(rd8(rom, d + 38)?);
    let sig_count = u32::from(rd8(rom, d + 39)?);
    let fuse_ver = u32::from(rd16(rom, d + 40)?);
    let rom_sigs = v.desc.checked_add(0x2c).ok_or(Error::Truncated)?;
    span(
        rom,
        rom_sigs as usize,
        (sig_count * FWSEC_SIG_BYTES) as usize,
    )?;
    let rom_image = v.desc.checked_add(size).ok_or(Error::Truncated)?;
    let rom_image_len = imem_load.checked_add(dmem_load).ok_or(Error::Truncated)?;
    span(rom, rom_image as usize, rom_image_len as usize)?;
    let dmem_size = align_up(u64::from(dmem_load), 256) as u32;
    let ucode = HsUcode {
        image_len: imem_load.checked_add(dmem_size).ok_or(Error::BadLayout)?,
        imem_base_img: 0,
        imem_base: imem_phys,
        imem_size: imem_load,
        dmem_base_img: imem_load,
        dmem_base: dmem_phys,
        dmem_size,
        dmem_sign: pkc,
        boot_addr: 0,
        fuse_ver,
        engine_id,
        ucode_id,
        sig_count,
        sig_size: FWSEC_SIG_BYTES,
        sig_base_img: imem_load.checked_add(pkc).ok_or(Error::BadLayout)?,
    };
    ucode.check()?;
    if u64::from(interface) >= u64::from(dmem_load) {
        return Err(Error::BadLayout);
    }
    Ok(Fwsec {
        ucode,
        rom_image,
        rom_image_len,
        rom_sigs,
        interface,
    })
}

/// Size of one `FALCON_APPLICATION_INTERFACE_ENTRY_V1` (`{ NvU32 id; NvU32 dmemOffset; }`).
const FALCON_APP_IFACE_ENTRY_BYTES: usize = 8;

/// `sizeof(FALCON_APPLICATION_INTERFACE_DMEM_MAPPER_V3)` at its 620.73.04 layout.
const FALCON_DMEM_MAPPER_BYTES: usize = 64;

/// `NV_PGC6_AON_FRTS_INPUT_WPR_SIZE_SECURE_SCRATCH_GROUP_03_0_WPR_SIZE_1MB_IN_4K`: the FRTS region size
/// the closed driver always programs (`kvbiosPrepareFwsecCmd_TU102`), as a register default rather
/// than from the WPR layout.
const FWSEC_FRTS_REGION_SIZE_4K: u32 = 0x100;

/// Patches FWSEC's DMEM (a copy in the image buffer, `dmem` = its DMEM part) through the DMEM-mapper application
/// interface: the command to run and its arguments (FRTS: the FRTS region, 4 KiB units). Returns the command
/// buffer's DMEM offset.
///
/// Follows 620.73.04 `kvbiosPatchFwsecCmd_TU102` exactly, including the parts that differ from nouveau:
/// at least two interface entries are required, entries are walked at a fixed 8-byte stride (the header's
/// declared stride is used only to find the first entry), the mapper's signature is not checked, and the
/// command block is bounded against the *last walked entry's* `dmemOffset + cmdBufferSize` rather than
/// against the command buffer's own offset. Only the final write is additionally kept inside `dmem`,
/// where the closed driver would memcpy blind.
pub fn patch_fwsec_dmem(dmem: &mut [u8], interface: u32, cmd: u32, frts_addr: u64) -> Result<u32> {
    let ih = interface as usize;
    let hdr = usize::from(rd8(dmem, ih + 1)?);
    let count = usize::from(rd8(dmem, ih + 3)?);
    if count < 2 {
        return Err(Error::BadLayout); // "too few interface entries found for FWSEC cmd"
    }
    let args = if cmd == FWSEC_CMD_FRTS { 44 } else { 24 };

    let mut app = ih + hdr;
    let mut map: Option<usize> = None;
    let mut last_dmem_offset = 0u32;
    for _ in 0..count {
        span(dmem, app, FALCON_APP_IFACE_ENTRY_BYTES)?;
        last_dmem_offset = rd32(dmem, app + 4)?;
        if rd32(dmem, app)? == 4 {
            // FALCON_APPLICATION_INTERFACE_ENTRY_ID_DMEMMAPPER
            let m = last_dmem_offset as usize;
            span(dmem, m, FALCON_DMEM_MAPPER_BYTES)?;
            map = Some(m);
        }
        app += FALCON_APP_IFACE_ENTRY_BYTES;
    }
    let map = map.ok_or(Error::NotFound)?; // "failed to find required interface entry"

    let c = rd32(dmem, map + 8)? as usize; // cmd_in_buffer_offset
    wr32(dmem, map + 44, cmd)?; // init_cmd
    if c >= dmem.len() {
        return Err(Error::Truncated);
    }
    // The closed driver's bound (a quirk: it adds to the entry's dmemOffset, not to `c`).
    let quirk_end = last_dmem_offset
        .checked_add(args as u32)
        .ok_or(Error::Truncated)? as usize;
    if quirk_end > dmem.len() {
        return Err(Error::Truncated);
    }
    span(dmem, c, args)?; // the write itself must also stay inside dmem

    // FWSECLIC_READ_VBIOS_DESC: version 1, size 24, gfwImageOffset 0, gfwImageSize 0, flags 2
    wr32(dmem, c, 1)?;
    wr32(dmem, c + 4, 24)?;
    wr64(dmem, c + 8, 0)?;
    wr32(dmem, c + 16, 0)?;
    wr32(dmem, c + 20, 2)?;
    if cmd == FWSEC_CMD_FRTS {
        // FWSECLIC_FRTS_REGION_DESC: version 1, size 20, offset >> 12, size (1 MiB in 4K), media FB (2)
        wr32(dmem, c + 24, 1)?;
        wr32(dmem, c + 28, 20)?;
        wr32(dmem, c + 32, (frts_addr >> 12) as u32)?;
        wr32(dmem, c + 36, FWSEC_FRTS_REGION_SIZE_4K)?;
        wr32(dmem, c + 40, 2)?;
    }
    Ok(c as u32)
}

/// A Booter image (`nvfw_bin_hdr` + `nvfw_hs_header_v2` + `nvfw_hs_load_header_v2`, as nouveau and linux-firmware
/// ship them): its layout and where its data and signatures are.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Booter {
    pub ucode: HsUcode,
    pub data_off: u32,
    /// Offset of the first signature in the file.
    pub sigs_off: u32,
}

pub fn parse_booter(blob: &[u8]) -> Result<Booter> {
    if rd32(blob, 0)? != 0x10de {
        return Err(Error::BadMagic);
    }
    let hs = rd32(blob, 12)? as usize;
    let data_off = rd32(blob, 16)?;
    let data_size = rd32(blob, 20)?;
    span(blob, data_off as usize, data_size as usize)?;
    let sig_prod_off = rd32(blob, hs)?;
    let sig_prod_size = rd32(blob, hs + 4)?;
    let patch_loc = rd32(blob, rd32(blob, hs + 8)? as usize)?;
    let patch_sig = rd32(blob, rd32(blob, hs + 12)? as usize)?;
    let meta = rd32(blob, hs + 16)? as usize;
    let count = rd32(blob, rd32(blob, hs + 24)? as usize)?;
    let lh = rd32(blob, hs + 28)? as usize;
    if count == 0 || count > 16 || sig_prod_size % count != 0 {
        return Err(Error::BadLayout);
    }
    let sigs_off = sig_prod_off
        .checked_add(patch_sig)
        .ok_or(Error::Truncated)?;
    span(blob, sigs_off as usize, sig_prod_size as usize)?;
    let dmem_base_img = rd32(blob, lh + 8)?;
    let ucode = HsUcode {
        image_len: data_size,
        imem_base_img: rd32(blob, lh + 20)?,
        imem_base: 0,
        imem_size: rd32(blob, lh + 24)?,
        dmem_base_img,
        dmem_base: 0,
        dmem_size: rd32(blob, lh + 12)?,
        dmem_sign: patch_loc
            .checked_sub(dmem_base_img)
            .ok_or(Error::BadLayout)?,
        boot_addr: rd32(blob, lh + 20)?,
        fuse_ver: rd32(blob, meta)?,
        engine_id: rd32(blob, meta + 4)?,
        ucode_id: rd32(blob, meta + 8)?,
        sig_count: count,
        sig_size: sig_prod_size / count,
        sig_base_img: patch_loc,
    };
    ucode.check()?;
    Ok(Booter {
        ucode,
        data_off,
        sigs_off,
    })
}

// ---- FB layout (nouveau tu102_gsp_oneinit / r535_gsp_oneinit for GA102) ----

/// The FB regions of a GA10x GSP-RM boot: VGA workspace, FRTS, and the WPR2 contents below it.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct FbLayout {
    pub fb_size: u64,
    pub vga_addr: u64,
    pub vga_size: u64,
    pub frts_addr: u64,
    pub frts_size: u64,
    pub boot_addr: u64,
    pub boot_size: u64,
    pub elf_addr: u64,
    pub elf_size: u64,
    pub heap_addr: u64,
    pub heap_size: u64,
    pub wpr2_addr: u64,
    pub wpr2_size: u64,
    pub nonwpr_addr: u64,
    pub nonwpr_size: u64,
}

/// `NV_USABLE_FB_SIZE_IN_MB` (0x1183a4) and `NV_PDISP_VGA_WORKSPACE_BASE` (0x625f04): the FB size, the VGA
/// workspace and the FRTS region below it.
pub fn fb_layout(usable_fb_mb: u32, vga_workspace: u32) -> Result<FbLayout> {
    fb_layout_for_family(usable_fb_mb, vga_workspace, true)
}

/// Family-aware FB layout: GA100 (`has_frts = false`) has no FWSEC-FRTS region (`frts_size = 0`,
/// matching `_nv041327rm`), whereas TU10x/GA10x/AD10x reserve 1 MiB (`0x10_0000`) below the VGA workspace.
pub fn fb_layout_for_family(
    usable_fb_mb: u32,
    vga_workspace: u32,
    has_frts: bool,
) -> Result<FbLayout> {
    if usable_fb_mb == 0 || usable_fb_mb == u32::MAX || usable_fb_mb & 0xbad0_0000 == 0xbad0_0000 {
        return Err(Error::BadLayout);
    }
    let fb_size = u64::from(usable_fb_mb) << 20;
    if fb_size < (256 << 20) {
        return Err(Error::BadLayout);
    }
    let base = fb_size - 0x10_0000;
    let vga_addr = if vga_workspace & 8 == 0 {
        base
    } else {
        let a = u64::from(vga_workspace & 0xffff_ff00) << 8;
        if a < base {
            fb_size - 0x2_0000
        } else {
            a
        }
    };
    let frts_size = if has_frts { 0x10_0000 } else { 0 };
    Ok(FbLayout {
        fb_size,
        vga_addr,
        vga_size: fb_size - vga_addr,
        frts_size,
        frts_addr: align_down(vga_addr, 0x2_0000) - frts_size,
        ..FbLayout::default()
    })
}

impl FbLayout {
    /// The WPR2 contents below FRTS for a bootloader of `boot_size` and a GSP-RM image of `elf_size` bytes
    /// (LibOS3 bare-metal heap: r570 `ga102` sizing, as nouveau).
    pub fn place_wpr2(&mut self, boot_size: u64, elf_size: u64) -> Result<()> {
        self.place_wpr2_abi(boot_size, elf_size, GspAbiVersion::R580)
    }

    pub fn place_wpr2_abi(
        &mut self,
        boot_size: u64,
        elf_size: u64,
        abi: GspAbiVersion,
    ) -> Result<()> {
        const MIB: u64 = 1 << 20;
        self.boot_size = boot_size;
        self.boot_addr = align_down(
            self.frts_addr
                .checked_sub(boot_size)
                .ok_or(Error::BadLayout)?,
            0x1000,
        );
        self.elf_size = elf_size;
        self.elf_addr = align_down(
            self.boot_addr
                .checked_sub(elf_size)
                .ok_or(Error::BadLayout)?,
            0x1_0000,
        );
        let gb = self.fb_size.div_ceil(1 << 30);
        let common = (8 + 96) * MIB + align_up((96u64 << 10) * gb, MIB);
        self.nonwpr_size = MIB;
        let heap = match abi {
            GspAbiVersion::R580 => (common + 22 * MIB).max(88 * MIB),
            GspAbiVersion::R620 => {
                // GA10x bare metal. The 55 MiB reclaim area holds external microcode.
                let requested = common + (7 + 55) * MIB;
                let anterior = MIB + self.nonwpr_size;
                let posterior = align_up(self.fb_size - self.elf_addr, MIB);
                let available = (256 * MIB)
                    .checked_sub(anterior + posterior)
                    .ok_or(Error::BadLayout)?;
                requested.max(37 * MIB).min(available)
            }
        };
        self.heap_addr = align_down(
            self.elf_addr.checked_sub(heap).ok_or(Error::BadLayout)?,
            0x10_0000,
        );
        self.heap_size = align_down(self.elf_addr - self.heap_addr, 0x10_0000);
        self.wpr2_addr = align_down(
            self.heap_addr.checked_sub(0x100).ok_or(Error::BadLayout)?,
            0x10_0000,
        );
        self.wpr2_size = self.frts_addr + self.frts_size - self.wpr2_addr;
        self.nonwpr_addr = self
            .wpr2_addr
            .checked_sub(self.nonwpr_size)
            .ok_or(Error::BadLayout)?;
        Ok(())
    }

    /// Fills `m` (zeroed) as the `GspFwWprMeta` for Booter Load, with the system-memory addresses of the radix3
    /// image, the bootloader and the signature (in place: the structure is 256 bytes).
    #[allow(clippy::too_many_arguments)]
    pub fn fill_wpr_meta(
        &self,
        m: &mut GspFwWprMeta,
        radix3: u64,
        image_len: u64,
        boot: u64,
        boot_len: u64,
        boot_code: u64,
        boot_data: u64,
        boot_manifest: u64,
        sig: u64,
        sig_len: u64,
    ) {
        m.magic = crate::gpu::gsp_boot::GSP_FW_WPR_META_MAGIC;
        m.revision = crate::gpu::gsp_boot::GSP_FW_WPR_META_REVISION;
        m.sysmem_addr_of_radix3_elf = radix3;
        m.size_of_radix3_elf = image_len;
        m.sysmem_addr_of_bootloader = boot;
        m.size_of_bootloader = boot_len;
        m.bootloader_code_offset = boot_code;
        m.bootloader_data_offset = boot_data;
        m.bootloader_manifest_offset = boot_manifest;
        m.sysmem_addr_of_signature = sig;
        m.size_of_signature = sig_len;
        m.gsp_fw_rsvd_start = self.nonwpr_addr;
        m.non_wpr_heap_offset = self.nonwpr_addr;
        m.non_wpr_heap_size = self.nonwpr_size;
        m.gsp_fw_wpr_start = self.wpr2_addr;
        m.gsp_fw_heap_offset = self.heap_addr;
        m.gsp_fw_heap_size = self.heap_size;
        m.gsp_fw_offset = self.elf_addr;
        m.boot_bin_offset = self.boot_addr;
        m.frts_offset = self.frts_addr;
        m.frts_size = self.frts_size;
        m.gsp_fw_wpr_end = align_down(self.vga_addr, 0x2_0000);
        m.fb_size = self.fb_size;
        m.vga_workspace_offset = self.vga_addr;
        m.vga_workspace_size = self.vga_size;
    }
}

// ---- radix3 page table of the GSP-RM image (nouveau nvkm_gsp_radix3_sg) ----

/// Level 0 (one entry: the level-1 page), level 1 (the level-2 pages), level 2 (one entry per 4 KiB image page),
/// in one buffer: `[L0 page][L1 page][L2 pages]`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Radix3 {
    pub image_pages: u64,
    pub l2_pages: u64,
}

impl Radix3 {
    pub fn new(image_len: u64) -> Result<Self> {
        let image_pages = image_len.div_ceil(GSP_PAGE);
        let l2_pages = (image_pages * 8).div_ceil(GSP_PAGE);
        if image_pages == 0 || l2_pages > GSP_PAGE / 8 {
            return Err(Error::BadLayout);
        }
        Ok(Self {
            image_pages,
            l2_pages,
        })
    }

    pub const fn table_bytes(&self) -> u64 {
        (2 + self.l2_pages) * GSP_PAGE
    }

    /// Writes level 0 and level 1 into `table` (the buffer at `table_dma`); level 2 is filled per image page.
    pub fn write_upper(&self, table: &mut [u8], table_dma: u64) -> Result<()> {
        wr64(table, 0, table_dma + GSP_PAGE)?;
        for i in 0..self.l2_pages {
            wr64(
                table,
                (GSP_PAGE + i * 8) as usize,
                table_dma + (2 + i) * GSP_PAGE,
            )?;
        }
        Ok(())
    }

    /// Offset in the table buffer of image page `page`'s level-2 entry.
    pub const fn l2_entry(&self, page: u64) -> u64 {
        2 * GSP_PAGE + page * 8
    }
}

// ---- LibOS arguments, queues, RM arguments ----

pub const LIBOS_ARG_BYTES: usize = 0x20;
pub const LIBOS_LOG_BYTES: u64 = 0x1_0000;

/// LibOS region names as `id8` (big-endian ASCII packed into a u64, as `LIBOS_MEMORY_REGION_ID8`).
pub const fn libos_id8(name: &[u8]) -> u64 {
    let mut id = 0u64;
    let mut i = 0;
    while i < name.len() && i < 8 {
        id = (id << 8) | name[i] as u64;
        i += 1;
    }
    id
}

/// `LibosMemoryRegionInitArgument` number `index` in the argument page: contiguous, system memory.
pub fn write_libos_arg(page: &mut [u8], index: usize, id8: u64, pa: u64, size: u64) -> Result<()> {
    let o = index * LIBOS_ARG_BYTES;
    wr64(page, o, id8)?;
    wr64(page, o + 8, pa)?;
    wr64(page, o + 0x10, size)?;
    wr8(page, o + 0x18, 1)?; // LIBOS_MEMORY_REGION_CONTIGUOUS
    wr8(page, o + 0x19, 1) // LIBOS_MEMORY_REGION_LOC_SYSMEM
}

/// A LibOS log buffer: its first u64 is the put pointer; then the PTE of each of its pages.
pub fn write_log_ptes(buf: &mut [u8], dma: u64, len: u64) -> Result<()> {
    for i in 0..len / GSP_PAGE {
        wr64(buf, (8 + i * 8) as usize, dma + i * GSP_PAGE)?;
    }
    Ok(())
}

/// The shared memory of the two queues: the PTE array of all its pages, then the command queue, then the status
/// queue; each queue starts with its `msgqTxHeader` (and `msgqRxHeader` of the other direction) in the first page.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Queues {
    pub ptes: u64,
    pub ptes_bytes: u64,
    pub cmdq: u64,
    pub msgq: u64,
    pub queue_bytes: u64,
    /// Elements (pages) per queue after the header page.
    pub count: u32,
    pub status_count: u32,
}

pub const MSGQ_TX_HEADER_BYTES: u64 = 0x20;

impl Queues {
    pub fn new(queue_bytes: u64) -> Self {
        Self::with_status_size(queue_bytes, queue_bytes)
    }

    pub fn with_status_size(queue_bytes: u64, status_bytes: u64) -> Self {
        let pages = (queue_bytes + status_bytes) / GSP_PAGE;
        let ptes = pages + (pages * 8).div_ceil(GSP_PAGE);
        let ptes_bytes = align_up(ptes * 8, GSP_PAGE);
        Self {
            ptes,
            ptes_bytes,
            cmdq: ptes_bytes,
            msgq: ptes_bytes + queue_bytes,
            queue_bytes,
            count: ((queue_bytes - GSP_PAGE) / GSP_PAGE) as u32,
            status_count: ((status_bytes - GSP_PAGE) / GSP_PAGE) as u32,
        }
    }

    pub const fn total_bytes(&self) -> u64 {
        self.msgq + self.status_bytes()
    }

    pub const fn status_bytes(&self) -> u64 {
        (self.status_count as u64 + 1) * GSP_PAGE
    }

    /// The command queue's write pointer (ours).
    pub const fn cmdq_write_ptr(&self) -> u64 {
        self.cmdq + 0x10
    }

    /// The command queue's read pointer: GSP-RM's, in the status queue's `msgqRxHeader`.
    pub const fn cmdq_read_ptr(&self) -> u64 {
        self.msgq + MSGQ_TX_HEADER_BYTES
    }

    /// The status queue's write pointer (GSP-RM's).
    pub const fn msgq_write_ptr(&self) -> u64 {
        self.msgq + 0x10
    }

    /// The status queue's read pointer: ours, in the command queue's `msgqRxHeader`.
    pub const fn msgq_read_ptr(&self) -> u64 {
        self.cmdq + MSGQ_TX_HEADER_BYTES
    }

    pub const fn cmdq_entry(&self, index: u32) -> u64 {
        self.cmdq + GSP_PAGE + index as u64 * GSP_PAGE
    }

    pub const fn msgq_entry(&self, index: u32) -> u64 {
        self.msgq + GSP_PAGE + index as u64 * GSP_PAGE
    }

    /// Writes the PTE array and the command queue's `msgqTxHeader` into `shm` (the whole shared memory at `dma`).
    pub fn write_headers(&self, shm: &mut [u8], dma: u64) -> Result<()> {
        self.write_headers_abi(shm, dma, GspAbiVersion::R580)
    }

    pub fn write_headers_abi(&self, shm: &mut [u8], dma: u64, abi: GspAbiVersion) -> Result<()> {
        for i in 0..self.ptes {
            wr64(shm, (i * 8) as usize, dma + i * GSP_PAGE)?;
        }
        let tx = self.cmdq as usize;
        wr32(shm, tx + 4, self.queue_bytes as u32)?; // size
        wr32(shm, tx + 8, GSP_PAGE as u32)?; // msgSize
        wr32(shm, tx + 12, self.count)?; // msgCount
        if abi == GspAbiVersion::R620 {
            wr32(shm, tx, 2)?; // msgqTxHeader version 2.0, msgq_priv.h
            wr32(shm, tx + 16, GSP_PAGE as u32)?; // entryOff
            wr32(shm, tx + 20, 0)?;
            wr32(shm, tx + 24, 0)?;
            return wr32(shm, tx + 28, 0);
        }
        wr32(shm, tx, 0)?; // version
        wr32(shm, tx + 16, 0)?; // writePtr
        wr32(shm, tx + 20, 1)?; // flags
        wr32(shm, tx + 24, MSGQ_TX_HEADER_BYTES as u32)?; // rxHdrOff
        wr32(shm, tx + 28, GSP_PAGE as u32) // entryOff
    }

    /// `GSP_ARGUMENTS_CACHED` (RMARGS): the queues' shared memory, `bDmemStack`.
    pub fn write_rm_args(&self, page: &mut [u8], dma: u64) -> Result<()> {
        wr64(page, 0, dma)?;
        wr32(page, 8, self.ptes as u32)?;
        wr64(page, 0x10, self.cmdq)?;
        wr64(page, 0x18, self.msgq)?;
        wr8(page, 0x30, 1)
    }

    /// R620's GSP_ARGUMENTS_CACHED and embedded MESSAGE_QUEUE_INIT_ARGUMENTS.
    pub fn write_rm_args_620(
        &self,
        page: &mut [u8],
        dma: u64,
        rm_state_monitor: u64,
        ucode_radix3: u64,
        ucode_bytes: u64,
    ) -> Result<()> {
        const ARG_BYTES: usize = 0xc8;
        span(page, 0, ARG_BYTES)?;
        zero(&mut page[..ARG_BYTES]);
        wr32(page, 0, u32::from_le_bytes(*b"GSP "))?;
        wr16(page, 4, ARG_BYTES as u16)?;
        wr64(page, 8, 2)?; // GSP_ARGUMENTS_FLAG_STACK_IN_DMEM
        wr64(page, 0x18, dma)?;
        wr64(page, 0x20, self.cmdq)?;
        wr64(page, 0x28, self.msgq)?;
        wr32(page, 0x30, MSG_ELEM_HDR_620_NO_ENC as u32)?;
        wr32(page, 0x34, GSP_PAGE as u32)?;
        wr32(page, 0x38, MAX_ELEMENT_BYTES as u32)?;
        wr32(page, 0x3c, 4)?; // queueHeaderAlign, log2(bytes)
        wr32(page, 0x40, GSP_PAGE.trailing_zeros())?;
        wr32(page, 0x44, self.ptes as u32)?;
        wr64(page, 0x88, rm_state_monitor)?;
        wr64(page, 0x90, GSP_PAGE)?;
        wr64(page, 0x98, ucode_radix3)?;
        wr64(page, 0xa0, ucode_bytes)
    }
}

// ---- RPC framing (GSP_MSG_QUEUE_ELEMENT + rpc_message_header_v) ----

/// `GSP_MSG_QUEUE_ELEMENT` up to the RPC: auth tag (16), aad (16), checksum, seqNum, elemCount, padding.
pub const ELEMENT_HEADER_BYTES: usize = 48;
/// `rpc_message_header_v`: header version, signature, length, function, rpc_result, rpc_result_private, sequence,
/// spare.
pub const RPC_HEADER_BYTES: usize = 32;
/// The largest element this code sends or accepts: 16 pages.
pub const MAX_ELEMENT_BYTES: usize = 16 * GSP_PAGE as usize;
pub const MAX_RPC_PAYLOAD: usize = MAX_ELEMENT_BYTES - ELEMENT_HEADER_BYTES - RPC_HEADER_BYTES;

/// Builds one command-queue element in `buf` (zeroed first by the caller, at least the returned length): the RPC
/// header with `payload_len` payload bytes already at `ELEMENT_HEADER_BYTES + RPC_HEADER_BYTES`, the element header
/// with `elem_seq`, and the XOR checksum over the whole page-padded element. Returns the element length (pages x
/// 4 KiB).
pub fn frame_element(
    buf: &mut [u8],
    function: u32,
    payload_len: usize,
    rpc_seq: u32,
    elem_seq: u32,
) -> Result<usize> {
    let rpc_len = RPC_HEADER_BYTES + payload_len;
    let len = align_up((ELEMENT_HEADER_BYTES + rpc_len) as u64, GSP_PAGE) as usize;
    if len > MAX_ELEMENT_BYTES || buf.len() < len {
        return Err(Error::BadLayout);
    }
    let r = ELEMENT_HEADER_BYTES;
    wr32(buf, r, 0x0300_0000)?; // header_version
    wr32(buf, r + 4, u32::from_be_bytes(*b"CPRV"))?; // signature 'VRPC' little-endian
    wr32(buf, r + 8, rpc_len as u32)?;
    wr32(buf, r + 12, function)?;
    wr32(buf, r + 16, 0xffff_ffff)?; // rpc_result
    wr32(buf, r + 20, 0xffff_ffff)?; // rpc_result_private
    wr32(buf, r + 24, rpc_seq)?;
    wr32(buf, r + 28, 0)?;
    wr32(buf, 32, 0)?;
    wr32(buf, 36, elem_seq)?;
    wr32(buf, 40, (len / GSP_PAGE as usize) as u32)?;
    wr32(buf, 44, 0)?;
    let mut sum = 0u64;
    for i in 0..len / 8 {
        sum ^= rd64(buf, i * 8)?;
    }
    wr32(buf, 32, (sum >> 32) as u32 ^ sum as u32)?;
    Ok(len)
}

// ---- element framing per GSP-RM wire ABI ----
//
// R580 (Turing/GA100/GA10x/AD10x, `gsp_abi=580`) puts a 48-byte `GSP_MSG_QUEUE_ELEMENT` header in front of the RPC and
// page-pads the element; R620 (`gsp_abi=620`, the default, and the only ABI 620.7x firmware speaks) uses an 18-byte
// MCTP + NVDM header (`GspMsgQueueSendCommand`, `message_queue_cpu.c:483`) and is not page padded on the wire. The
// queue advances by `div_ceil(length, 4 KiB)` pages in both cases.

/// Element header bytes in front of the RPC header for `abi` (48 for R580, 24 for R620).
pub const fn element_header_bytes(abi: GspAbiVersion) -> usize {
    match abi {
        GspAbiVersion::R620 => MSG_ELEM_HDR_620_NO_ENC,
        GspAbiVersion::R580 => ELEMENT_HEADER_BYTES,
    }
}

/// Largest RPC payload a single element carries for `abi`.
pub const fn max_rpc_payload(abi: GspAbiVersion) -> usize {
    MAX_ELEMENT_BYTES - element_header_bytes(abi) - RPC_HEADER_BYTES
}

/// Builds one command-queue element for `abi`, zeroing the bytes it uses.
///
/// R580: element header + RPC header + payload, page padded, XOR checksummed ([`frame_element`]).
/// R620: MCTP + NVDM frame around the same RPC header and payload ([`super::gsp_rpc::pack_message_620`]).
pub fn frame_element_abi(
    buf: &mut [u8],
    function: u32,
    payload: &[u8],
    rpc_seq: u32,
    elem_seq: u32,
    abi: GspAbiVersion,
) -> Result<usize> {
    if payload.len() > max_rpc_payload(abi) {
        return Err(Error::BadLayout);
    }
    match abi {
        GspAbiVersion::R580 => {
            let hdr = element_header_bytes(abi);
            let total =
                align_up((hdr + RPC_HEADER_BYTES + payload.len()) as u64, GSP_PAGE) as usize;
            if total > MAX_ELEMENT_BYTES || buf.len() < total {
                return Err(Error::BadLayout);
            }
            zero(&mut buf[..total]);
            copy(
                &mut buf[hdr + RPC_HEADER_BYTES..hdr + RPC_HEADER_BYTES + payload.len()],
                payload,
            );
            frame_element(buf, function, payload.len(), rpc_seq, elem_seq)
        }
        GspAbiVersion::R620 => {
            let rpc = RpcHeaderV2::request(function, payload.len() as u32, rpc_seq, 0);
            let (total, _pages) =
                super::gsp_rpc::pack_message_620(buf, NVDM_TYPE_RM_RPC, &rpc, payload, false, None)
                    .map_err(|_| Error::BadLayout)?;
            Ok(total)
        }
    }
}

/// RPC header of a received element, read from the first byte of the element in the queue.
pub fn parse_reply_abi(head: &[u8], abi: GspAbiVersion) -> Result<RpcReply> {
    match abi {
        GspAbiVersion::R580 => RpcReply::parse(&head[ELEMENT_HEADER_BYTES..]),
        GspAbiVersion::R620 => {
            if head.len() < MSG_ELEM_HDR_620_NO_ENC + RPC_HEADER_BYTES {
                return Err(Error::Truncated);
            }
            if rd32(head, 0)? != MCTP_MAGIC {
                return Err(Error::BadMagic);
            }
            let rpc = RpcHeaderV2::decode(&head[MSG_ELEM_HDR_620_NO_ENC..])
                .map_err(|_| Error::BadLayout)?;
            if (rpc.length as usize) < RPC_HEADER_BYTES {
                return Err(Error::BadLayout);
            }
            // The MCTP and NVDM declarations have to agree with the RPC header. A frame that declares one page
            // in its element header but thousands of bytes in its RPC would otherwise pass here, and the receive
            // path would then walk into the message queued behind it.
            let mctp_bytes = rd32(head, 4)? as usize;
            let nvdm_bytes = rd32(head, 0x10)? as usize;
            if !(MSG_ELEM_HDR_620_NO_ENC..=MAX_ELEMENT_BYTES).contains(&mctp_bytes)
                || nvdm_bytes < RPC_HEADER_BYTES
                || nvdm_bytes > mctp_bytes - MSG_ELEM_HDR_620_NO_ENC
                || rpc.length as usize > nvdm_bytes
            {
                return Err(Error::BadLayout);
            }
            Ok(RpcReply {
                length: rpc.length,
                function: rpc.function,
                result: rpc.rpc_result,
                result_private: rpc.rpc_result_private,
                sequence: rpc.sequence,
            })
        }
    }
}

/// Pages an element occupies in the queue for `abi`, taken from its own header.
pub fn element_pages(head: &[u8], abi: GspAbiVersion) -> Result<u32> {
    match abi {
        GspAbiVersion::R580 => rd32(head, 40),
        GspAbiVersion::R620 => {
            let mctp = rd32(head, 4)? as usize;
            if mctp == 0 {
                return Err(Error::BadLayout);
            }
            Ok(mctp.div_ceil(GSP_PAGE as usize) as u32)
        }
    }
}

/// The RPC header of a received message (the bytes from `rpc_message_header_v` on).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RpcReply {
    pub length: u32,
    pub function: u32,
    pub result: u32,
    pub result_private: u32,
    pub sequence: u32,
}

impl RpcReply {
    pub fn parse(rpc: &[u8]) -> Result<Self> {
        let length = rd32(rpc, 8)?;
        if (length as usize) < RPC_HEADER_BYTES {
            return Err(Error::BadLayout);
        }
        Ok(Self {
            length,
            function: rd32(rpc, 12)?,
            result: rd32(rpc, 16)?,
            result_private: rd32(rpc, 20)?,
            sequence: rd32(rpc, 24)?,
        })
    }

    pub const fn payload_len(&self) -> usize {
        self.length as usize - RPC_HEADER_BYTES
    }
}

/// RPC function and event numbers (`rpc_global_enums.h`, 580.178.04).
pub mod function {
    pub const FREE: u32 = 10;
    pub const DUP_OBJECT: u32 = 21;
    pub const UNLOADING_GUEST_DRIVER: u32 = 47;
    pub const GET_GSP_STATIC_INFO: u32 = 65;
    pub const GSP_SET_SYSTEM_INFO: u32 = 72;
    pub const SET_REGISTRY: u32 = 73;
    pub const GSP_RM_CONTROL: u32 = 76;
    pub const GSP_RM_ALLOC: u32 = 103;
    pub const EVENT_GSP_INIT_DONE: u32 = 0x1001;
    pub const EVENT_RUN_CPU_SEQUENCER: u32 = 0x1002;
    pub const EVENT_POST_EVENT: u32 = 0x1003;
    pub const EVENT_RC_TRIGGERED: u32 = 0x1004;
    pub const EVENT_MMU_FAULT_QUEUED: u32 = 0x1005;
    pub const EVENT_OS_ERROR_LOG: u32 = 0x1006;
    pub const EVENT_UCODE_LIBOS_PRINT: u32 = 0x100c;
    pub const EVENT_PERF_BRIDGELESS_INFO_UPDATE: u32 = 0x100f;
    pub const EVENT_GSP_LOCKDOWN_NOTICE: u32 = 0x101c;
    pub const EVENT_GSP_POST_NOCAT_RECORD: u32 = 0x1020;
}

// ---- boot RPC payloads ----

/// `GspSystemInfo` (580.178.04: 0x3a8 bytes).
pub const SYSTEM_INFO_BYTES: usize = 0x3a8;

/// Parses an external GSP RISC-V bootloader firmware blob: either an `nvfw_bin_hdr` + `RM_RISCV_UCODE_DESC`
/// container (as packaged in linux-firmware `bootloader-580.bin`) or a raw flat RISC-V binary.
///
/// Returns `(image_bytes, code_offset, data_offset, manifest_offset)`.
pub fn parse_riscv_bootloader(bytes: &[u8]) -> Result<(&[u8], u32, u32, u32)> {
    if bytes.is_empty() {
        return Err(Error::Truncated);
    }
    // `nvfw_bin_hdr` (24 bytes, matching `parse_booter` and linux-firmware `bootloader-*.bin`):
    // +0 vendor_id (0x10de), +4 version (1), +8 total_size, +12 header_offset,
    // +16 data_offset, +20 data_size.
    // Check vendor magic independently of total length so truncated wrappers return Truncated
    // instead of falling through to the raw-image path.
    if bytes.len() >= 4 && rd32(bytes, 0)? == 0x10de {
        let version = rd32(bytes, 4)?;
        if version != 1 {
            return Err(Error::Unsupported);
        }
        let hdr_off = rd32(bytes, 12)? as usize;
        let data_off = rd32(bytes, 16)? as usize;
        let data_len = rd32(bytes, 20)? as usize;
        if data_len == 0 {
            return Err(Error::BadLayout);
        }
        let img = span(bytes, data_off, data_len)?;
        // `RM_RISCV_UCODE_DESC` sits at `hdr_off` (typically 0x18..0x6c, 84 bytes).
        if hdr_off != 0 && hdr_off.checked_add(0x34).is_some_and(|e| e <= data_off) {
            let desc_ver = rd32(bytes, hdr_off)?;
            if desc_ver >= 5 {
                let manifest_offset = rd32(bytes, hdr_off + 0x20)?;
                let data_offset = rd32(bytes, hdr_off + 0x28)?;
                let code_offset = rd32(bytes, hdr_off + 0x30)?;
                if manifest_offset as usize >= data_len
                    || data_offset as usize >= data_len
                    || code_offset as usize >= data_len
                {
                    return Err(Error::BadLayout);
                }
                return Ok((img, code_offset, data_offset, manifest_offset));
            }
        }
        return Ok((img, 0, 0, 0));
    }
    Ok((bytes, 0, 0, 0))
}

/// Returns `(pciConfigMirrorBase, pciConfigMirrorSize)` for `GspSystemInfo` (`+0x50/+0x54`)
/// matching stock 580.178.04 (`NV_PBUS_PCI_NV_0` = `0x88000` on Turing/Ampere/Ada, `0x92000` on Hopper,
/// `0` on Blackwell where BAR0 PCI config mirroring is removed).
pub const fn pci_config_mirror_for_family(
    family: crate::gpu::gsp_boot::GspFirmwareChipFamily,
) -> (u32, u32) {
    use crate::gpu::gsp_boot::GspFirmwareChipFamily;
    match family {
        GspFirmwareChipFamily::Tu10x
        | GspFirmwareChipFamily::Tu11x
        | GspFirmwareChipFamily::Ga100
        | GspFirmwareChipFamily::Ga10x
        | GspFirmwareChipFamily::Ad10x => (0x08_8000, 0x1000),
        GspFirmwareChipFamily::Gh100 => (0x09_2000, 0x1000),
        GspFirmwareChipFamily::Gb10x
        | GspFirmwareChipFamily::Gb10y
        | GspFirmwareChipFamily::Gb20x
        | GspFirmwareChipFamily::Gb20y
        | GspFirmwareChipFamily::Null => (0, 0),
    }
}

/// What `GSP_SET_SYSTEM_INFO` carries from the PCI device (nouveau `r535_gsp_rpc_set_system_info`
/// & stock 580.178.04 `kgspPopulateGspRmInitMessage` / `GspSystemInfo`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SystemInfo {
    pub bar0: u64,
    pub bar1: u64,
    pub bar3: u64,
    pub io: u64,
    /// `gpuEncodeDomainBusDevice(domain, bus, PCI_SLOT(devfn))`: `(domain << 32) | (bus << 8) | slot`.
    pub bdf: u64,
    pub max_user_va: u64,
    pub pci_config_mirror_base: u32,
    pub pci_config_mirror_size: u32,
    pub vendor: u16,
    pub device: u16,
    pub subsystem_vendor: u16,
    pub subsystem_device: u16,
    pub revision: u8,
    pub behind_bridge: bool,
    pub flr_supported: bool,
    pub bar0_64b: bool,
    pub is_passthru: bool,
    pub link_cap: u32,
    pub host_page_size: u64,
}

pub fn write_system_info(out: &mut [u8], s: &SystemInfo) -> Result<()> {
    span(out, 0, SYSTEM_INFO_BYTES)?;
    wr64(out, 0x00, s.bar0)?;
    wr64(out, 0x08, s.bar1)?;
    wr64(out, 0x10, s.bar3)?;
    wr64(out, 0x18, s.io)?;
    wr64(out, 0x20, s.bdf)?;
    wr64(out, 0x48, s.max_user_va)?;
    wr32(out, 0x50, s.pci_config_mirror_base)?; // pciConfigMirrorBase
    wr32(out, 0x54, s.pci_config_mirror_size)?; // pciConfigMirrorSize
    wr32(out, 0x58, u32::from(s.device) << 16 | u32::from(s.vendor))?;
    wr32(
        out,
        0x5c,
        u32::from(s.subsystem_device) << 16 | u32::from(s.subsystem_vendor),
    )?;
    wr32(out, 0x60, u32::from(s.revision))?;
    wr64(out, 0x70, 1)?; // clPdbProperties bit 0 (PCIe root port / sysmem access)
    wr8(out, 0x7c, u8::from(s.behind_bridge))?; // bGpuBehindBridge
    wr8(out, 0x7d, u8::from(s.flr_supported))?; // bFlrSupported
    wr8(out, 0x7e, u8::from(s.bar0_64b))?; // b64bBar0Supported
    wr8(out, 0x34a, u8::from(s.is_passthru))?; // bIsPassthru
    wr32(out, 0x384, s.link_cap)?; // PCI_EXP_LNKCAP
    wr64(out, 0x398, s.host_page_size)
}

/// The registry GSP-RM boots with (`PACKED_REGISTRY_TABLE`: size, count, then entries of nameOffset, type, data,
/// length, then the names).
pub const REGISTRY: [(&[u8], u32); 3] = [
    (b"RMSecBusResetEnable\0", 1),
    (b"RMForcePcieConfigSave\0", 1),
    (b"RMDevidCheckIgnore\0", 1),
];

pub fn write_registry(out: &mut [u8]) -> Result<usize> {
    let n = REGISTRY.len();
    let mut size = 8 + n * 16;
    for (name, _) in REGISTRY.iter() {
        size += name.len();
    }
    span(out, 0, size)?;
    wr32(out, 0, size as u32)?;
    wr32(out, 4, n as u32)?;
    let mut str_off = 8 + n * 16;
    for (i, (name, value)) in REGISTRY.iter().enumerate() {
        let e = 8 + i * 16;
        wr32(out, e, str_off as u32)?;
        wr8(out, e + 4, 1)?; // REGISTRY_TABLE_ENTRY_TYPE_DWORD
        wr32(out, e + 8, *value)?;
        wr32(out, e + 12, 4)?;
        copy(span_mut(out, str_off, name.len())?, name);
        str_off += name.len();
    }
    Ok(size)
}

// ---- GspStaticConfigInfo (580.178.04: 0x700 bytes) ----

pub mod static_info {
    pub const BYTES: usize = 0x700;
    pub const GID: usize = 0x18;
    pub const FB_REGIONS: usize = 0x158;
    pub const FB_REGION_BYTES: usize = 0x38;
    pub const ENGINE_CAPS: usize = 0x534;
    pub const FB_LENGTH: usize = 0x548;
    pub const BAR1_PDE: usize = 0x680;
    pub const BAR2_PDE: usize = 0x688;
    pub const SPLIT_VAS: usize = 0x69d;
    pub const INTERNAL_CLIENT: usize = 0x6c0;
    pub const INTERNAL_DEVICE: usize = 0x6c4;
    pub const INTERNAL_SUBDEVICE: usize = 0x6c8;
}

/// What the kernel side keeps from `GET_GSP_STATIC_INFO`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct StaticInfo {
    pub fb_length: u64,
    pub bar1_pde: u64,
    pub bar2_pde: u64,
    pub split_vas: bool,
    pub client: u32,
    pub device: u32,
    pub subdevice: u32,
    pub engine_caps: [u32; 3],
    pub uuid: Option<[u8; 16]>,
    /// The client heap: the largest region that is not protected, less its reserved part.
    pub heap_base: u64,
    pub heap_limit: u64,
}

fn hex_digit(c: u8) -> Option<u8> {
    match c {
        b'0'..=b'9' => Some(c - b'0'),
        b'a'..=b'f' => Some(c - b'a' + 10),
        b'A'..=b'F' => Some(c - b'A' + 10),
        _ => None,
    }
}

pub fn parse_static_info(b: &[u8]) -> Result<StaticInfo> {
    use static_info::*;
    span(b, 0, BYTES)?;
    let mut s = StaticInfo {
        fb_length: rd64(b, FB_LENGTH)?,
        bar1_pde: rd64(b, BAR1_PDE)?,
        bar2_pde: rd64(b, BAR2_PDE)?,
        split_vas: rd8(b, SPLIT_VAS)? != 0,
        client: rd32(b, INTERNAL_CLIENT)?,
        device: rd32(b, INTERNAL_DEVICE)?,
        subdevice: rd32(b, INTERNAL_SUBDEVICE)?,
        engine_caps: [
            rd32(b, ENGINE_CAPS)?,
            rd32(b, ENGINE_CAPS + 4)?,
            rd32(b, ENGINE_CAPS + 8)?,
        ],
        ..StaticInfo::default()
    };
    // gidInfo (NV2080_CTRL_GPU_GET_GID_INFO_PARAMS): index, flags, length, data[256]; binary (16 bytes) or ASCII
    // "GPU-xxxxxxxx-xxxx-xxxx-xxxx-xxxxxxxxxxxx"
    let glen = rd32(b, GID + 8)? as usize;
    let data = span(b, GID + 12, glen.min(256))?;
    if glen == 16 {
        let mut u = [0u8; 16];
        copy(&mut u, data);
        s.uuid = Some(u);
    } else if glen >= 40
        && data.len() >= 40
        && data[0] == b'G'
        && data[1] == b'P'
        && data[2] == b'U'
        && data[3] == b'-'
    {
        let mut u = [0u8; 16];
        let mut n = 0usize;
        for &c in data[4..].iter() {
            if n == 32 {
                break;
            }
            if let Some(v) = hex_digit(c) {
                u[n / 2] |= v << if n & 1 == 0 { 4 } else { 0 };
                n += 1;
            }
        }
        if n == 32 {
            s.uuid = Some(u);
        }
    }
    let regions = (rd32(b, FB_REGIONS)? as usize).min(16);
    let mut best = 0u64;
    for i in 0..regions {
        let e = FB_REGIONS + 8 + i * FB_REGION_BYTES;
        let (base, limit, reserved) = (rd64(b, e)?, rd64(b, e + 8)?, rd64(b, e + 16)?);
        let protected = rd8(b, e + 0x1e)? != 0;
        if protected || limit <= base {
            continue;
        }
        let len = limit - base + 1;
        if len > reserved && len - reserved > best {
            best = len - reserved;
            s.heap_base = base;
            s.heap_limit = limit - reserved;
        }
    }
    if best == 0 {
        return Err(Error::NotFound);
    }
    Ok(s)
}

#[cfg(test)]
mod tests {
    extern crate std;
    use super::*;
    use std::vec;
    use std::vec::Vec;

    #[test]
    fn ga102_r620_wpr_accounts_for_external_ucodes_inside_prescrubbed_vram() {
        let mut layout = fb_layout(24 * 1024, 0).unwrap();
        layout
            .place_wpr2_abi(0x6000, 0x1162000, GspAbiVersion::R620)
            .unwrap();
        assert_eq!(layout.heap_size, 169 << 20);
        assert_eq!(layout.wpr2_addr - layout.nonwpr_addr, 1 << 20);
        assert!(layout.fb_size - layout.nonwpr_addr <= 256 << 20);
    }

    #[test]
    fn r620_queue_allocation_and_rmargs_match_the_firmware_layout() {
        let queues = Queues::with_status_size(0x40000, 0x80000);
        assert_eq!(queues.ptes, 193);
        assert_eq!(queues.total_bytes(), 0xc1000);
        assert_eq!((queues.count, queues.status_count), (63, 127));
        let mut shared = vec![0; 0x2000];
        queues
            .write_headers_abi(&mut shared, 0x8000, GspAbiVersion::R620)
            .unwrap();
        let header = &shared[0x1000..0x1020];
        assert_eq!(rd32(header, 0), Ok(2));
        assert_eq!(rd32(header, 16), Ok(0x1000));
        assert_eq!(&header[20..], &[0; 12]);
        let mut args = [0; 0xc8];
        queues
            .write_rm_args_620(&mut args, 0x8000, 0x6000, 0x4000, 0x201000)
            .unwrap();
        assert_eq!(&args[..8], b"GSP \xc8\x00\x00\x00");
        assert_eq!(rd64(&args, 0x18), Ok(0x8000));
        assert_eq!(rd64(&args, 0x20), Ok(0x1000));
        assert_eq!(rd64(&args, 0x28), Ok(0x41000));
        assert_eq!(rd32(&args, 0x30), Ok(24));
        assert_eq!(rd32(&args, 0x44), Ok(193));
        assert_eq!(rd64(&args, 0x88), Ok(0x6000));
        assert_eq!(rd64(&args, 0x90), Ok(GSP_PAGE));
        assert_eq!(rd64(&args, 0x98), Ok(0x4000));
        assert_eq!(rd64(&args, 0xa0), Ok(0x201000));
    }

    #[test]
    fn booters_parse_as_on_the_rtx_3090() {
        let b = parse_booter(include_bytes!("ucode/booter_load_ga102.bin")).unwrap();
        assert_eq!(b.data_off, 0x378);
        assert_eq!(b.ucode.image_len, 0xec00);
        assert_eq!((b.ucode.imem_base_img, b.ucode.imem_size), (0x100, 0x8900));
        assert_eq!((b.ucode.dmem_base_img, b.ucode.dmem_size), (0x8a00, 0x6200));
        assert_eq!((b.ucode.sig_base_img, b.ucode.dmem_sign), (0x8a10, 0x10));
        assert_eq!((b.ucode.sig_count, b.ucode.sig_size), (2, 384));
        assert_eq!(
            (b.ucode.fuse_ver, b.ucode.engine_id, b.ucode.ucode_id),
            (1, 1, 3)
        );
        assert_eq!(b.ucode.fuse_register().unwrap(), 0x824148);
        // the fuse read 1 on the card: signature 0
        assert_eq!(b.ucode.signature_index(1).unwrap(), 0);
        let u = parse_booter(include_bytes!("ucode/booter_unload_ga102.bin")).unwrap();
        assert_eq!(
            (
                u.ucode.imem_size,
                u.ucode.dmem_base_img,
                u.ucode.sig_base_img
            ),
            (0x4f00, 0x5000, 0x5010)
        );
    }

    #[test]
    fn truncated_booters_are_refused() {
        let full = include_bytes!("ucode/booter_load_ga102.bin");
        for len in [0usize, 8, 0x20, 0x340, 0x356, 0x1000] {
            assert!(parse_booter(&full[..len]).is_err(), "len {len:#x}");
        }
    }

    #[test]
    fn fwsec_signature_follows_the_fuse() {
        // the RTX 3090's FWSEC: versions 0x7, three signatures, fuse 0x3 -> signature 2
        let u = HsUcode {
            engine_id: 0x400,
            ucode_id: 9,
            fuse_ver: 7,
            sig_count: 3,
            ..HsUcode::default()
        };
        assert_eq!(u.fuse_register().unwrap(), 0x8241c0 + 8 * 4);
        assert_eq!(u.signature_index(3).unwrap(), 2);
        assert_eq!(u.signature_index(0).unwrap(), 0);
        assert!(u.signature_index(0xff).is_err());
    }

    #[test]
    fn fb_layout_matches_the_rtx_3090() {
        let mut l = fb_layout(24576, 1).unwrap();
        assert_eq!((l.vga_addr, l.vga_size), (0x5_fff0_0000, 0x10_0000));
        assert_eq!(l.frts_addr, 0x5_ffe0_0000);
        l.place_wpr2(0x6000, 74_985_472).unwrap();
        assert_eq!(l.boot_addr, 0x5_ffdf_a000);
        assert_eq!(l.elf_addr, 0x5_fb67_0000);
        assert_eq!((l.heap_addr, l.heap_size), (0x5_f350_0000, 0x810_0000));
        assert_eq!(l.wpr2_addr, 0x5_f340_0000);
        assert_eq!(l.nonwpr_addr, 0x5_f330_0000);
        assert!(fb_layout(0xbadf_5040, 1).is_err());
    }

    #[test]
    fn queues_match_the_boot_logs() {
        let q = Queues::new(0x4_0000);
        assert_eq!(
            (q.ptes, q.cmdq, q.msgq, q.count),
            (129, 0x1000, 0x41000, 63)
        );
        let mut shm = vec![0u8; q.total_bytes() as usize];
        q.write_headers(&mut shm, 0x1000_0000).unwrap();
        assert_eq!(rd64(&shm, 8 * 128).unwrap(), 0x1000_0000 + 128 * 0x1000);
        assert_eq!(rd32(&shm, 0x1000 + 12).unwrap(), 63);
        assert_eq!(rd32(&shm, 0x1000 + 24).unwrap(), 0x20);
    }

    #[test]
    fn elements_checksum_to_zero() {
        let mut buf = vec![0u8; 2 * 0x1000];
        buf[ELEMENT_HEADER_BYTES + RPC_HEADER_BYTES] = 0x5a;
        let len = frame_element(&mut buf, function::GSP_RM_CONTROL, 0x10, 7, 3).unwrap();
        assert_eq!(len, 0x1000);
        let mut sum = 0u64;
        for i in 0..len / 8 {
            sum ^= rd64(&buf, i * 8).unwrap();
        }
        // with the folded checksum in, the 32-bit fold of the whole element is 0
        assert_eq!((sum >> 32) as u32 ^ sum as u32, 0);
        let r = RpcReply::parse(&buf[ELEMENT_HEADER_BYTES..]).unwrap();
        assert_eq!((r.function, r.sequence, r.payload_len()), (76, 7, 0x10));
        assert!(frame_element(&mut buf, 76, MAX_RPC_PAYLOAD + 1, 0, 0).is_err());
    }

    #[test]
    fn registry_layout() {
        let mut out = [0u8; 256];
        let n = write_registry(&mut out).unwrap();
        assert_eq!(rd32(&out, 0).unwrap() as usize, n);
        assert_eq!(rd32(&out, 8).unwrap(), 56);
        assert_eq!(&out[56..76], b"RMSecBusResetEnable\0");
    }

    fn rom_with_fwsec() -> Vec<u8> {
        // image 0 (64 KiB, last), BIT at 0x200 with a 'p' v2 entry -> falcon table at 0x300 -> app 0x85 -> desc 0x400
        let mut rom = vec![0u8; 0x1_0000];
        wr16(&mut rom, 0, 0xaa55).unwrap();
        wr16(&mut rom, 0x18, 0x40).unwrap();
        wr16(&mut rom, 0x40 + 0x10, 0x80).unwrap(); // 0x80 x 512 = 64 KiB
        rom[0x40 + 0x15] = 0x80;
        rom[0x200..0x205].copy_from_slice(&[0xff, 0xb8, b'B', b'I', b'T']);
        rom[0x209] = 6;
        rom[0x20a] = 1;
        rom[0x20c] = b'p';
        rom[0x20d] = 2;
        wr16(&mut rom, 0x20e, 4).unwrap();
        wr16(&mut rom, 0x210, 0x280).unwrap();
        wr32(&mut rom, 0x280, 0x300).unwrap();
        rom[0x301] = 4;
        rom[0x302] = 6;
        rom[0x303] = 1;
        rom[0x304] = 0x85;
        wr32(&mut rom, 0x306, 0x400).unwrap();
        rom
    }

    #[test]
    fn fwsec_is_found_and_bounded() {
        let rom = rom_with_fwsec();
        let v = find_fwsec(&rom).unwrap();
        assert_eq!((v.image0_size, v.desc), (0x1_0000, 0x400));
        // a ROM cut inside the BIT entries or the falcon table is refused, not read past
        for len in [0x206usize, 0x20f, 0x282, 0x305, 0x308] {
            assert!(find_fwsec(&rom[..len]).is_err(), "len {len:#x}");
        }
    }

    #[test]
    fn fwsec_dmem_patch_checks_the_command_block() {
        let mut dmem = vec![0u8; 0x800];
        // interface table at 0x100: version 1, header 4, entry 8, two entries, DMEMMAPPER at 0x200
        dmem[0x100..0x104].copy_from_slice(&[1, 4, 8, 2]);
        wr32(&mut dmem, 0x104, 4).unwrap();
        wr32(&mut dmem, 0x108, 0x200).unwrap();
        wr32(&mut dmem, 0x10c, 0x99).unwrap(); // second entry, not the mapper
        wr32(&mut dmem, 0x110, 0x300).unwrap();
        // no mapper signature is written: 620 never reads one
        wr32(&mut dmem, 0x208, 0x7c0).unwrap();
        assert_eq!(
            patch_fwsec_dmem(&mut dmem, 0x100, FWSEC_CMD_SB, 0).unwrap(),
            0x7c0
        );
        assert!(patch_fwsec_dmem(&mut dmem, 0x100, FWSEC_CMD_FRTS, 0x5_ffe0_0000).is_ok());
        assert_eq!(rd32(&dmem, 0x7c0 + 32).unwrap(), 0x5ffe00);
        assert_eq!(rd32(&dmem, 0x7c0 + 36).unwrap(), 0x100); // 1 MiB in 4 KiB units

        // 620 bounds the command by the last entry's dmemOffset, not by the buffer
        wr32(&mut dmem, 0x110, 0x7e0).unwrap();
        assert!(patch_fwsec_dmem(&mut dmem, 0x100, FWSEC_CMD_FRTS, 0).is_err());
        wr32(&mut dmem, 0x110, 0x300).unwrap();
        // a command buffer that does not fit is refused
        wr32(&mut dmem, 0x208, 0x7e0).unwrap();
        assert!(patch_fwsec_dmem(&mut dmem, 0x100, FWSEC_CMD_FRTS, 0).is_err());
        // one interface entry is too few, and a table past the end is refused
        dmem[0x103] = 1;
        assert!(patch_fwsec_dmem(&mut dmem, 0x100, FWSEC_CMD_SB, 0).is_err());
        assert!(patch_fwsec_dmem(&mut dmem, 0x7fe, FWSEC_CMD_SB, 0).is_err());
    }

    #[test]
    fn radix3_of_the_ga10x_image() {
        let r = Radix3::new(74_985_472).unwrap();
        assert_eq!((r.image_pages, r.l2_pages), (18307, 36));
        let mut t = vec![0u8; r.table_bytes() as usize];
        r.write_upper(&mut t, 0x10_0000).unwrap();
        assert_eq!(rd64(&t, 0).unwrap(), 0x10_1000);
        assert_eq!(rd64(&t, 0x1000 + 35 * 8).unwrap(), 0x10_0000 + 37 * 0x1000);
    }

    #[test]
    fn parse_riscv_bootloader_handles_nvfw_bin_hdr_and_raw() {
        let mut blob = vec![0u8; 0x6c + 0x5000];
        let total_len = blob.len() as u32;
        wr32(&mut blob, 0, 0x10de).unwrap();
        wr32(&mut blob, 4, 1).unwrap();
        wr32(&mut blob, 8, total_len).unwrap();
        wr32(&mut blob, 12, 0x18).unwrap(); // hdr_off
        wr32(&mut blob, 16, 0x6c).unwrap(); // data_off
        wr32(&mut blob, 20, 0x5000).unwrap(); // data_len
        wr32(&mut blob, 0x18, 5).unwrap(); // RM_RISCV_UCODE_DESC version 5
        wr32(&mut blob, 0x18 + 0x20, 0x0).unwrap(); // manifest_offset
        wr32(&mut blob, 0x18 + 0x28, 0x800).unwrap(); // data_offset
        wr32(&mut blob, 0x18 + 0x30, 0x4800).unwrap(); // code_offset
        blob[0x6c] = 0xab;
        let (img, code, data, manifest) = parse_riscv_bootloader(&blob).unwrap();
        assert_eq!(img.len(), 0x5000);
        assert_eq!(img[0], 0xab);
        assert_eq!((code, data, manifest), (0x4800, 0x800, 0x0));

        // Truncated nvfw_bin_hdr must fail with Truncated rather than falling back to raw.
        assert_eq!(parse_riscv_bootloader(&blob[..12]), Err(Error::Truncated));

        let raw = [0x11u8, 0x22, 0x33, 0x44];
        let (img2, c2, d2, m2) = parse_riscv_bootloader(&raw).unwrap();
        assert_eq!(img2, &raw);
        assert_eq!((c2, d2, m2), (0, 0, 0));
    }

    #[test]
    fn system_info_and_ga100_fb_layout_match_multi_gen() {
        use crate::gpu::gsp_boot::GspFirmwareChipFamily;
        assert_eq!(
            pci_config_mirror_for_family(GspFirmwareChipFamily::Tu10x),
            (0x08_8000, 0x1000)
        );
        assert_eq!(
            pci_config_mirror_for_family(GspFirmwareChipFamily::Gh100),
            (0x09_2000, 0x1000)
        );
        assert_eq!(
            pci_config_mirror_for_family(GspFirmwareChipFamily::Gb20x),
            (0, 0)
        );

        let ga100 = fb_layout_for_family(40960, 1, false).unwrap();
        assert_eq!(ga100.frts_size, 0);

        let mut buf = vec![0u8; SYSTEM_INFO_BYTES];
        let s = SystemInfo {
            bdf: (1u64 << 32) | (0xb3 << 8) | 2,
            pci_config_mirror_base: 0x09_2000,
            pci_config_mirror_size: 0x1000,
            behind_bridge: true,
            flr_supported: true,
            bar0_64b: true,
            is_passthru: true,
            link_cap: 0x0043_f104,
            host_page_size: 4096,
            ..SystemInfo::default()
        };
        write_system_info(&mut buf, &s).unwrap();
        assert_eq!(rd64(&buf, 0x20).unwrap(), s.bdf);
        assert_eq!(rd32(&buf, 0x50).unwrap(), 0x09_2000);
        assert_eq!(rd32(&buf, 0x54).unwrap(), 0x1000);
        assert_eq!(rd64(&buf, 0x70).unwrap(), 1);
        assert_eq!(buf[0x7c], 1);
        assert_eq!(buf[0x7d], 1);
        assert_eq!(buf[0x7e], 1);
        assert_eq!(buf[0x34a], 1);
        assert_eq!(rd32(&buf, 0x384).unwrap(), 0x0043_f104);
    }

    #[test]
    fn main_ctx_buffer_size_includes_subctx_headers() {
        // AD107 (RTX 4060): 0x20800a32 engine[0]=0x9d800, max_subctx=64, per_subctx_header=true
        // -> align_up(0x9d800, 4K) + 64 * 4K = 0x9e000 + 0x40000 = 0xde000.
        assert_eq!(main_ctx_buffer_size(0x9_d800, 64, true), 0xde000);
        // GA102 (RTX 3090): 0x156000 + 64 * 4K = 0x196000.
        assert_eq!(main_ctx_buffer_size(0x15_6000, 64, true), 0x19_6000);
        // Without per-subcontext header support, keep the raw base size.
        assert_eq!(main_ctx_buffer_size(0x9_d800, 64, false), 0x9_d800);
    }

    #[test]
    fn frame_element_abi_r580_is_frame_element() {
        let payload = [0x11u8, 0x22, 0x33, 0x44];
        let mut abi_buf = vec![0u8; MAX_ELEMENT_BYTES];
        let mut plain = vec![0u8; MAX_ELEMENT_BYTES];
        let abi_len =
            frame_element_abi(&mut abi_buf, 76, &payload, 7, 3, GspAbiVersion::R580).unwrap();
        zero(&mut plain[..GSP_PAGE as usize]);
        copy(
            &mut plain[ELEMENT_HEADER_BYTES + RPC_HEADER_BYTES..][..payload.len()],
            &payload,
        );
        let plain_len = frame_element(&mut plain, 76, payload.len(), 7, 3).unwrap();
        assert_eq!(abi_len, plain_len);
        assert_eq!(&abi_buf[..abi_len], &plain[..plain_len]);
        assert_eq!(
            element_header_bytes(GspAbiVersion::R580),
            ELEMENT_HEADER_BYTES
        );
    }

    #[test]
    fn frame_element_abi_r620_writes_mctp_nvdm_and_round_trips() {
        // The payload `GSP_SET_SYSTEM_INFO` carries is 0x3a8 bytes; it must survive framing unchanged.
        let payload = vec![0xa5u8; 0x3a8];
        let mut buf = vec![0u8; MAX_ELEMENT_BYTES];
        let len = frame_element_abi(&mut buf, 72, &payload, 5, 0, GspAbiVersion::R620).unwrap();
        // 18-byte MCTP+NVDM header + 32-byte RPC header + payload, not page padded.
        assert_eq!(
            len,
            MSG_ELEM_HDR_620_NO_ENC + RPC_HEADER_BYTES + payload.len()
        );
        assert_eq!(rd32(&buf, 0).unwrap(), MCTP_MAGIC);
        let (ty, rpc, got) = super::super::gsp_rpc::unpack_message_620(&buf[..len], false).unwrap();
        assert_eq!(ty, NVDM_TYPE_RM_RPC);
        assert_eq!(rpc.function, 72);
        assert_eq!(rpc.sequence, 5);
        assert_eq!(got, &payload[..]);
    }

    #[test]
    fn parse_reply_abi_reads_each_framing() {
        let payload = [0x5au8; 16];
        for abi in [GspAbiVersion::R580, GspAbiVersion::R620] {
            let mut buf = vec![0u8; MAX_ELEMENT_BYTES];
            let len = frame_element_abi(&mut buf, 65, &payload, 9, 2, abi).unwrap();
            let reply = parse_reply_abi(&buf[..len], abi).expect("reply parses");
            assert_eq!(reply.function, 65);
            assert_eq!(reply.sequence, 9);
            assert_eq!(reply.payload_len(), payload.len());
            let pages = element_pages(&buf, abi).unwrap();
            assert_eq!(pages, len.div_ceil(GSP_PAGE as usize) as u32);
        }
    }

    #[test]
    fn r620_reply_rejects_lengths_that_disagree_with_its_element_header() {
        let payload = [0x5au8; 16];
        let mut buf = vec![0u8; MAX_ELEMENT_BYTES];
        let len = frame_element_abi(&mut buf, 65, &payload, 9, 2, GspAbiVersion::R620).unwrap();
        let rpc_len = (RPC_HEADER_BYTES + payload.len()) as u32;
        assert!(parse_reply_abi(&buf[..len], GspAbiVersion::R620).is_ok());
        // The NVDM declaration no longer holds the RPC its header claims.
        let mut short_nvdm = buf.clone();
        short_nvdm[0x10..0x14].copy_from_slice(&(rpc_len - 4).to_le_bytes());
        assert!(parse_reply_abi(&short_nvdm[..len], GspAbiVersion::R620).is_err());
        // The MCTP declaration no longer holds the element header and its NVDM.
        let mut short_mctp = buf.clone();
        short_mctp[4..8].copy_from_slice(&(MSG_ELEM_HDR_620_NO_ENC as u32).to_le_bytes());
        assert!(parse_reply_abi(&short_mctp[..len], GspAbiVersion::R620).is_err());
    }

    #[test]
    fn r620_payload_limit_is_one_header_smaller_than_r580() {
        assert_eq!(
            max_rpc_payload(GspAbiVersion::R620),
            max_rpc_payload(GspAbiVersion::R580) + ELEMENT_HEADER_BYTES - MSG_ELEM_HDR_620_NO_ENC
        );
        let mut buf = vec![0u8; MAX_ELEMENT_BYTES];
        let too_big = vec![0u8; max_rpc_payload(GspAbiVersion::R620) + 1];
        assert!(frame_element_abi(&mut buf, 76, &too_big, 0, 0, GspAbiVersion::R620).is_err());
    }
}
