//! GMCAPI framing and the NVKV system-info encoder for the R620 boot path.
//!
//! NVIDIA 620.73.04 source read directly (not decompiled):
//! - `interface/gmcapi/gmcapi_base.h`: the 40-byte `GMCAPI_HEADER` — `command` at 0, `size` at 4,
//!   `sequence` at 8, the request/response union at 16, `reserved[5]` at 20, `data` at 40; the
//!   `0xFFFFFF` command-id mask and the `0x01000000` response flag.
//! - `src/kernel/gpu/gpu.c` `gpuSendGmcRpc_KERNEL`: fills the header
//!   (`command`, `size = inParamSize`, `sequence`, `request.max_response_size`) and sends it as
//!   `NVDM_TYPE_GMCAPI` (0x26), payload directly after the header.
//! - `inc/libraries/nvkv/nvkv.h`: the key/value instruction format and its encoding helpers.
//! - `interface/gmcapi/gmcapi_system_info.h`: the `NVGMC_SI_*` keys.
//! - `src/kernel/gpu/gsp/kernel_gsp.c` `_kgspEncodeSystemInfo` / `kgspSendInitRpcs_IMPL`: which keys
//!   in which order, and `GMCAPI_CMD_GSP_INIT` carrying `sizeof(NvU64) * count` bytes of them.
//!
//! Zero-allocation and `no_std`, like the rest of the wire code in this crate.
use crate::gpu::ga10x_gsp::{Error, Result};

/// `sizeof(GMCAPI_HEADER)` — `ct_assert`ed at 40 in `gmcapi_impl.c`.
pub const HEADER_BYTES: usize = 40;
/// `GMCAPI_HEADER_COMMAND_ID_MASK`.
pub const COMMAND_ID_MASK: u32 = 0x00ff_ffff;
/// `GMCAPI_HEADER_COMMAND_FLAGS_MASK`.
pub const COMMAND_FLAGS_MASK: u32 = 0xff00_0000;
/// `GMCAPI_HEADER_COMMAND_FLAGS_RESPONSE`.
pub const COMMAND_FLAG_RESPONSE: u32 = 0x0100_0000;
/// `GMCAPI_CMD_GSP_INIT` (`gmcapi_table.h`): one command carrying the encoded system info in and the
/// GSP static info out, replacing `GSP_SET_SYSTEM_INFO` + `INIT_DONE` + `GET_GSP_STATIC_INFO`.
pub const CMD_GSP_INIT: u32 = 0x0001_0001;
/// `GMCAPI_CMD_GSP_SUSPEND`.
pub const CMD_GSP_SUSPEND: u32 = 0x0001_0004;

/// `GMCAPI_HEADER_COMMAND_ID(cmd)`.
pub const fn command_id(command: u32) -> u32 {
    command & COMMAND_ID_MASK
}

/// True when a received command word is a response (`GMCAPI_HEADER_COMMAND_FLAGS_RESPONSE`).
pub const fn is_response(command: u32) -> bool {
    command & COMMAND_FLAG_RESPONSE != 0
}

/// `encodedSystemInfoKeyLimit = 65536 / sizeof(NvU64)`: the NVKV word budget `kgspSendInitRpcs_IMPL`
/// allocates.
pub const SYSTEM_INFO_MAX_WORDS: usize = 65536 / 8;
/// `maxStaticInfoDataSize` in `kgspSendInitRpcs_IMPL` (48 KiB): the response budget passed to
/// `gmcapiCommand` for `GMCAPI_CMD_GSP_INIT`.
pub const STATIC_INFO_MAX_BYTES: u32 = 48 * 1024;
/// `sizeof(GMCAPI_NONE)`: any request at or above this size is refused
/// (`NV_ERR_GMCAPI_REQUEST_SIZE_TOO_LARGE`).
pub const NONE_TYPE_BYTES: usize = 0x1000_0000;

// NVKV opcodes (`nvkv.h`).
/// `NVKV_OPCODE_IMM32`: one key, 32-bit value inside the instruction word.
pub const NVKV_OPCODE_IMM32: u64 = 0x0;
/// `NVKV_OPCODE_SEQ32`: sequential keys, 32-bit values.
pub const NVKV_OPCODE_SEQ32: u64 = 0x1;
/// `NVKV_OPCODE_SEQ64`: sequential keys, 64-bit values.
pub const NVKV_OPCODE_SEQ64: u64 = 0x2;
/// `NVKV_OPCODE_ARRAY8`: one key, an array of bytes (what strings use).
pub const NVKV_OPCODE_ARRAY8: u64 = 0x3;
/// `NVKV_OPCODE_ARRAY32`.
pub const NVKV_OPCODE_ARRAY32: u64 = 0x4;

/// `NVGMC_SI_*` keys emitted by `_kgspEncodeSystemInfo`.
pub mod si_key {
    pub const PCI_DEVICE_ID: u16 = 0x0001;
    pub const PCI_SUB_DEVICE_ID: u16 = 0x0002;
    pub const PCI_REVISION_ID: u16 = 0x0003;
    pub const PCI_CONFIG_MIRROR_BASE: u16 = 0x0010;
    pub const PCI_CONFIG_MIRROR_SIZE: u16 = 0x0011;
    pub const PCIE_ATOMICS_CPL_DEV_CAP_MASK: u16 = 0x0020;
    pub const CHIPSET_L1SS_ENABLE: u16 = 0x0031;
    pub const PCIE_POWER_CONTROL_VALUE: u16 = 0x0050;
    pub const HOST_ARCH: u16 = 0x0070;
    pub const HOST_OS_TYPE: u16 = 0x0071;
    pub const PCIE_LINK_CAP: u16 = 0x0052;
    pub const HOST_PAGE_SIZE: u16 = 0x0078;
    pub const DEFAULT_TIMEOUT_US_VGPU: u16 = 0x00a0;
    pub const DEFAULT_TIMEOUT_US_GRAPHICS_MODE: u16 = 0x00a1;
    pub const DEFAULT_TIMEOUT_US_COMPUTE_MODE: u16 = 0x00a2;
    pub const PCIE_FLAGS: u16 = 0x1000;
    pub const PLATFORM_FLAGS: u16 = 0x1001;
    pub const FEATURE_FLAGS: u16 = 0x1002;
    pub const VF_FLAGS: u16 = 0x1003;
    pub const GPU_PHYS_ADDR: u16 = 0x1010;
    pub const GPU_PHYS_FB_ADDR: u16 = 0x1011;
    pub const GPU_PHYS_INST_ADDR: u16 = 0x1012;
    pub const GPU_PHYS_IO_ADDR: u16 = 0x1013;
    pub const NV_DOMAIN_BUS_DEVICE_FUNC: u16 = 0x1020;
    pub const PCIE_ATOMICS_OP_MASK: u16 = 0x1030;
    pub const CONSOLE_MEM_SIZE: u16 = 0x1031;
    pub const MAX_USER_VA: u16 = 0x1032;
    pub const SYS_TIMER_OFFSET_NS: u16 = 0x1040;
    pub const KERNEL_DRIVER_NAME: u16 = 0x1100;
    pub const KERNEL_DRIVER_VERSION_STRING: u16 = 0x1101;
    pub const KERNEL_DRIVER_CHANGELIST: u16 = 0x1102;
    pub const UNSTABLE_INTERFACE_SUPPORT: u16 = 0x1110;
    pub const REGKEY_NAME: u16 = 0x3070;
    pub const REGKEY_VALUE_U32: u16 = 0x3071;
}

/// `NVGMC_SI_HOST_ARCH_*`.
pub mod host_arch {
    pub const NONE: u32 = 0;
    pub const X86_64: u32 = 1;
    pub const PPC64LE: u32 = 2;
    pub const ARM: u32 = 3;
    pub const AARCH64: u32 = 4;
    pub const RISCV64: u32 = 5;

    /// `gmcapiOorArchRmToGmcapi` for the RM OOR architecture codes: x86_64 is 0, so the RM value
    /// plus one is the GMCAPI value for the architectures both sides share.
    pub const fn from_rm_oor(oor_arch: u8) -> u32 {
        match oor_arch {
            0 => X86_64,
            1 => PPC64LE,
            2 => AARCH64,
            _ => NONE,
        }
    }
}

/// `NVGMC_SI_HOST_OS_TYPE_*`.
pub mod host_os_type {
    pub const OTHER: u32 = 0;
    pub const UNIX: u32 = 1;
    pub const WINDOWS: u32 = 2;
}

/// `NVGMC_SI_UNSTABLE_INTERFACE_SUPPORT_*` bits: `_kgspEncodeSystemInfo` always sets both.
pub const UNSTABLE_INTERFACE_RPC: u32 = 1 << 0;
pub const UNSTABLE_INTERFACE_EVENTS: u32 = 1 << 1;

// `NVGMC_SI_PCIE_FLAGS_*` bit positions (`gmcapi_system_info.h`).
pub mod pcie_flags {
    pub const GPU_BEHIND_BRIDGE: u64 = 1 << 0;
    pub const FLR_SUPPORTED: u64 = 1 << 1;
    pub const BAR0_64BIT: u64 = 1 << 2;
    pub const MNOC_AVAILABLE: u64 = 1 << 3;
    pub const UPSTREAM_L0S_UNSUPPORTED: u64 = 1 << 4;
    pub const UPSTREAM_L1_UNSUPPORTED: u64 = 1 << 5;
    pub const UPSTREAM_L1_POR_SUPPORTED: u64 = 1 << 6;
    pub const UPSTREAM_L1_POR_MOBILE_ONLY: u64 = 1 << 7;
    pub const POWER_CONTROL_PRESENT: u64 = 1 << 8;
    pub const CXL_DEVICE: u64 = 1 << 9;
    pub const UPSTREAM_ADDRESS_VALID: u64 = 1 << 10;
}

/// `NVGMC_SI_PLATFORM_FLAGS_*` bit positions.
pub mod platform_flags {
    pub const SYSTEM_HAS_MUX: u64 = 1 << 0;
    pub const IS_PASSTHRU: u64 = 1 << 1;
    pub const IS_PRIMARY: u64 = 1 << 2;
    pub const IS_GRID_BUILD: u64 = 1 << 3;
    pub const S0IX_SUPPORT: u64 = 1 << 4;
    pub const GSP_NOCAT_ENABLED: u64 = 1 << 5;
    pub const ENABLE_DYN_GRAN_PAGE_ARRAYS: u64 = 1 << 6;
    pub const RESERVE_ZERO_FB_ADDR_AS_REGION: u64 = 1 << 7;
}

/// `NVGMC_SI_FEATURE_FLAGS_*` bit positions.
pub mod feature_flags {
    pub const UNIX_HDMI_FRL_COMPLIANCE: u64 = 1 << 0;
    pub const PRESERVE_VIDEO_MEM_ALLOCS: u64 = 1 << 1;
    pub const TDR_EVENT_SUPPORTED: u64 = 1 << 2;
    pub const STRETCH_VBLANK_CAPABLE: u64 = 1 << 3;
    pub const CLOCK_BOOST_SUPPORTED: u64 = 1 << 4;
    pub const IS_CMC_BASED_HWS: u64 = 1 << 5;
    pub const WINDOW_CHANNEL_ALWAYS_MAPPED: u64 = 1 << 6;
    pub const TDISP_ENABLED: u64 = 1 << 7;
    pub const DEFAULT_CHANNEL_INTERLEAVED_SCHED: u64 = 1 << 8;
}

/// `NVGMC_SI_VF_FLAGS_*` bit positions.
pub mod vf_flags {
    pub const BAR0_64BIT: u64 = 1 << 0;
    pub const BAR1_64BIT: u64 = 1 << 1;
    pub const BAR2_64BIT: u64 = 1 << 2;
}

/// `NVKV_KEY_COUNT` / `NVKV_KEY_IMM32` with index 0: `opcode | index | key | count/immediate`.
const fn instruction(opcode: u64, key: u16, count_or_imm: u64) -> u64 {
    (opcode << 28) | ((key as u64) & 0xffff) | (count_or_imm << 32)
}

/// NVKV writer over a fixed `NvU64` buffer, mirroring `NVKVContext`.
///
/// Like NVIDIA's helpers it always advances the write index, even past the limit, and drops the
/// stores that do not fit; the caller compares the final index against its limit to detect overflow
/// (`NV_ERR_BUFFER_TOO_SMALL`).
pub struct Nvkv<'a> {
    out: &'a mut [u64],
    at: usize,
}

impl<'a> Nvkv<'a> {
    pub fn new(out: &'a mut [u64]) -> Self {
        Self { out, at: 0 }
    }

    /// Number of words this encoder has produced, including any dropped past the limit.
    pub const fn len(&self) -> usize {
        self.at
    }

    pub const fn is_empty(&self) -> bool {
        self.at == 0
    }

    fn put(&mut self, word: u64) {
        if self.at < self.out.len() {
            self.out[self.at] = word;
        }
        self.at += 1;
    }

    /// `nvkvSetImm32`: one key with a 32-bit value in the instruction word.
    pub fn imm32(&mut self, key: u16, value: u32) {
        self.put(instruction(NVKV_OPCODE_IMM32, key, u64::from(value)));
    }

    /// `nvkvSetSeq32_*`: sequential keys (stride 1) with 32-bit values, packed two per word.
    pub fn seq32(&mut self, key: u16, values: &[u32]) {
        self.put(instruction(NVKV_OPCODE_SEQ32, key, values.len() as u64));
        let mut i = 0;
        while i < values.len() {
            let lo = u64::from(values[i]);
            let hi = values.get(i + 1).copied().map_or(0, u64::from);
            self.put(lo | (hi << 32));
            i += 2;
        }
    }

    /// `nvkvSetSeq64_*`: sequential keys with 64-bit values, one word each.
    pub fn seq64(&mut self, key: u16, values: &[u64]) {
        self.put(instruction(NVKV_OPCODE_SEQ64, key, values.len() as u64));
        for v in values {
            self.put(*v);
        }
    }

    /// `nvkvSetArray32`: one key with an array of 32-bit values, padded to a word boundary.
    pub fn array32(&mut self, key: u16, values: &[u32]) {
        self.put(instruction(NVKV_OPCODE_ARRAY32, key, values.len() as u64));
        let mut i = 0;
        while i < values.len() {
            let lo = u64::from(values[i]);
            let hi = values.get(i + 1).copied().map_or(0, u64::from);
            self.put(lo | (hi << 32));
            i += 2;
        }
    }

    /// `nvkvSetString8`: a NUL-terminated string as an ARRAY8 whose count includes the terminator,
    /// zero-padded to a word boundary (padding starts at the terminator, so it is all zeros).
    pub fn string8(&mut self, key: u16, text: &[u8]) {
        let size = text.len() + 1; // the closed driver always sends the terminator in the count
        self.put(instruction(NVKV_OPCODE_ARRAY8, key, size as u64));
        let mut i = 0;
        while i < size {
            let mut word = 0u64;
            for byte in 0..8 {
                let idx = i + byte;
                if idx >= size {
                    break;
                }
                let b = text.get(idx).copied().unwrap_or(0);
                word |= u64::from(b) << (byte * 8);
            }
            self.put(word);
            i += 8;
        }
    }
}

/// Everything `_kgspEncodeSystemInfo` takes from GPU/RM state that this driver knows at boot.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SystemInfo<'a> {
    pub pci_device_id: u32,
    pub pci_sub_device_id: u32,
    pub pci_revision_id: u32,
    pub gpu_phys_addr: u64,
    pub gpu_phys_fb_addr: u64,
    pub gpu_phys_inst_addr: u64,
    pub gpu_phys_io_addr: u64,
    /// `domain << 32 | bus << 8 | device`, as encoded by NVIDIA's Linux RM.
    pub domain_bus_device_func: u64,
    pub host_arch: u32,
    pub host_os_type: u32,
    /// `kbifGetPciConfigSpacePriMirror`; absent on Blackwell+ (`NV_ERR_NO_SUCH_DOMAIN`), which is
    /// why the closed driver still emits the keys with zeros.
    pub pci_config_mirror: Option<(u32, u32)>,
    pub pcie: Option<PcieSystemInfo>,
    pub sys_timer_offset_ns: Option<u64>,
    pub console_mem_size: u64,
    pub max_user_va: u64,
    pub host_page_size: u32,
    pub timeout_us_vgpu: u32,
    pub timeout_us_graphics_mode: u32,
    pub timeout_us_compute_mode: u32,
    pub pcie_flags: u64,
    pub platform_flags: u64,
    pub feature_flags: u64,
    pub vf_flags: u64,
    pub driver_name: &'a [u8],
    pub driver_version: &'a [u8],
    pub driver_changelist: u32,
    pub registry_dwords: &'a [(&'a [u8], u32)],
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PcieSystemInfo {
    pub chipset_l1ss: u32,
    pub power_control: u32,
    pub device_control2: u32,
    pub link_cap: u32,
    pub atomics_op_mask: u64,
    pub atomics_completer_mask: u32,
}

/// `_kgspEncodeSystemInfo`: emits the keys in the closed driver's order and returns the word count.
///
/// A count greater than `out.len()` means the caller's buffer was too small
/// (`NV_ERR_BUFFER_TOO_SMALL` in the original).
pub fn encode_system_info(si: &SystemInfo<'_>, out: &mut [u64]) -> usize {
    let mut kv = Nvkv::new(out);

    kv.seq32(
        si_key::PCI_DEVICE_ID,
        &[si.pci_device_id, si.pci_sub_device_id, si.pci_revision_id],
    );
    kv.seq64(
        si_key::GPU_PHYS_ADDR,
        &[
            si.gpu_phys_addr,
            si.gpu_phys_fb_addr,
            si.gpu_phys_inst_addr,
            si.gpu_phys_io_addr,
        ],
    );
    kv.seq64(
        si_key::NV_DOMAIN_BUS_DEVICE_FUNC,
        &[si.domain_bus_device_func],
    );
    kv.seq32(si_key::HOST_ARCH, &[si.host_arch]);
    kv.seq32(si_key::HOST_OS_TYPE, &[si.host_os_type]);
    let (mirror_base, mirror_size) = si.pci_config_mirror.unwrap_or((0, 0));
    kv.seq32(si_key::PCI_CONFIG_MIRROR_BASE, &[mirror_base, mirror_size]);
    if let Some(pcie) = si.pcie {
        kv.seq32(si_key::CHIPSET_L1SS_ENABLE, &[pcie.chipset_l1ss]);
        kv.seq32(
            si_key::PCIE_POWER_CONTROL_VALUE,
            &[pcie.power_control, pcie.device_control2, pcie.link_cap],
        );
        kv.seq64(si_key::PCIE_ATOMICS_OP_MASK, &[pcie.atomics_op_mask]);
        kv.seq32(
            si_key::PCIE_ATOMICS_CPL_DEV_CAP_MASK,
            &[pcie.atomics_completer_mask],
        );
    }
    kv.seq64(
        si_key::CONSOLE_MEM_SIZE,
        &[si.console_mem_size, si.max_user_va],
    );
    kv.seq32(si_key::HOST_PAGE_SIZE, &[si.host_page_size]);
    kv.seq32(
        si_key::DEFAULT_TIMEOUT_US_VGPU,
        &[
            si.timeout_us_vgpu,
            si.timeout_us_graphics_mode,
            si.timeout_us_compute_mode,
        ],
    );
    if let Some(offset) = si.sys_timer_offset_ns {
        kv.seq64(si_key::SYS_TIMER_OFFSET_NS, &[offset]);
    }
    kv.seq64(
        si_key::PCIE_FLAGS,
        &[
            si.pcie_flags,
            si.platform_flags,
            si.feature_flags,
            si.vf_flags,
        ],
    );
    kv.string8(si_key::KERNEL_DRIVER_NAME, si.driver_name);
    kv.string8(si_key::KERNEL_DRIVER_VERSION_STRING, si.driver_version);
    kv.seq32(si_key::KERNEL_DRIVER_CHANGELIST, &[si.driver_changelist]);
    kv.seq32(
        si_key::UNSTABLE_INTERFACE_SUPPORT,
        &[UNSTABLE_INTERFACE_RPC | UNSTABLE_INTERFACE_EVENTS],
    );

    for &(name, value) in si.registry_dwords {
        kv.string8(si_key::REGKEY_NAME, name);
        kv.seq32(si_key::REGKEY_VALUE_U32, &[value]);
    }
    kv.len()
}

/// Writes a `GMCAPI_HEADER` followed by `payload` words, returning the byte length written.
///
/// Header fields follow `gpuSendGmcRpc_KERNEL`: `command`, `size = payload bytes`,
/// `sequence`, `request.max_response_size`, `reserved[5]` zeroed, then the payload.
pub fn write_message(
    out: &mut [u8],
    sequence: u64,
    command: u32,
    max_response_size: u32,
    payload: &[u64],
) -> Result<usize> {
    let payload_bytes = payload.len().checked_mul(8).ok_or(Error::BadLayout)?;
    if payload_bytes >= NONE_TYPE_BYTES {
        return Err(Error::BadLayout); // NV_ERR_GMCAPI_REQUEST_SIZE_TOO_LARGE
    }
    let payload_bytes = u32::try_from(payload_bytes).map_err(|_| Error::BadLayout)?;
    let total = HEADER_BYTES
        .checked_add(payload_bytes as usize)
        .ok_or(Error::BadLayout)?;
    if out.len() < total {
        return Err(Error::Truncated);
    }
    for b in out[..HEADER_BYTES].iter_mut() {
        *b = 0;
    }
    out[0..4].copy_from_slice(&command.to_le_bytes());
    out[4..8].copy_from_slice(&payload_bytes.to_le_bytes());
    out[8..16].copy_from_slice(&sequence.to_le_bytes());
    out[16..20].copy_from_slice(&max_response_size.to_le_bytes());
    for (i, word) in payload.iter().enumerate() {
        let off = HEADER_BYTES + i * 8;
        out[off..off + 8].copy_from_slice(&word.to_le_bytes());
    }
    Ok(total)
}

/// `NVGMC_SC_*` static-info keys the GSP returns in the `GMCAPI_CMD_GSP_INIT` reply, read from
/// `interface/gmcapi/gmcapi_gsp_config.h` (620.73.04).
pub mod sc_key {
    pub const FB_REGION_COUNT: u16 = 0x0010;
    pub const FB_REGION_FLAGS: u16 = 0x0012;
    pub const MISC_FEATURES: u16 = 0x1001;
    pub const FB_REGION_BASE: u16 = 0x1011;
    pub const FB_REGION_LIMIT: u16 = 0x1012;
    pub const FB_REGION_RESERVED: u16 = 0x1013;
    pub const GPU_GID_SHA1: u16 = 0x2002;
    pub const VBIOS_REVISION: u16 = 0x0052;
    pub const INTERNAL_CLIENT_HANDLE: u16 = 0x0ff0;
    pub const INTERNAL_DEVICE_HANDLE: u16 = 0x0ff1;
    pub const INTERNAL_SUBDEVICE_HANDLE: u16 = 0x0ff2;
    pub const FB_LENGTH: u16 = 0x1010;
    pub const BAR1_PDE_BASE: u16 = 0x1020;
    pub const BAR2_PDE_BASE: u16 = 0x1021;
    pub const VMMU_SEGMENT_SIZE: u16 = 0x1050;
    pub const WPR_LAYOUT_NON_WPR_HEAP_OFFSET: u16 = 0x1080;
    pub const WPR_LAYOUT_FRTS_OFFSET: u16 = 0x1081;
    pub const GPU_NAME_STRING: u16 = 0x2000;
    pub const GPU_SHORT_NAME_STRING: u16 = 0x2001;
}

/// One decoded NVKV value: the raw words plus the element count that applies to them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NvkvValue<'a> {
    /// `NVKV_OPCODE_IMM32`: the value was inside the instruction word.
    Imm32(u32),
    /// `NVKV_OPCODE_SEQ32`: `count` 32-bit values, two per word.
    Seq32 { words: &'a [u64], count: usize },
    /// `NVKV_OPCODE_SEQ64`: `count` 64-bit values, one per word.
    Seq64 { words: &'a [u64], count: usize },
    /// `NVKV_OPCODE_ARRAY8` and strings: `count` bytes, eight per word.
    Array8 { words: &'a [u64], count: usize },
    /// `NVKV_OPCODE_ARRAY32`: `count` 32-bit values, two per word.
    Array32 { words: &'a [u64], count: usize },
    /// `NVKV_OPCODE_ARRAY64`: `count` 64-bit values.
    Array64 { words: &'a [u64], count: usize },
}

impl NvkvValue<'_> {
    /// The 32-bit value at `i`, for the 32-bit forms.
    pub fn u32_at(&self, i: usize) -> Option<u32> {
        match *self {
            NvkvValue::Imm32(v) => (i == 0).then_some(v),
            NvkvValue::Seq32 { words, count } | NvkvValue::Array32 { words, count } => {
                if i >= count {
                    return None;
                }
                let w = *words.get(i / 2)?;
                Some(if i.is_multiple_of(2) {
                    w as u32
                } else {
                    (w >> 32) as u32
                })
            }
            _ => None,
        }
    }

    /// The 64-bit value at `i`, for the 64-bit forms.
    pub fn u64_at(&self, i: usize) -> Option<u64> {
        match *self {
            NvkvValue::Seq64 { words, count } | NvkvValue::Array64 { words, count } => {
                if i >= count {
                    return None;
                }
                words.get(i).copied()
            }
            _ => None,
        }
    }

    /// Copies an `ARRAY8` (or string) into `out` up to its first NUL, returning the byte count.
    pub fn copy_bytes(&self, out: &mut [u8]) -> usize {
        let (words, count) = match *self {
            NvkvValue::Array8 { words, count } => (words, count),
            _ => return 0,
        };
        let mut n = 0;
        for i in 0..count {
            let byte = (words[i / 8] >> ((i % 8) * 8)) as u8;
            if byte == 0 {
                break;
            }
            if let Some(slot) = out.get_mut(n) {
                *slot = byte;
            }
            n += 1;
        }
        n.min(out.len())
    }
}

/// Walks an NVKV buffer, calling `f(key, index, value)` for each entry in order.
///
/// Returns the number of instruction slots consumed; an unknown opcode or a value that runs past
/// `words` is an error, matching `nvkvDecode`'s refusal of malformed buffers.
pub fn decode<F>(words: &[u64], mut f: F) -> Result<usize>
where
    F: FnMut(u16, u16, NvkvValue<'_>),
{
    let mut at = 0usize;
    while at < words.len() {
        let instr = words[at];
        let opcode = (instr >> 28) & 0x0f;
        let index = ((instr >> 16) & 0x0fff) as u16;
        let key = (instr & 0xffff) as u16;
        let count = (instr >> 32) as usize;
        at += 1;
        // Words that follow the instruction (a 32-bit form packs two values per word).
        let follow = match opcode {
            NVKV_OPCODE_IMM32 => {
                f(key, index, NvkvValue::Imm32(count as u32));
                0
            }
            NVKV_OPCODE_SEQ32 => count.div_ceil(2),
            NVKV_OPCODE_SEQ64 => count,
            NVKV_OPCODE_ARRAY8 => count.div_ceil(8),
            NVKV_OPCODE_ARRAY32 => count.div_ceil(2),
            0x5 => count, // NVKV_OPCODE_ARRAY64
            _ => return Err(Error::Unsupported),
        };
        if follow > 0 {
            let end = at.checked_add(follow).ok_or(Error::Truncated)?;
            if end > words.len() {
                return Err(Error::Truncated);
            }
            let values = &words[at..end];
            let value = match opcode {
                NVKV_OPCODE_SEQ32 => NvkvValue::Seq32 {
                    words: values,
                    count,
                },
                NVKV_OPCODE_SEQ64 => NvkvValue::Seq64 {
                    words: values,
                    count,
                },
                NVKV_OPCODE_ARRAY8 => NvkvValue::Array8 {
                    words: values,
                    count,
                },
                NVKV_OPCODE_ARRAY32 => NvkvValue::Array32 {
                    words: values,
                    count,
                },
                _ => NvkvValue::Array64 {
                    words: values,
                    count,
                },
            };
            f(key, index, value);
            at = end;
        }
    }
    Ok(at)
}

/// The subset of `GspStaticConfigInfo` (`gsp_static_config.h`) this driver consumes after
/// `GMCAPI_CMD_GSP_INIT`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct GspStaticInfo {
    pub gpu_name_len: usize,
    pub fb_length: u64,
    pub bar1_pde_base: u64,
    pub bar2_pde_base: u64,
    pub vmmu_segment_size: u64,
    pub wpr_non_wpr_heap_offset: u64,
    pub wpr_frts_offset: u64,
    pub vbios_revision: u32,
    pub internal_client: u32,
    pub internal_device: u32,
    pub internal_subdevice: u32,
    pub client_heap: Option<(u64, u64)>,
    pub split_vas: bool,
    pub uuid: Option<[u8; 16]>,
    /// `key count` of the reply, i.e. how much of it was understood at all.
    pub entries: usize,
}

/// `_kgspDecodeGspStaticInfo`: parses a `GMCAPI_CMD_GSP_INIT` reply's NVKV payload.
///
/// `name_out` receives `NVGMC_SC_GPU_NAME_STRING` (NUL-terminated on the wire); unknown keys are
/// skipped, as the closed driver's handler does.
#[inline(never)]
pub fn decode_static_info(words: &[u64], name_out: &mut [u8]) -> Result<GspStaticInfo> {
    #[derive(Clone, Copy)]
    struct Region {
        base: u64,
        limit: u64,
        reserved: u64,
        flags: u32,
        present: u8,
    }
    let mut info = GspStaticInfo::default();
    let mut entries = 0usize;
    let mut region_count = 0;
    let mut regions = [Region {
        base: 0,
        limit: 0,
        reserved: 0,
        flags: 0,
        present: 0,
    }; 16];
    decode(words, |key, index, value| {
        entries += 1;
        // `SEQ32`/`SEQ64` name a starting key: value `i` belongs to `key + i`. That is how the boot request
        // encodes the PCI ids, the physical address block and the timeouts, and how the reply carries the
        // internal client/device/subdevice handles. Array forms keep their single key.
        let repeated = match value {
            NvkvValue::Seq32 { count, .. } | NvkvValue::Seq64 { count, .. } => count,
            _ => 1,
        };
        for i in 0..repeated {
            let Ok(offset) = u16::try_from(i) else { break };
            let Some(k) = key.checked_add(offset) else {
                break;
            };
            match k {
                sc_key::FB_REGION_COUNT => region_count = value.u32_at(i).unwrap_or(0) as usize,
                sc_key::FB_REGION_BASE
                | sc_key::FB_REGION_LIMIT
                | sc_key::FB_REGION_RESERVED
                | sc_key::FB_REGION_FLAGS => {
                    if let Some(region) = regions.get_mut(index as usize) {
                        let field = if k == sc_key::FB_REGION_FLAGS {
                            value.u32_at(i).map(u64::from)
                        } else {
                            value.u64_at(i)
                        };
                        match (k, field) {
                            (sc_key::FB_REGION_BASE, Some(v)) => {
                                region.base = v;
                                region.present |= 1;
                            }
                            (sc_key::FB_REGION_LIMIT, Some(v)) => {
                                region.limit = v;
                                region.present |= 2;
                            }
                            (sc_key::FB_REGION_RESERVED, Some(v)) => {
                                region.reserved = v;
                                region.present |= 4;
                            }
                            (sc_key::FB_REGION_FLAGS, Some(v)) => {
                                region.flags = v as u32;
                                region.present |= 8;
                            }
                            _ => {}
                        }
                    }
                }
                sc_key::MISC_FEATURES => {
                    info.split_vas = value.u64_at(i).unwrap_or(0) & (1 << 7) != 0
                }
                sc_key::GPU_GID_SHA1 => {
                    if let NvkvValue::Array8 {
                        words: [lo, hi],
                        count: 16,
                    } = value
                    {
                        let mut uuid = [0; 16];
                        uuid[..8].copy_from_slice(&lo.to_le_bytes());
                        uuid[8..].copy_from_slice(&hi.to_le_bytes());
                        info.uuid = Some(uuid);
                    }
                }
                sc_key::GPU_NAME_STRING => info.gpu_name_len = value.copy_bytes(name_out),
                sc_key::FB_LENGTH => info.fb_length = value.u64_at(i).unwrap_or(0),
                sc_key::BAR1_PDE_BASE => info.bar1_pde_base = value.u64_at(i).unwrap_or(0),
                sc_key::BAR2_PDE_BASE => info.bar2_pde_base = value.u64_at(i).unwrap_or(0),
                sc_key::VMMU_SEGMENT_SIZE => info.vmmu_segment_size = value.u64_at(i).unwrap_or(0),
                sc_key::WPR_LAYOUT_NON_WPR_HEAP_OFFSET => {
                    info.wpr_non_wpr_heap_offset = value.u64_at(i).unwrap_or(0)
                }
                sc_key::WPR_LAYOUT_FRTS_OFFSET => {
                    info.wpr_frts_offset = value.u64_at(i).unwrap_or(0)
                }
                sc_key::VBIOS_REVISION => info.vbios_revision = value.u32_at(i).unwrap_or(0),
                sc_key::INTERNAL_CLIENT_HANDLE => {
                    info.internal_client = value.u32_at(i).unwrap_or(0)
                }
                sc_key::INTERNAL_DEVICE_HANDLE => {
                    info.internal_device = value.u32_at(i).unwrap_or(0)
                }
                sc_key::INTERNAL_SUBDEVICE_HANDLE => {
                    info.internal_subdevice = value.u32_at(i).unwrap_or(0)
                }
                _ => {}
            }
        }
    })?;
    if region_count > regions.len() {
        return Err(Error::BadLayout);
    }
    let mut best = 0;
    for region in &regions[..region_count] {
        if region.present != 15
            || region.flags & (1 << 2) != 0
            || region.limit < region.base
            || region.limit >= info.fb_length
        {
            continue;
        }
        let usable = (region.limit - region.base + 1).saturating_sub(region.reserved);
        if usable > best {
            best = usable;
            info.client_heap = Some((region.base, region.limit - region.reserved));
        }
    }
    info.entries = entries;
    Ok(info)
}

/// A received GMCAPI message, decoded from a `NVDM_TYPE_GMCAPI` payload.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Received<'a> {
    pub command: u32,
    pub sequence: u64,
    /// `response.status` on a response, `request.max_response_size` on a request.
    pub union_field: u32,
    pub payload: &'a [u8],
}

/// GspLoadExecHsBinaryParams from rmgspseq.h. Source addresses refer to local
/// framebuffer memory, and the Falcon BootROM authenticates the binary.
#[derive(Clone, Copy)]
pub struct HsBinary {
    pub imem_phys: u64,
    pub dmem_phys: u64,
    pub imem_va: u32,
    pub imem_pa: u32,
    pub imem_len: u32,
    pub dmem_va: u32,
    pub dmem_pa: u32,
    pub dmem_len: u32,
    pub signature_dmem: u32,
    pub engine_mask: u32,
    pub ucode_id: u32,
}

impl HsBinary {
    pub fn parse(payload: &[u8]) -> Result<Self> {
        use super::ga10x_gsp::{rd32, rd64};
        if payload.len() != 0x50 {
            return Err(Error::BadLayout);
        }
        Ok(Self {
            imem_phys: rd64(payload, 0)?,
            dmem_phys: rd64(payload, 8)?,
            imem_va: rd32(payload, 0x20)?,
            imem_pa: rd32(payload, 0x24)?,
            imem_len: rd32(payload, 0x28)?,
            dmem_va: rd32(payload, 0x2c)?,
            dmem_pa: rd32(payload, 0x30)?,
            dmem_len: rd32(payload, 0x34)?,
            signature_dmem: rd32(payload, 0x38)?,
            engine_mask: rd32(payload, 0x3c)?,
            ucode_id: rd32(payload, 0x40)?,
        })
    }
}

/// Parses a GMCAPI payload: header fields plus the payload slice, validating that
/// `size` fits the buffer.
pub fn parse_message(bytes: &[u8]) -> Result<Received<'_>> {
    if bytes.len() < HEADER_BYTES {
        return Err(Error::Truncated);
    }
    let command = u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
    let size = u32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]) as usize;
    let mut seq = [0u8; 8];
    seq.copy_from_slice(&bytes[8..16]);
    let union_field = u32::from_le_bytes([bytes[16], bytes[17], bytes[18], bytes[19]]);
    let end = HEADER_BYTES.checked_add(size).ok_or(Error::Truncated)?;
    if end > bytes.len() {
        return Err(Error::Truncated);
    }
    Ok(Received {
        command,
        sequence: u64::from_le_bytes(seq),
        union_field,
        payload: &bytes[HEADER_BYTES..end],
    })
}

/// Writes the unencrypted R620 queue element for a GMCAPI command.
/// Unlike an RM RPC, its payload starts directly with the GMCAPI header.
pub fn frame_command(
    element: &mut [u8],
    sequence: u64,
    command: u32,
    max_response: u32,
    words: &[u64],
) -> Result<usize> {
    use super::gsp_rpc::{
        mctp_create_nvdm_header, mctp_create_transport_header, MCTP_MAGIC, MSG_ELEM_HDR_620_NO_ENC,
        NVDM_TYPE_GMCAPI,
    };
    if element.len() < MSG_ELEM_HDR_620_NO_ENC {
        return Err(Error::Truncated);
    }
    let (header, payload) = element.split_at_mut(MSG_ELEM_HDR_620_NO_ENC);
    let bytes = write_message(payload, sequence, command, max_response, words)?;
    let total = header.len() + bytes;
    header[0..4].copy_from_slice(&MCTP_MAGIC.to_le_bytes());
    header[4..8].copy_from_slice(&(total as u32).to_le_bytes());
    header[8..12].copy_from_slice(&mctp_create_transport_header(1, 1, 0, 0, 0).to_le_bytes());
    header[12..16].copy_from_slice(&mctp_create_nvdm_header(NVDM_TYPE_GMCAPI).to_le_bytes());
    header[16..20].copy_from_slice(&(bytes as u32).to_le_bytes());
    header[20..24].copy_from_slice(&0u32.to_le_bytes());
    Ok(total)
}

/// Returns the declared GMCAPI payload size after validating the queue envelope.
/// `Ok(None)` identifies an ordinary RM RPC or event.
pub fn element_payload_len(header: &[u8]) -> Result<Option<usize>> {
    use super::ga10x_gsp::MAX_ELEMENT_BYTES;
    use super::gsp_rpc::{
        mctp_header_version, nvdm_header_type, nvdm_header_vendor_id, MCTP_MAGIC,
        MCTP_MSG_HEADER_VENDOR_ID_NV, MSG_ELEM_HDR_620_NO_ENC, NVDM_TYPE_GMCAPI,
    };
    if header.len() < MSG_ELEM_HDR_620_NO_ENC {
        return Err(Error::Truncated);
    }
    let word = |offset: usize| {
        u32::from_le_bytes([
            header[offset],
            header[offset + 1],
            header[offset + 2],
            header[offset + 3],
        ])
    };
    if nvdm_header_type(word(12)) != NVDM_TYPE_GMCAPI {
        return Ok(None);
    }
    let total = word(4) as usize;
    let payload = word(16) as usize;
    if word(0) != MCTP_MAGIC
        || mctp_header_version(word(8)) != 1
        || nvdm_header_vendor_id(word(12)) != MCTP_MSG_HEADER_VENDOR_ID_NV as u16
        || payload < HEADER_BYTES
        || total > MAX_ELEMENT_BYTES
        || payload.checked_add(MSG_ELEM_HDR_620_NO_ENC) != Some(total)
    {
        return Err(Error::BadLayout);
    }
    Ok(Some(payload))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gsp_init_element_has_gmcapi_header_without_an_rm_rpc_header() {
        use super::super::gsp_rpc::MSG_ELEM_HDR_620_NO_ENC;
        let mut frame = [0; 128];
        let len = frame_command(&mut frame, 3, CMD_GSP_INIT, 1024, &[42]).unwrap();
        let payload_len = element_payload_len(&frame[..MSG_ELEM_HDR_620_NO_ENC]).unwrap();
        assert_eq!(payload_len, Some(HEADER_BYTES + 8));
        let message = parse_message(&frame[MSG_ELEM_HDR_620_NO_ENC..len]).unwrap();
        assert_eq!(message.sequence, 3);
        assert_eq!(message.command, CMD_GSP_INIT);
        assert_eq!(message.payload, &42u64.to_le_bytes());
        frame[4] -= 1;
        assert!(element_payload_len(&frame).is_err());
    }

    #[test]
    fn hs_event_payload_matches_rmgspseq() {
        let mut payload = [0u8; 0x50];
        payload[0..8].copy_from_slice(&0x5f6000000u64.to_le_bytes());
        payload[0x2c..0x30].copy_from_slice(&u32::MAX.to_le_bytes());
        payload[0x40..0x44].copy_from_slice(&0x11u32.to_le_bytes());
        let params = HsBinary::parse(&payload).unwrap();
        assert_eq!(params.imem_phys, 0x5f6000000);
        assert_eq!(params.dmem_va, u32::MAX);
        assert_eq!(params.ucode_id, 0x11);
        assert!(HsBinary::parse(&payload[..0x44]).is_err());
    }

    fn sample_si() -> SystemInfo<'static> {
        SystemInfo {
            pci_device_id: 0x2d83,
            pci_sub_device_id: 0x0000,
            pci_revision_id: 0xa1,
            gpu_phys_addr: 0x7a00_0000,
            gpu_phys_fb_addr: 0x0300_0000_0000,
            gpu_phys_inst_addr: 0x0000_0002_0000,
            gpu_phys_io_addr: 0x0000_0000_1000,
            domain_bus_device_func: 0x0000_7a00,
            host_arch: host_arch::X86_64,
            host_os_type: host_os_type::UNIX,
            pci_config_mirror: None,
            pcie: None,
            sys_timer_offset_ns: None,
            console_mem_size: 0x0010_0000,
            max_user_va: 0x7fff_ffff_f000,
            host_page_size: 4096,
            timeout_us_vgpu: 4_000_000,
            timeout_us_graphics_mode: 32_000_000,
            timeout_us_compute_mode: 32_000_000,
            pcie_flags: pcie_flags::FLR_SUPPORTED,
            platform_flags: platform_flags::IS_PRIMARY,
            feature_flags: 0,
            vf_flags: 0,
            driver_name: b"NVRM",
            driver_version: b"620.73.04",
            driver_changelist: 0,
            registry_dwords: &[],
        }
    }

    #[test]
    fn instruction_words_match_the_nvkv_layout() {
        // opcode[31:28] index[27:16] key[15:0], count/immediate in [63:32].
        assert_eq!(
            instruction(NVKV_OPCODE_IMM32, 0x0071, 1),
            0x0000_0001_0000_0071
        );
        assert_eq!(
            instruction(NVKV_OPCODE_SEQ32, 0x0001, 3),
            0x0000_0003_1000_0001
        );
        assert_eq!(
            instruction(NVKV_OPCODE_SEQ64, 0x1010, 4),
            0x0000_0004_2000_1010
        );
        assert_eq!(
            instruction(NVKV_OPCODE_ARRAY8, 0x1100, 5),
            0x0000_0005_3000_1100
        );
    }

    #[test]
    fn imm32_and_seq32_pack_like_nvkv() {
        let mut words = [0u64; 4];
        let mut kv = Nvkv::new(&mut words);
        kv.imm32(si_key::HOST_OS_TYPE, 1);
        kv.seq32(si_key::PCI_DEVICE_ID, &[0x2d83, 0, 0xa1]);
        assert_eq!(kv.len(), 4);
        assert_eq!(words[0], 0x0000_0001_0000_0071);
        assert_eq!(words[1], 0x0000_0003_1000_0001);
        assert_eq!(words[2], 0x0000_0000_0000_2d83); // 0x2d83 | 0 << 32
        assert_eq!(words[3], 0xa1); // odd count: the last value is the low half, pad is zero
    }

    #[test]
    fn seq64_and_string8_pack_like_nvkv() {
        let mut words = [0u64; 6];
        let mut kv = Nvkv::new(&mut words);
        kv.seq64(si_key::CONSOLE_MEM_SIZE, &[0x10, 0x20]);
        kv.string8(si_key::KERNEL_DRIVER_NAME, b"NVRM");
        assert_eq!(kv.len(), 5);
        assert_eq!(words[0], 0x0000_0002_2000_1031);
        assert_eq!((words[1], words[2]), (0x10, 0x20));
        // count includes the NUL terminator: "NVRM\0" is 5 bytes in one padded word.
        assert_eq!(words[3], 0x0000_0005_3000_1100);
        assert_eq!(words[4], u64::from_le_bytes(*b"NVRM\0\0\0\0"));
    }

    #[test]
    fn a_full_request_is_header_plus_payload() {
        let mut words = [0u64; SYSTEM_INFO_MAX_WORDS];
        let n = encode_system_info(&sample_si(), &mut words);
        assert!(n < SYSTEM_INFO_MAX_WORDS);
        let mut msg = [0u8; 1024];
        let len = write_message(
            &mut msg,
            7,
            CMD_GSP_INIT,
            STATIC_INFO_MAX_BYTES,
            &words[..n],
        )
        .expect("fits");
        assert_eq!(len, HEADER_BYTES + n * 8);
        assert_eq!(&msg[0..4], &CMD_GSP_INIT.to_le_bytes());
        assert_eq!(
            u32::from_le_bytes([msg[4], msg[5], msg[6], msg[7]]) as usize,
            n * 8
        );
        assert_eq!(u64::from_le_bytes(msg[8..16].try_into().unwrap()), 7);
        assert_eq!(
            u32::from_le_bytes([msg[16], msg[17], msg[18], msg[19]]),
            STATIC_INFO_MAX_BYTES
        );
        // reserved[5] must be zero.
        assert!(msg[20..HEADER_BYTES].iter().all(|b| *b == 0));
        // first key group: PCI device/sub/revision
        assert_eq!(
            &msg[HEADER_BYTES..HEADER_BYTES + 8],
            &words[0].to_le_bytes()
        );
        assert_eq!(words[0], 0x0000_0003_1000_0001);
    }

    #[test]
    fn system_info_keys_follow_the_closed_driver_order() {
        let mut words = [0u64; SYSTEM_INFO_MAX_WORDS];
        let n = encode_system_info(&sample_si(), &mut words);
        assert_eq!(n, 38);
        // PCI ids, then the four GPU physical addresses, then the domain/bus/device/function.
        assert_eq!(
            words[0],
            instruction(NVKV_OPCODE_SEQ32, si_key::PCI_DEVICE_ID, 3)
        );
        assert_eq!(
            words[3],
            instruction(NVKV_OPCODE_SEQ64, si_key::GPU_PHYS_ADDR, 4)
        );
        assert_eq!(
            words[8],
            instruction(NVKV_OPCODE_SEQ64, si_key::NV_DOMAIN_BUS_DEVICE_FUNC, 1)
        );
        // host arch, host os, then the (absent) PCI config mirror, still emitted as zeros.
        assert_eq!(
            words[10],
            instruction(NVKV_OPCODE_SEQ32, si_key::HOST_ARCH, 1)
        );
        assert_eq!(words[11], u64::from(host_arch::X86_64));
        assert_eq!(words[14], 0x0000_0002_1000_0010);
        // ... and the last word is the unstable-interface mask with both bits set.
        assert_eq!(
            words[n - 2],
            instruction(NVKV_OPCODE_SEQ32, si_key::UNSTABLE_INTERFACE_SUPPORT, 1)
        );
        assert_eq!(words[n - 1], 3);
    }

    #[test]
    fn decode_walks_every_opcode_we_encode() {
        let mut words = [0u64; 16];
        let mut kv = Nvkv::new(&mut words);
        kv.imm32(si_key::HOST_OS_TYPE, 1);
        kv.seq32(si_key::PCI_DEVICE_ID, &[7, 8, 9]);
        kv.seq64(si_key::CONSOLE_MEM_SIZE, &[0xaa, 0xbb]);
        kv.string8(si_key::KERNEL_DRIVER_NAME, b"NVRM");
        let n = kv.len();

        let mut keys = [0u16; 8];
        let mut found = 0usize;
        let consumed = decode(&words[..n], |key, index, value| {
            if let Some(slot) = keys.get_mut(found) {
                *slot = key;
            }
            found += 1;
            assert_eq!(index, 0);
            match key {
                si_key::HOST_OS_TYPE => assert_eq!(value.u32_at(0), Some(1)),
                si_key::PCI_DEVICE_ID => {
                    assert_eq!((value.u32_at(0), value.u32_at(2)), (Some(7), Some(9)));
                    assert_eq!(value.u32_at(3), None);
                }
                si_key::CONSOLE_MEM_SIZE => {
                    assert_eq!((value.u64_at(0), value.u64_at(1)), (Some(0xaa), Some(0xbb)));
                }
                si_key::KERNEL_DRIVER_NAME => {
                    let mut buf = [0u8; 8];
                    assert_eq!(value.copy_bytes(&mut buf), 4);
                    assert_eq!(&buf[..4], b"NVRM");
                }
                _ => panic!("unexpected key {key:#06x}"),
            }
        })
        .unwrap();
        assert_eq!(consumed, n);
        assert_eq!(found, 4);
        assert_eq!(keys[..4], [0x0071, 0x0001, 0x1031, 0x1100]);
    }

    #[test]
    fn a_static_info_reply_decodes_what_the_boot_needs() {
        let mut words = [0u64; 64];
        let mut kv = Nvkv::new(&mut words);
        kv.seq64(sc_key::FB_LENGTH, &[0x4000_0000]);
        kv.seq64(sc_key::WPR_LAYOUT_NON_WPR_HEAP_OFFSET, &[0x1234]);
        kv.seq64(sc_key::WPR_LAYOUT_FRTS_OFFSET, &[0x5678]);
        kv.seq64(sc_key::BAR1_PDE_BASE, &[0x9abc]);
        kv.imm32(sc_key::VBIOS_REVISION, 0xa1);
        kv.imm32(sc_key::INTERNAL_CLIENT_HANDLE, 0x8f00_0001);
        kv.string8(sc_key::GPU_NAME_STRING, b"NVIDIA GeForce RTX 5050");
        kv.imm32(0x7777, 5); // a key this driver does not consume is skipped
        let n = kv.len();

        let mut name = [0u8; 64];
        let info = decode_static_info(&words[..n], &mut name).unwrap();
        assert_eq!(info.fb_length, 0x4000_0000);
        assert_eq!(info.wpr_non_wpr_heap_offset, 0x1234);
        assert_eq!(info.wpr_frts_offset, 0x5678);
        assert_eq!(info.bar1_pde_base, 0x9abc);
        assert_eq!(info.vbios_revision, 0xa1);
        assert_eq!(info.internal_client, 0x8f00_0001);
        assert_eq!(&name[..info.gpu_name_len], b"NVIDIA GeForce RTX 5050");
        assert_eq!(info.entries, 8);
    }

    #[test]
    fn sequential_keys_fill_the_fields_that_follow_the_first_key() {
        let mut words = [0u64; 32];
        let mut kv = Nvkv::new(&mut words);
        // One instruction at the client handle covers all three handles (0xff0..0xff2).
        kv.seq32(sc_key::INTERNAL_CLIENT_HANDLE, &[0x1, 0x2, 0x3]);
        // One at the BAR1 PDE base covers BAR1 and BAR2 (0x1020, 0x1021).
        kv.seq64(sc_key::BAR1_PDE_BASE, &[0x1111, 0x2222]);
        let n = kv.len();
        let mut name = [0u8; 8];
        let info = decode_static_info(&words[..n], &mut name).unwrap();
        assert_eq!(
            (
                info.internal_client,
                info.internal_device,
                info.internal_subdevice
            ),
            (0x1, 0x2, 0x3)
        );
        assert_eq!((info.bar1_pde_base, info.bar2_pde_base), (0x1111, 0x2222));
    }

    #[test]
    fn framebuffer_heap_excludes_protected_regions_and_reserved_tails() {
        use sc_key::*;
        let region = |index| instruction(NVKV_OPCODE_SEQ64, FB_REGION_BASE, 3) | (index << 16);
        let words = [
            instruction(NVKV_OPCODE_IMM32, FB_REGION_COUNT, 2),
            instruction(NVKV_OPCODE_SEQ64, FB_LENGTH, 1),
            0xa000,
            region(0u64),
            0x1000,
            0x3fff,
            0x1000,
            instruction(NVKV_OPCODE_IMM32, FB_REGION_FLAGS, 0),
            region(1u64),
            0x4000,
            0x9fff,
            0,
            instruction(NVKV_OPCODE_IMM32, FB_REGION_FLAGS, 1 << 2) | (1 << 16),
        ];
        assert_eq!(
            decode_static_info(&words, &mut []).unwrap().client_heap,
            Some((0x1000, 0x2fff)),
        );
    }

    #[test]
    fn malformed_replies_are_refused() {
        // Unknown opcode: opcode nibble 0xF in bits [31:28] (`0xF << 28`).
        assert!(decode(&[0x0000_0000_f000_0001], |_, _, _| {}).is_err());
        // A count that runs past the buffer.
        let instr = instruction(NVKV_OPCODE_SEQ64, sc_key::FB_LENGTH, 4);
        assert!(decode(&[instr, 1], |_, _, _| {}).is_err());
    }

    #[test]
    fn overflow_is_reported_not_hidden() {
        let mut words = [0u64; 2];
        let n = encode_system_info(&sample_si(), &mut words);
        assert!(n > words.len(), "count past the limit must be visible");
    }

    #[test]
    fn a_short_buffer_is_refused_and_a_response_parses() {
        let mut out = [0u8; 8];
        assert!(write_message(&mut out, 0, CMD_GSP_INIT, 0, &[1]).is_err());
        let mut msg = [0u8; 64];
        let len = write_message(&mut msg, 0x1234, CMD_GSP_SUSPEND, 0, &[0xdead]).unwrap();
        let r = parse_message(&msg[..len]).unwrap();
        assert_eq!(
            (r.command, r.sequence, r.union_field),
            (CMD_GSP_SUSPEND, 0x1234, 0)
        );
        assert_eq!(r.payload.len(), 8);
        assert!(parse_message(&msg[..len - 1]).is_err());
        assert!(!is_response(CMD_GSP_INIT));
        assert!(is_response(CMD_GSP_INIT | COMMAND_FLAG_RESPONSE));
        assert_eq!(command_id(0x0100_0001), 0x0001);
    }
}
