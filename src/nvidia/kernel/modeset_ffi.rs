//! Kernel C-ABI FFI bridge for `nvidia-modeset` (`nv-modeset-interface.h`, 580.178.04).
//!
//! Exposes `nv_rs_modeset_*` entry points backed by `nv_rs_core::gpu::display::ModesetRegistry`,
//! synchronized via `nv_rs_rm_api_lock`/`unlock`. Prefixed `nv_rs_modeset_*` so `nvidia_rs.ko`
//! can coexist with stock `nvidia.ko` during side-by-side Dual-GPU Parity runs without
//! colliding on Linux's global `EXPORT_SYMBOL(nvidia_get_rm_ops)` namespace.

use core::{ptr, slice};
use nv_rs_abi::NvStatus;
use nv_rs_core::gpu::display::display_channels::{
    DispIrqCallback, DispIrqEventKind, DispIrqRegistry, DisplayEngineState, RmKernelOp, NV_OK,
};
use nv_rs_core::gpu::display::{
    DisplayProfile, ModesetRegistry, NvGpuInfo, NvGpuPciInfo, NvModesetCallbacks, NvModesetRmOps,
    NvModesetSystemInfo, NV_MAX_GPUS, NV_MODESET_VERSION_STRING,
};

unsafe extern "C" {
    fn nv_rs_rm_api_lock();
    fn nv_rs_rm_api_unlock();
    fn nv_rs_rmapi_kernel_open_gpu(gpu_id: u32) -> i32;
    fn nv_rs_rmapi_kernel_close_gpu(gpu_id: u32);
}

static mut MODESET_REG: ModesetRegistry = ModesetRegistry::new();
static mut DISP_IRQS: DispIrqRegistry = DispIrqRegistry::new();
static mut DISP_ENGINE: DisplayEngineState = DisplayEngineState::new_headless();

/// The NVIDIA NVOS10_EVENT_KERNEL_CALLBACK_EX used by the NVKMS kernel client.
#[derive(Clone, Copy)]
struct FifoCallback {
    client: u32,
    parent: u32,
    handle: u32,
    gpu: u32,
    func: usize,
    arg: usize,
    action: u32,
}

impl FifoCallback {
    const EMPTY: Self = Self { client: 0, parent: 0, handle: 0, gpu: 0, func: 0, arg: 0, action: 0 };
}

static mut FIFO_CALLBACKS: [FifoCallback; 32] = [FifoCallback::EMPTY; 32];

/// All callback records are accessed under nv_rs_rm_api_lock. NVKMS clears
/// them with FREE and clears the registrations again when its module exits.
unsafe fn fifo_callbacks() -> &'static mut [FifoCallback; 32] {
    unsafe { &mut *ptr::addr_of_mut!(FIFO_CALLBACKS) }
}

#[cfg(not(nv_rs_edu_guest))]
#[inline(never)]
pub(crate) unsafe fn fifo_event_op(
    node: &crate::rmapi_node::Node,
    escape: u32,
    top: &mut [u8],
    params: &[u8],
) -> bool {
    use nv_rs_core::gpu::ga10x_gsp::{rd32, rd64};
    use nv_rs_core::rmapi::{gpu::Kind, status};

    let rd = |data: &[u8], offset| rd32(data, offset).unwrap_or(0);
    let client = rd(top, 0);
    let parent = rd(top, 4);
    let handle = rd(top, 8);
    let callbacks = unsafe { fifo_callbacks() };
    if escape == 0x29 {
        let mut matched = false;
        for event in callbacks {
            if event.handle == 0 || event.client != client {
                continue;
            }
            matched |= event.handle == handle;
            if event.handle == handle || event.parent == handle || client == handle {
                *event = FifoCallback::EMPTY;
            }
        }
        if matched {
            top[12..16].copy_from_slice(&0u32.to_le_bytes());
        }
        return matched;
    }
    let allocate = escape == 0x2b
        && rd(top, 12) == 0x7e
        && params.len() == 24
        && rd(params, 12) == 0x0800_0023;
    let configure = escape == 0x2a && handle == 0x2080_0301
        && params.len() == 20 && rd(params, 0) == 35;
    if !allocate && !configure {
        return false;
    }
    let st = if allocate {
        let gpu = node.classes.find(client, parent)
            .filter(|entry| entry.kind == Kind::Subdevice)
            .and_then(|entry| crate::ga10x::get(entry.gpu_id))
            .filter(|g| crate::ga10x_events::fifo_event_available(g));
        let callback = rd64(params, 16).unwrap_or(0) as *const [usize; 2];
        if callback.is_null() || handle == 0 || rd(params, 0) != client {
            status::INVALID_ARGUMENT
        } else if let Some(g) = gpu {
            if let Some(slot) = callbacks.iter_mut().find(|event| event.handle == 0) {
                let [func, arg] = unsafe { ptr::read_unaligned(callback) };
                if func == 0 {
                    status::INVALID_POINTER
                } else {
                    *slot = FifoCallback { client, parent, handle, gpu: g.gpu_id, func, arg, action: 0 };
                    crate::ga10x_events::arm(g);
                    status::OK
                }
            } else {
                status::INSUFFICIENT_RESOURCES
            }
        } else {
            status::NOT_SUPPORTED
        }
    } else if rd(params, 4) > 2 {
        status::INVALID_ARGUMENT
    } else if let Some(event) = callbacks.iter_mut().find(|event| {
        event.handle != 0 && event.client == client && event.parent == parent
    }) {
        event.action = rd(params, 4);
        status::OK
    } else {
        status::INVALID_STATE
    };
    top[28..32].copy_from_slice(&st.0.to_le_bytes());
    true
}

#[cfg(not(nv_rs_edu_guest))]
pub(crate) unsafe fn post_fifo_event(gpu: u32) {
    for event in unsafe { fifo_callbacks() } {
        if event.handle == 0 || event.gpu != gpu || event.action == 0 {
            continue;
        }
        if event.action == 1 {
            event.action = 0;
        }
        let callback: unsafe extern "C" fn(usize, *mut core::ffi::c_void, u32, u32, u32) =
            unsafe { core::mem::transmute(event.func) };
        // Like RM, call the module's notifier while the resource lock is held.
        // NVKMS itself schedules the work that needs its own modeset lock.
        unsafe { callback(event.arg, ptr::null_mut(), event.handle, 0, 0) };
    }
}
static mut VERSION_CSTR_BUF: [u8; 64] = *b"580.178.04\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0";

/// Configures the live `DisplayEngineState` when a GPU's `NV_FUSE_STATUS_OPT_DISPLAY`
/// (`0x21c04`, REA `_nv030372rm`) reports display hardware is NOT fused off (`bit 0 == 0`).
///
/// # Safety
/// Must be called while `nv_rs_rm_api_lock` is already held (identical to `register_live_gpu`).
#[inline(never)]
pub(crate) unsafe fn configure_live_display(boot0: u32, opt_display_fuse: u32) {
    unsafe {
        if (opt_display_fuse & 1) != 0 {
            return;
        }
        use nv_rs_core::gpu::chip_arch::ArchFamily;
        let arch_id = (boot0 >> 20) & 0x1ff;
        let family = match arch_id {
            0x140..=0x14f => ArchFamily::Volta,
            0x160..=0x16f => ArchFamily::Turing,
            0x170..=0x17f => ArchFamily::Ampere,
            0x190..=0x19f => ArchFamily::Ada,
            0x180..=0x18f => ArchFamily::Hopper,
            0x1a0..=0x1af => ArchFamily::Blackwell1,
            0x1b0..=0x1bf => ArchFamily::Blackwell2,
            _ => ArchFamily::Volta,
        };
        // Standard 4-head NVDisplay configuration (Titan V / Quadro GV100 / Turing-Blackwell desktop).
        disp_mut().configure_display(family, 4, 0xff, 0x0f, &[]);
    }
}

struct LockGuard;

impl LockGuard {
    #[inline(always)]
    unsafe fn acquire() -> Self {
        unsafe {
            nv_rs_rm_api_lock();
            Self
        }
    }
}

impl Drop for LockGuard {
    #[inline(always)]
    fn drop(&mut self) {
        unsafe { nv_rs_rm_api_unlock() };
    }
}

#[inline(always)]
unsafe fn reg_mut() -> &'static mut ModesetRegistry {
    unsafe { &mut *ptr::addr_of_mut!(MODESET_REG) }
}

#[inline(always)]
unsafe fn irqs_mut() -> &'static mut DispIrqRegistry {
    unsafe { &mut *ptr::addr_of_mut!(DISP_IRQS) }
}

#[inline(always)]
unsafe fn disp_mut() -> &'static mut DisplayEngineState {
    unsafe { &mut *ptr::addr_of_mut!(DISP_ENGINE) }
}

/// Registers a live probed GPU in the `nvidia-modeset` RM registry.
///
/// # Safety
/// Must be called while `nv_rs_rm_api_lock` is already held (e.g., from `activate_runtime`
/// on `nvidia_rs_rt` while the opener thread holds `nv_rs_rm_api_lock`). Re-acquiring the
/// lock here would self-deadlock.
#[inline(never)]
pub(crate) unsafe fn register_live_gpu(gpu_id: u32) {
    unsafe {
        let info = NvGpuInfo {
            gpu_id,
            pci_info: NvGpuPciInfo {
                domain: (gpu_id >> 16) & 0xffff,
                bus: ((gpu_id >> 8) & 0xff) as u8,
                slot: (gpu_id & 0xff) as u8,
                function: 0,
            },
            needs_numa_setup: 0,
            os_device_ptr: 0,
        };
        let _ = reg_mut().register_gpu(info);
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_modeset_register_gpu(
    gpu_id: u32,
    domain: u32,
    bus: u8,
    slot: u8,
    function: u8,
    os_device_ptr: *mut core::ffi::c_void,
) -> bool {
    unsafe {
        let info = NvGpuInfo {
            gpu_id,
            pci_info: NvGpuPciInfo {
                domain,
                bus,
                slot,
                function,
            },
            needs_numa_setup: 0,
            os_device_ptr: os_device_ptr as usize,
        };
        let (ok, probe_fn) = {
            let _guard = LockGuard::acquire();
            let existed = reg_mut().gpu_info(gpu_id).is_some();
            let ok = reg_mut().register_gpu(info);
            let probe_fn = if ok && !existed {
                reg_mut().callbacks().map_or(0, |cb| cb.probe)
            } else {
                0
            };
            (ok, probe_fn)
        };
        if probe_fn != 0 {
            let cb: extern "C" fn(*const NvGpuInfo) = core::mem::transmute(probe_fn);
            cb(&info);
        }
        ok
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_modeset_unregister_gpu(gpu_id: u32) -> bool {
    unsafe {
        let (removed, remove_fn) = {
            let _guard = LockGuard::acquire();
            let removed = reg_mut().unregister_gpu(gpu_id);
            let remove_fn = if removed {
                reg_mut().callbacks().map_or(0, |cb| cb.remove)
            } else {
                0
            };
            (removed, remove_fn)
        };
        if remove_fn != 0 {
            let cb: extern "C" fn(u32) = core::mem::transmute(remove_fn);
            cb(gpu_id);
        }
        removed
    }
}

/// Dispatches `nvidia_modeset_callbacks_t::suspend` matching `nv-modeset-interface.c`
/// and marks the GPU suspended in `DISP_IRQS`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_modeset_notify_suspend(gpu_id: u32) {
    unsafe {
        let suspend_fn = {
            let _guard = LockGuard::acquire();
            irqs_mut().set_gpu_suspended(gpu_id & 0x1f, true);
            reg_mut().callbacks().map_or(0, |cb| cb.suspend)
        };
        if suspend_fn != 0 {
            let cb: extern "C" fn(u32) = core::mem::transmute(suspend_fn);
            cb(gpu_id);
        }
    }
}

/// Dispatches `nvidia_modeset_callbacks_t::resume` matching `nv-modeset-interface.c`
/// and clears the GPU suspended flag in `DISP_IRQS`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_modeset_notify_resume(gpu_id: u32) {
    unsafe {
        let resume_fn = {
            let _guard = LockGuard::acquire();
            irqs_mut().set_gpu_suspended(gpu_id & 0x1f, false);
            reg_mut().callbacks().map_or(0, |cb| cb.resume)
        };
        if resume_fn != 0 {
            let cb: extern "C" fn(u32) = core::mem::transmute(resume_fn);
            cb(gpu_id);
        }
    }
}

/// Registers a hotplug (`1`), vblank (`2`), or RG-line (`3`) display IRQ callback.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_modeset_register_irq_callback(
    kind: u32,
    gpu_id: u32,
    head_or_dpy_mask: u32,
    rg_line_num: u32,
    callback_fn: usize,
    user_data: usize,
) -> i32 {
    unsafe {
        let ev = match kind {
            1 => DispIrqEventKind::Hotplug,
            2 => DispIrqEventKind::Vblank,
            3 => DispIrqEventKind::RgLine,
            _ => return -22,
        };
        let _guard = LockGuard::acquire();
        match irqs_mut().register(
            ev,
            gpu_id,
            head_or_dpy_mask,
            rg_line_num,
            callback_fn,
            user_data,
        ) {
            Ok(slot) => slot as i32,
            Err(_) => -22,
        }
    }
}

/// Unregisters a display IRQ callback slot.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_modeset_unregister_irq_callback(slot: u32) -> bool {
    unsafe {
        let _guard = LockGuard::acquire();
        irqs_mut().unregister(slot as usize)
    }
}

/// Dispatches hotplug (`1`), vblank (`2`), or RG-line (`3`) display IRQ callbacks
/// without holding `nv_rs_rm_api_lock` during callback invocation.
#[unsafe(no_mangle)]
#[inline(never)]
pub unsafe extern "C" fn nv_rs_modeset_dispatch_irq(
    kind: u32,
    gpu_id: u32,
    head_or_dpy: u32,
    extra_unplug_mask: u32,
) -> u32 {
    unsafe {
        let ev = match kind {
            1 => DispIrqEventKind::Hotplug,
            2 => DispIrqEventKind::Vblank,
            3 => DispIrqEventKind::RgLine,
            _ => return 0,
        };
        let mut batch = [DispIrqCallback::default(); 4];
        let count = {
            let _guard = LockGuard::acquire();
            match ev {
                DispIrqEventKind::Hotplug => {
                    irqs_mut().record_hotplug(head_or_dpy, extra_unplug_mask)
                }
                DispIrqEventKind::Vblank => {
                    let _ = irqs_mut().increment_vblank(head_or_dpy);
                }
                DispIrqEventKind::RgLine => {}
            }
            irqs_mut().collect_matching(ev, gpu_id, head_or_dpy, &mut batch)
        };
        let mut i = 0;
        while i < count {
            if batch[i].callback_fn != 0 {
                let cb: extern "C" fn(usize, u32) = core::mem::transmute(batch[i].callback_fn);
                cb(batch[i].user_data, head_or_dpy);
            }
            i += 1;
        }
        count as u32
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_modeset_alloc_stack(sp: *mut *mut core::ffi::c_void) -> i32 {
    unsafe {
        if !sp.is_null() {
            *sp = ptr::null_mut();
        }
        0
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_modeset_free_stack(_sp: *mut core::ffi::c_void) {}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_modeset_enumerate_gpus(gpu_info: *mut NvGpuInfo) -> u32 {
    unsafe {
        if gpu_info.is_null() {
            return 0;
        }
        let _guard = LockGuard::acquire();
        let out = slice::from_raw_parts_mut(gpu_info, NV_MAX_GPUS);
        reg_mut().enumerate_gpus(out)
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_modeset_open_gpu(gpu_id: u32, _sp: *mut core::ffi::c_void) -> i32 {
    unsafe {
        let rc = nv_rs_rmapi_kernel_open_gpu(gpu_id);
        if rc != 0 {
            return rc;
        }
        let _guard = LockGuard::acquire();
        match reg_mut().open_gpu(gpu_id) {
            Ok(_) => 0,
            Err(errno) => errno,
        }
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_modeset_close_gpu(gpu_id: u32, _sp: *mut core::ffi::c_void) {
    unsafe {
        {
            let _guard = LockGuard::acquire();
            let _ = reg_mut().close_gpu(gpu_id);
        }
        nv_rs_rmapi_kernel_close_gpu(gpu_id);
    }
}

/// Handles `NV0073` (`DispCommon`) RM control commands directly when invoked via
/// `nv_rs_modeset_op` (`RM_CONTROL` = `0x36`), returning `Some(status)` if handled.
#[inline(never)]
unsafe fn try_handle_disp_ctrl(cmd: u32, params_ptr: *mut u8, params_size: u32) -> Option<u32> {
    unsafe {
        if (cmd >> 16) != 0x0073 {
            return None;
        }
        if params_ptr.is_null() {
            return Some(nv_rs_core::gpu::display::display_channels::NV_ERR_INVALID_ARGUMENT);
        }
        let buf = slice::from_raw_parts_mut(params_ptr, params_size as usize);
        disp_mut().handle_nv0073_ctrl(cmd, buf, irqs_mut())
    }
}

/// Handles Display RM class allocation (`DispCommon`, `DispSfUser`, Core/Window/WindowImm/
/// Cursor/Overlay channels) via `nv_rs_modeset_op` (`RM_ALLOC` = `0x15`).
#[inline(never)]
unsafe fn try_handle_disp_alloc(nvos21: *mut u8) -> Option<u32> {
    unsafe {
        // NVOS21_PARAMETERS at ops_cmd + 8:
        // +0x00 hRoot, +0x04 hObjectParent, +0x08 hObjectNew, +0x0c hClass,
        // +0x10 pAllocParms (u64), +0x18 paramsSize, +0x1c status
        let h_object_new = *(nvos21.add(0x08) as *const u32);
        let h_class = *(nvos21.add(0x0c) as *const u32);
        if !DisplayProfile::is_display_rm_class(h_class) {
            return None;
        }
        let alloc_parms = *(nvos21.add(0x10) as *const u64) as *const u32;
        let instance = if alloc_parms.is_null() {
            0
        } else {
            ptr::read_unaligned(alloc_parms)
        };
        let status = match disp_mut().alloc_object(h_object_new, h_class, instance, 0) {
            Ok(_) => NV_OK,
            Err(e) => e,
        };
        Some(status)
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_modeset_op(
    _sp: *mut core::ffi::c_void,
    ops_cmd: *mut core::ffi::c_void,
) {
    unsafe {
        if ops_cmd.is_null() {
            return;
        }
        // NVKMS uses a separate registry mutex, but its RM calls must share
        // the userspace node's GSP queue and object-table lock.
        let _node = crate::rmapi_node::NodeLock::acquire();
        let _guard = LockGuard::acquire();
        let op_raw = *(ops_cmd as *const u32);
        match RmKernelOp::from_u32(op_raw) {
            Some(RmKernelOp::Control) => {
                // NVOS54_PARAMETERS at ops_cmd + 8:
                // +0x00 hClient, +0x04 hObject, +0x08 cmd, +0x0c flags,
                // +0x10 params (u64), +0x18 paramsSize (u32), +0x1c status (u32)
                let nvos54 = (ops_cmd as *mut u8).add(8);
                let cmd = *(nvos54.add(0x08) as *const u32);
                let params_ptr = *(nvos54.add(0x10) as *const u64) as *mut u8;
                let params_size = *(nvos54.add(0x18) as *const u32);
                let mut physical = false;
                #[cfg(not(nv_rs_edu_guest))]
                {
                    let client = *(nvos54 as *const u32);
                    let object = *(nvos54.add(4) as *const u32);
                    physical = crate::gsp_route::modeset_display_object(client, object);
                }
                if !physical {
                    if let Some(status) = try_handle_disp_ctrl(cmd, params_ptr, params_size) {
                        *(nvos54.add(0x1c) as *mut u32) = status;
                        return;
                    }
                }
            }
            Some(RmKernelOp::Alloc) => {
                let nvos21 = (ops_cmd as *mut u8).add(8);
                let mut physical = false;
                #[cfg(not(nv_rs_edu_guest))]
                {
                    let class = *(nvos21.add(0xc) as *const u32);
                    let client = *(nvos21 as *const u32);
                    let parent = *(nvos21.add(4) as *const u32);
                    physical = crate::gsp_route::modeset_display_parent(client, parent, class);
                }
                if !physical {
                    if let Some(status) = try_handle_disp_alloc(nvos21) {
                        *(nvos21.add(0x1c) as *mut u32) = status;
                        return;
                    }
                }
            }
            Some(RmKernelOp::Free) => {
                // NVOS00_PARAMETERS at ops_cmd + 8:
                // +0x00 hRoot, +0x04 hObjectParent, +0x08 hObjectOld, +0x0c status
                let nvos00 = (ops_cmd as *mut u8).add(8);
                let h_object_old = *(nvos00.add(0x08) as *const u32);
                if disp_mut().free_object(h_object_old) {
                    *(nvos00.add(0x0c) as *mut u32) = NV_OK;
                    return;
                }
            }
            _ => {}
        }
        crate::rmapi_node::execute_kernel_rmapi_op(ops_cmd);
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_modeset_set_callbacks(cb: *const NvModesetCallbacks) -> i32 {
    unsafe {
        let _node = crate::rmapi_node::NodeLock::acquire();
        let _guard = LockGuard::acquire();
        if cb.is_null() {
            for event in fifo_callbacks() {
                *event = FifoCallback::EMPTY;
            }
        }
        let val = if cb.is_null() { None } else { Some(*cb) };
        reg_mut().set_callbacks(val)
    }
}

/// Fills `nvidia_modeset_rm_ops_t` after validating `version_string` against the active
/// `driver_version=` module parameter (default `"580.178.04"`).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_modeset_get_rm_ops(rm_ops: *mut NvModesetRmOps) -> u32 {
    unsafe {
        if rm_ops.is_null() {
            return NvStatus(0x1f).0; // NV_ERR_INVALID_ARGUMENT
        }
        let ver_ptr = (*rm_ops).version_string as *const u8;
        if ver_ptr.is_null() {
            return NvStatus(0x1f).0;
        }
        let mut ver_buf = [0u8; 64];
        let ver_len = nv_rs_core::rmapi::client::copy_driver_version(&mut ver_buf);
        let expected = if ver_len > 0 {
            &ver_buf[..ver_len]
        } else {
            NV_MODESET_VERSION_STRING.as_bytes()
        };
        let dst = &mut *ptr::addr_of_mut!(VERSION_CSTR_BUF);
        let copy_len = expected.len().min(63);
        let mut k = 0;
        while k < copy_len {
            ptr::write_volatile(&mut dst[k], expected[k]);
            k += 1;
        }
        ptr::write_volatile(&mut dst[copy_len], 0);

        let mut i = 0;
        while i < copy_len {
            if *ver_ptr.add(i) != dst[i] {
                (*rm_ops).version_string = dst.as_ptr() as usize;
                return NvStatus(0xffff).0; // NV_ERR_GENERIC (matches nv-modeset-interface.c)
            }
            i += 1;
        }
        if *ver_ptr.add(copy_len) != 0 {
            (*rm_ops).version_string = dst.as_ptr() as usize;
            return NvStatus(0xffff).0;
        }
        (*rm_ops).version_string = dst.as_ptr() as usize;
        (*rm_ops).system_info = NvModesetSystemInfo {
            allow_write_combining: 1,
        };
        (*rm_ops).alloc_stack = nv_rs_modeset_alloc_stack as *const () as usize;
        (*rm_ops).free_stack = nv_rs_modeset_free_stack as *const () as usize;
        (*rm_ops).enumerate_gpus = nv_rs_modeset_enumerate_gpus as *const () as usize;
        (*rm_ops).open_gpu = nv_rs_modeset_open_gpu as *const () as usize;
        (*rm_ops).close_gpu = nv_rs_modeset_close_gpu as *const () as usize;
        (*rm_ops).op = nv_rs_modeset_op as *const () as usize;
        (*rm_ops).set_callbacks = nv_rs_modeset_set_callbacks as *const () as usize;
        0
    }
}
