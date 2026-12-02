//! NVDISPLAY v03 instance memory for the GA10x GSP-RM bridge.
//! NVKMS operations are serialized by the RM API node lock.

use core::ffi::c_void;

use crate::ga10x::Ga10xGpu;
use crate::ga10x_gsp::{EIO, ENOMEM};
use crate::ga10x_mem::Ga10xMem;
use nv_rs_core::gpu::ga10x_gsp as fw;
use nv_rs_core::rmapi::status;

unsafe extern "C" {
    fn nv_rs_rmapi_os_retain_allocation(token: u64) -> *mut c_void;
    fn nv_rs_rmapi_os_put_allocation(allocation: *mut c_void);
}

const INSTANCE_BYTES: u64 = 0x10000;
const HASH_ENTRIES: usize = 1024;
const HASH_BYTES: u64 = 0x2000;
const INSTANCE_STRIDE: u64 = 32;
const CHANNEL_COUNT: usize = 81;

#[derive(Clone, Copy)]
struct Binding {
    client: u32,
    channel: u32,
    context: u32,
    allocation: *mut c_void,
}

pub(crate) struct DmaSource {
    pub allocation: Option<u64>,
    pub address: u64,
    pub limit: u64,
    pub flags: u32,
}

// Ga10xGpu is allocated zeroed. A zero client marks an unused hash entry.
pub(crate) struct Display {
    base: u64,
    ready: bool,
    push_buffers: [Binding; CHANNEL_COUNT],
    hash: [Binding; HASH_ENTRIES],
}

impl Display {
    pub fn init(gpu: &mut Ga10xGpu) -> Result<(), i32> {
        if gpu.display.ready {
            return Ok(());
        }
        if gpu.display.base != 0 {
            return Err(EIO);
        }
        let base = gpu.mem.alloc(INSTANCE_BYTES, INSTANCE_BYTES).ok_or(ENOMEM)?;
        if let Err(err) = gpu.mem.fill(base, 0, INSTANCE_BYTES) {
            gpu.mem.free(base, INSTANCE_BYTES);
            return Err(err);
        }

        // INTERNAL_DISPLAY_WRITE_INST_MEM: hand GSP-RM a pinned FB range
        // for the display hash table and object descriptors.
        let mut params = [0; 24];
        let _ = fw::wr64(&mut params, 0, base);
        let _ = fw::wr64(&mut params, 8, INSTANCE_BYTES);
        let _ = fw::wr32(&mut params, 16, 2); // ADDR_FBMEM
        let _ = fw::wr32(&mut params, 20, 2); // NV_MEMORY_WRITECOMBINED
        let (client, subdevice) = (gpu.mem.info.client, gpu.mem.info.subdevice);
        gpu.display.base = base;
        let result = gpu.rm_control(client, subdevice, 0x2080_0a49, &mut params);
        // If the RPC fails, the GPU may have kept the address. Keep its
        // pages reserved for the remainder of this firmware session.
        if result != Ok(0) {
            return Err(EIO);
        }
        gpu.display.ready = true;
        Ok(())
    }

    pub fn pin_push_buffer(&mut self, client: u32, channel: u32, number: u32, token: u64) -> Result<(), u32> {
        let buffer = self.push_buffers.get_mut(number as usize).ok_or(status::INVALID_ARGUMENT.0)?;
        if !buffer.allocation.is_null() {
            return Err(status::STATE_IN_USE.0);
        }
        let allocation = unsafe { nv_rs_rmapi_os_retain_allocation(token) };
        if allocation.is_null() {
            return Err(status::INVALID_OBJECT_HANDLE.0);
        }
        *buffer = Binding { client, channel, context: 0, allocation };
        Ok(())
    }

    pub fn release_push_buffer(&mut self, client: u32, channel: Option<u32>) {
        for buffer in &mut self.push_buffers {
            if !buffer.allocation.is_null() && buffer.client == client
                && channel.is_none_or(|handle| handle == buffer.channel)
            {
                unsafe { nv_rs_rmapi_os_put_allocation(buffer.allocation) };
                buffer.allocation = core::ptr::null_mut();
            }
        }
    }

    /// Publish a sysmem DMA descriptor before exposing its hash-table entry.
    pub fn bind(
        &mut self,
        mem: &Ga10xMem,
        client: u32,
        channel: u32,
        number: u32,
        context: u32,
        dma: DmaSource,
    ) -> u32 {
        if !self.ready {
            return status::INVALID_STATE.0;
        }
        let Some(last) = dma.address.checked_add(dma.limit) else {
            return status::INVALID_ADDRESS.0;
        };
        if last >= 1 << 47 || dma.address & 0xfff != 0 {
            return status::INVALID_ADDRESS.0;
        }
        let access = match dma.flags & 3 {
            0 | 2 => 4, // NV_DMA_ACCESS_READ_AND_WRITE
            1 => 0,
            _ => return status::INVALID_FLAGS.0,
        };
        let kind = match (dma.flags >> 16) & 3 {
            0 | 2 => 0,
            1 => 1 << 20,
            _ => return status::INVALID_FLAGS.0,
        };
        let target = if dma.allocation.is_none() {
            1 // NV_DMA_TARGET_NODE_PHYSICAL_NVM
        } else {
            2 + u32::from(dma.flags & (1 << 28) == 0)
        };
        // NVDISPLAY v03 channel/client/context hash function.
        let start = ((context & 0x3ff)
            ^ ((context >> 10) & 0x3ff)
            ^ ((context >> 20) & 0x3ff)
            ^ (((client & 0xff) << 2) | (context >> 30))
            ^ (((number & 0xf) << 6) | ((client >> 8) & 0x3f))
            ^ ((number >> 4) & 7)) as usize;
        let mut slot = None;
        for idx in (start..start + HASH_ENTRIES).map(|idx| idx & (HASH_ENTRIES - 1)) {
            let existing = &self.hash[idx];
            if existing.client == 0 {
                if slot.is_none() {
                    slot = Some(idx);
                }
            } else if (existing.client, existing.channel, existing.context) == (client, channel, context) {
                return status::STATE_IN_USE.0;
            }
        }
        let Some(slot) = slot else { return status::INSUFFICIENT_RESOURCES.0 };
        let allocation = match dma.allocation {
            Some(token) => {
                let allocation = unsafe { nv_rs_rmapi_os_retain_allocation(token) };
                if allocation.is_null() {
                    return status::INVALID_OBJECT_HANDLE.0;
                }
                allocation
            }
            None => core::ptr::null_mut(),
        };

        // Skip the first instance slot, which is reserved as the null instance.
        let instance = HASH_BYTES + INSTANCE_STRIDE * (slot as u64 + 1);
        let body = self.base + instance;
        mem.wr32(body, target | access | kind);
        mem.wr64(body + 4, dma.address >> 8);
        mem.wr64(body + 12, last >> 8);
        let entry = self.base + slot as u64 * 8;
        mem.wr32(entry, context);
        let key = (client & 0x3fff) | ((instance as u32 >> 5) << 14) | (number << 25);
        mem.wr32(entry + 4, key);
        let _ = mem.rd32(entry + 4);
        self.hash[slot] = Binding { client, channel, context, allocation };
        0
    }

    pub fn unbind(
        &mut self,
        mem: &Ga10xMem,
        client: u32,
        channel: Option<u32>,
        context: Option<u32>,
    ) -> bool {
        let mut found = false;
        for (slot, entry) in self.hash.iter_mut().enumerate() {
            if entry.client == 0 || entry.client != client
                || channel.is_some_and(|handle| entry.channel != handle)
                || context.is_some_and(|handle| entry.context != handle)
            {
                continue;
            }
            let address = self.base + slot as u64 * 8;
            mem.wr32(address + 4, 0);
            mem.wr32(address, 0);
            let _ = mem.rd32(address);
            if !entry.allocation.is_null() {
                unsafe { nv_rs_rmapi_os_put_allocation(entry.allocation) };
            }
            entry.client = 0;
            entry.allocation = core::ptr::null_mut();
            found = true;
        }
        found
    }

    pub fn release_after_shutdown(&mut self) {
        for entry in self.hash.iter_mut().chain(&mut self.push_buffers) {
            if !entry.allocation.is_null() {
                unsafe { nv_rs_rmapi_os_put_allocation(entry.allocation) };
                entry.allocation = core::ptr::null_mut();
            }
        }
    }
}
