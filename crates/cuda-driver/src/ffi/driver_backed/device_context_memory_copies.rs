//! Driver Api calls for devices, contexts and memory: cuDeviceGet, context create / destroy / push / pop,
//! synchronize, allocate / free, host-device copies, zeroing and the device-to-device weight and MoE down copies.

use super::{Api, BufferHandle, ContextHandle, CuContext, Error, Result, c_void, check};

impl Api {
    pub(crate) fn device(&self, ordinal: i32) -> Result<i32> {
        let mut value = 0;
        // SAFETY: resolved ABI, valid out pointer, ordinal prevalidated.
        check("cuDeviceGet", unsafe { (self.device)(&mut value, ordinal) })?;
        Ok(value)
    }
    pub(crate) fn create(&self, device: i32) -> Result<ContextHandle> {
        let mut context = std::ptr::null_mut();
        // SAFETY: exact legacy v2 THREE-argument ABI, zero flags, a device
        // returned by cuDeviceGet, and a valid writable context pointer.
        check("cuCtxCreate_v2", unsafe { (self.create)(&mut context, 0, device) })?;
        if context.is_null() {
            return Err(Error::InvalidDriverValue("cuCtxCreate_v2"));
        }
        Ok(ContextHandle(context as usize))
    }
    pub(crate) fn destroy(&self, context: ContextHandle) -> Result<()> {
        // SAFETY: this handle was created by this Api and remains owned by
        // the caller context. No buffer can outlive the borrow owner. This
        // API explicitly supports destroying a non-current owned context.
        check("cuCtxDestroy_v2", unsafe { (self.destroy)(context.0 as CuContext) })
    }
    pub(crate) fn push(&self, context: ContextHandle) -> Result<()> {
        // SAFETY: live private context, same creating thread (Rc owners).
        check("cuCtxPushCurrent_v2", unsafe { (self.push)(context.0 as CuContext) })
    }
    pub(crate) fn pop(&self) -> Result<ContextHandle> {
        let mut context = std::ptr::null_mut();
        // SAFETY: called after successful create/push on the same thread,
        // valid out pointer. Callers verify identity and poison on failure.
        check("cuCtxPopCurrent_v2", unsafe { (self.pop)(&mut context) })?;
        Ok(ContextHandle(context as usize))
    }
    pub(crate) fn synchronize(&self) -> Result<()> {
        if crate::compute_drain::local_drain() {
            // SAFETY: caller guard makes its live owned context current; stream 0 is the legacy default stream.
            return check("cuStreamSynchronize", unsafe { (self.stream_synchronize)(std::ptr::null_mut()) });
        }
        if crate::compute_drain::background() != 0 {
            // a chunk expert stream is in flight: queue a few more of its copies behind the work being
            // drained, then wait for the compute streams only (never for the copy stream)
            crate::prefetch_point();
            // SAFETY: caller guard makes its live owned context current; registered live streams.
            return crate::compute_drain::timed(5, || {
                crate::compute_drain::drain(|s| {
                    check("cuStreamSynchronize", unsafe { (self.stream_synchronize)(s as *mut c_void) })
                })
            });
        }
        // SAFETY: caller guard makes its live owned context current.
        check("cuCtxSynchronize", unsafe { (self.synchronize)() })
    }
    pub(crate) fn allocate(&self, bytes: usize) -> Result<BufferHandle> {
        crate::compute_drain::note_alloc("cuMemAlloc", bytes);
        let mut ptr = 0;
        // SAFETY: current-context guard; nonzero, bounded size validated
        // before mutation; valid u64 CUdeviceptr output on Linux64.
        crate::compute_drain::timed(0, || check("cuMemAlloc_v2", unsafe { (self.allocate)(&mut ptr, bytes) }))?;
        if ptr == 0 {
            return Err(Error::InvalidDriverValue("cuMemAlloc_v2"));
        }
        Ok(BufferHandle(ptr))
    }
    pub(crate) fn free(&self, buffer: BufferHandle) -> Result<()> {
        crate::compute_drain::note_alloc("cuMemFree", 0);
        // SAFETY: uniquely owned allocation, owner context is current.
        // Poisoned/uncertain contexts never enter this operation.
        crate::compute_drain::timed(1, || check("cuMemFree_v2", unsafe { (self.free)(buffer.0) }))
    }
    pub(crate) fn copy_from(&self, buffer: BufferHandle, owned: &[u8]) -> Result<()> {
        // SAFETY: buffer owner is current, exact allocation size checked,
        // and the caller owns this staging allocation. It synchronizes on
        // both success/error and leaks staging on ambiguous completion, so
        // the pointer stays valid even if the call retains it after return.
        if crate::compute_drain::zero_memset() && owned.len() <= 1 << 20 && owned.iter().all(|b| *b == 0) {
            // EXPERIMENT (chunk stream in flight): an all-zero upload is a device memset, which does not queue
            // behind the expert copies on the host-to-device copy engine
            return crate::compute_drain::timed(4, || {
                check("cuMemsetD8_v2", unsafe { (self.zero)(buffer.0, 0, owned.len()) })
            });
        }
        crate::compute_drain::timed(2, || {
            check("cuMemcpyHtoD_v2", unsafe { (self.copy_from)(buffer.0, owned.as_ptr().cast(), owned.len()) })
        })
    }
    pub(crate) fn copy_to(&self, buffer: BufferHandle, owned: &mut [u8]) -> Result<()> {
        // SAFETY: valid owned writable staging of exactly the allocation
        // size; current owner context; caller synchronizes or leaks as
        // above. No borrowed output is passed directly to the driver.
        crate::compute_drain::timed(3, || {
            check("cuMemcpyDtoH_v2", unsafe { (self.copy_to)(owned.as_mut_ptr().cast(), buffer.0, owned.len()) })
        })
    }
    pub(crate) fn zero(&self, destination: u64, bytes: usize) -> Result<()> {
        if destination == 0 || bytes == 0 {
            return Err(Error::InvalidSize);
        }
        // SAFETY: caller owns the current-context allocation and has
        // validated this exact nonzero extent before dispatch.
        crate::compute_drain::timed(4, || check("cuMemsetD8_v2", unsafe { (self.zero)(destination, 0, bytes) }))
    }
    pub(crate) fn copy_mmq_weight(&self, destination: BufferHandle, source: BufferHandle, bytes: usize) -> Result<()> {
        if !matches!(bytes, 627200 | 524800 | 704000 | 870400 | 921600 | 460800) {
            return Err(Error::InvalidProjectionShape);
        }
        // SAFETY: the closed MMQ facade validates actual same-context,
        // disjoint whole raw source and padded destination allocations.
        // Owners stay borrowed until synchronize/pop, with poison on uncertainty.
        crate::compute_drain::timed(6, || {
            check("cuMemcpyDtoD_v2", unsafe { (self.copy_moe_down)(destination.0, source.0, bytes) })
        })
    }
    pub(crate) fn copy_moe_down(&self, destination: BufferHandle, source: BufferHandle) -> Result<()> {
        // SAFETY: facade admits exact same-context disjoint owned extents,
        // a checked ten-slot destination address and exactly10240 bytes.
        // Both allocations remain borrowed until sync and context restore;
        // ambiguous completion poisons their context before any later free.
        crate::compute_drain::timed(6, || {
            check("cuMemcpyDtoD_v2", unsafe { (self.copy_moe_down)(destination.0, source.0, 10_240) })
        })
    }
    pub(crate) fn copy_original_down_group(
        &self,
        destination: BufferHandle,
        source: BufferHandle,
        bytes: usize,
    ) -> Result<()> {
        if bytes == 0 || !bytes.is_multiple_of(10_240) || bytes > 8192 * 10 * 10_240 {
            return Err(Error::InvalidProjectionShape);
        }
        // SAFETY: actual affine grouped Down producer and prompt arena
        // supply disjoint checked extents; both survive sync and pop.
        crate::compute_drain::timed(6, || {
            check("cuMemcpyDtoD_v2", unsafe { (self.copy_moe_down)(destination.0, source.0, bytes) })
        })
    }
    pub(crate) fn copy_moe_group_column(&self, destination: BufferHandle, source: BufferHandle) -> Result<()> {
        // SAFETY: facade admits exact same-context disjoint owned extents,
        // a checked 64-column destination address and exactly2560 bytes.
        // Both allocations remain borrowed until sync and context restore;
        // ambiguous completion poisons their context before any later free.
        crate::compute_drain::timed(6, || {
            check("cuMemcpyDtoD_v2", unsafe { (self.copy_moe_down)(destination.0, source.0, 2560) })
        })
    }
}
