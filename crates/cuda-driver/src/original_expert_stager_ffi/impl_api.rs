//! Moved out of the parent module by STRA-338: impl Api.

#[allow(unused_imports)]
use super::*;

impl Api {
    pub(crate) fn record(&self, event: usize, stream: usize) -> Result<()> {
        // SAFETY: C ABI call with plain handle values; the event/stream are live handles owned by the caller (never dereferenced here).
        check("cuEventRecord", unsafe {
            (self.event_record)(event as Handle, stream as Handle)
        })
    }
    pub(crate) fn wait(&self, stream: usize, event: usize) -> Result<()> {
        // SAFETY: C ABI call with plain handle values; the event/stream are live handles owned by the caller (never dereferenced here).
        check("cuStreamWaitEvent", unsafe {
            (self.stream_wait)(stream as Handle, event as Handle, 0)
        })
    }
    pub(crate) fn copy_slot(
        &self,
        destination: BufferHandle,
        source: WorkerSlot,
        bytes: usize,
        stream: usize,
    ) -> Result<()> {
        destination.validate_extent(bytes)?;
        if bytes == 0 || bytes > source.bytes || source.address == 0 {
            return Err(Error::InvalidSize);
        }
        // SAFETY: destination extent validated, `0 < bytes <= source.bytes`, `source.address != 0`: a slot buffer the stager keeps
        // (pinned: cuMemFreeHost'd, pageable: Vec dropped) only after the slot's recorded event was synchronized (`close_inner`).
        check("cuMemcpyHtoDAsync_v2", unsafe {
            (self.copy)(
                destination.0,
                source.address as *const c_void,
                bytes,
                stream as Handle,
            )
        })
    }

    pub(crate) fn load() -> Result<Self> {
        let l =
            // SAFETY: fixed NUL-terminated library name and flags.
            unsafe { libc::dlopen(c"libcuda.so.1".as_ptr(), libc::RTLD_NOW | libc::RTLD_LOCAL) };
        if l.is_null() {
            return Err(Error::LibraryUnavailable);
        }
        struct Opening(Handle);
        impl Drop for Opening {
            fn drop(&mut self) {
                // SAFETY: `self.0` is the live handle `dlopen` returned above; closed once, only on the early-return paths of `load`.
                unsafe {
                    libc::dlclose(self.0);
                }
            }
        }
        let opening = Opening(l);
        fn symbol(l: Handle, n: &'static CStr) -> Result<Handle> {
            // SAFETY: live dlopen handle and a NUL-terminated static symbol name.
            let p = unsafe { libc::dlsym(l, n.as_ptr()) };
            if p.is_null() {
                Err(Error::MissingSymbol(n.to_str().unwrap_or("Stager symbol")))
            } else {
                Ok(p)
            }
        }
        macro_rules! sym {
            ($n:literal,$t:ty) => {
                // SAFETY: non-null address of the named CUDA Driver symbol; every `$t` is that symbol's exact Linux64 C signature.
                unsafe { std::mem::transmute::<Handle, $t>(symbol(l, $n)?) }
            };
        }
        let result = Self {
            library: l as usize,
            host_alloc: sym!(c"cuMemHostAlloc", HostAlloc),
            host_free: sym!(c"cuMemFreeHost", HandleCall),
            event_create: sym!(c"cuEventCreate", EventCreate),
            event_destroy: sym!(c"cuEventDestroy_v2", HandleCall),
            event_sync: sym!(c"cuEventSynchronize", HandleCall),
            event_query: sym!(c"cuEventQuery", HandleCall),
            event_record: sym!(c"cuEventRecord", EventRecord),
            stream_wait: sym!(c"cuStreamWaitEvent", StreamWait),
            copy: sym!(c"cuMemcpyHtoDAsync_v2", Copy),
            push: sym!(c"cuCtxPushCurrent_v2", HandleCall),
            pop: sym!(c"cuCtxPopCurrent_v2", Pop),
            event_elapsed: sym!(c"cuEventElapsedTime", Elapsed),
        };
        std::mem::forget(opening);
        Ok(result)
    }
    pub(crate) fn host_buffer(&self, bytes: usize) -> Result<HostBuffer> {
        if bytes == 0 {
            return Err(Error::InvalidSize);
        }
        let mut p = std::ptr::null_mut();
        // SAFETY: valid out pointer and non-zero size; flags 0. A zero code with a null pointer is rejected right after.
        let code = unsafe { (self.host_alloc)(&mut p, bytes, 0) };
        if code == 0 {
            if p.is_null() {
                return Err(Error::InvalidDriverValue("cuMemHostAlloc"));
            }
            return Ok(HostBuffer {
                address: p as usize,
                bytes,
                pinned: true,
                pageable: None,
            });
        }
        // Original cudaHostAlloc-default refusal uses pageable fallback. Driver calls
        // have no runtime last-error slot to clear. All other event/copy errors remain fatal.
        let mut data = Vec::new();
        data.try_reserve_exact(bytes)
            .map_err(|_| Error::HostAllocation)?;
        data.resize(bytes, 0);
        let address = data.as_mut_ptr() as usize;
        Ok(HostBuffer {
            address,
            bytes,
            pinned: false,
            pageable: Some(data),
        })
    }
    pub(crate) fn free_buffer(&self, buffer: &mut HostBuffer) -> Result<()> {
        if buffer.address == 0 {
            return Ok(());
        }
        if buffer.pinned {
            // SAFETY: `address` is the base `cuMemHostAlloc` returned for this (`pinned`) buffer and is freed once (zeroed after).
            // Callers free only after every DMA from it completed (events synchronized) and the Context is entered.
            check("cuMemFreeHost", unsafe {
                (self.host_free)(buffer.address as Handle)
            })?;
        }
        buffer.address = 0;
        buffer.pageable.take();
        Ok(())
    }
    pub(crate) fn event_create(&self) -> Result<usize> {
        let mut p = std::ptr::null_mut();
        // SAFETY: valid out pointer; flags DISABLE_TIMING.
        check("cuEventCreate", unsafe { (self.event_create)(&mut p, 2) })?;
        if p.is_null() {
            Err(Error::InvalidDriverValue("cuEventCreate"))
        } else {
            Ok(p as usize)
        }
    }
    /// A timing event (LELEKA_PREFILL_COPY_STATS): the same as `event_create` with timestamps enabled.
    pub(crate) fn event_create_timing(&self) -> Result<usize> {
        let mut p = std::ptr::null_mut();
        check("cuEventCreate", unsafe { (self.event_create)(&mut p, 0) })?;
        if p.is_null() { Err(Error::InvalidDriverValue("cuEventCreate")) } else { Ok(p as usize) }
    }
    /// Milliseconds between two completed timing events.
    pub(crate) fn event_elapsed_ms(&self, start: usize, end: usize) -> Result<f32> {
        let mut ms = 0f32;
        check("cuEventElapsedTime", unsafe { (self.event_elapsed)(&mut ms, start as Handle, end as Handle) })?;
        Ok(ms)
    }
    pub(crate) fn event_destroy(&self, event: usize) -> Result<()> {
        // SAFETY: event created by `event_create`, destroyed once by the owner after it was synchronized.
        check("cuEventDestroy_v2", unsafe {
            (self.event_destroy)(event as Handle)
        })
    }
    pub(crate) fn event_sync(&self, event: usize) -> Result<()> {
        // SAFETY: live event handle owned by the caller.
        check("cuEventSynchronize", unsafe {
            (self.event_sync)(event as Handle)
        })
    }
    /// `cuEventQuery`: `Ok(true)` once complete, `Ok(false)` while pending (CUDA_ERROR_NOT_READY = 600).
    pub(crate) fn event_query(&self, event: usize) -> Result<bool> {
        // SAFETY: live event handle owned by the caller.
        match unsafe { (self.event_query)(event as Handle) } {
            0 => Ok(true),
            600 => Ok(false),
            code => Err(Error::Driver { operation: "cuEventQuery", code }),
        }
    }
    /// One H2D copy of `bytes` from a host address the caller retains (a page-locked bank range) into
    /// `destination` on `stream`.
    pub(crate) fn copy_raw(
        &self,
        destination: BufferHandle,
        source: usize,
        bytes: usize,
        stream: usize,
    ) -> Result<()> {
        destination.validate_extent(bytes)?;
        if bytes == 0 || source == 0 {
            return Err(Error::InvalidSize);
        }
        // SAFETY: destination extent validated, `source` is a page-locked bank range the caller keeps registered and alive
        // (bank `Rc` retained) until the stream that carries this copy is drained.
        check("cuMemcpyHtoDAsync_v2", unsafe {
            (self.copy)(destination.0, source as *const c_void, bytes, stream as Handle)
        })
    }
    pub(crate) fn context_token(handle: ContextHandle) -> usize {
        handle.0
    }
    pub(crate) fn worker_enter(&self, context: usize) -> Result<()> {
        // SAFETY: `context` is the live CUcontext token of the actor's Context; popped again by `worker_leave` on the same thread.
        check("cuCtxPushCurrent_v2", unsafe {
            (self.push)(context as Handle)
        })
    }
    pub(crate) fn worker_leave(&self, context: usize) -> Result<()> {
        let mut p = std::ptr::null_mut();
        // SAFETY: valid out pointer.
        check("cuCtxPopCurrent_v2", unsafe { (self.pop)(&mut p) })?;
        if p as usize == context {
            Ok(())
        } else {
            Err(Error::UnexpectedContext)
        }
    }
    pub(crate) fn issue(
        &self,
        destination: BufferHandle,
        source: &HostBuffer,
        bytes: usize,
        stream: usize,
        event: usize,
    ) -> Result<()> {
        destination.validate_extent(bytes)?;
        if bytes == 0 || bytes > source.bytes || source.address == 0 {
            return Err(Error::InvalidSize);
        }
        // SAFETY: as `copy_slot`: validated destination extent; `source` is a slot buffer owned by the stager until its event (recorded below) completed.
        check("cuMemcpyHtoDAsync_v2", unsafe {
            (self.copy)(
                destination.0,
                source.address as *const c_void,
                bytes,
                stream as Handle,
            )
        })?;
        // SAFETY: C ABI call with plain handle values; the event/stream are live handles owned by the caller (never dereferenced here).
        check("cuEventRecord", unsafe {
            (self.event_record)(event as Handle, stream as Handle)
        })
    }
}
