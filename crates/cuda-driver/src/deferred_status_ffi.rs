//! Audited child of ffi (claude/schedule): the few asynchronous driver calls the deferred guard status block needs
//! (`LELEKA_PREFILL_DEFER_GUARDS`, see deferred_status.rs): a device memset and a device-to-host copy on a stream,
//! pinned host buffers, and events with cross-stream waits. Nothing here owns a device allocation or a stream; the
//! host buffers are owned by `HostBuffer` and freed by `Api::free_host`. Callers keep the context current (their
//! `enter()` guard) and keep every device allocation alive until the event of the copy that reads it has been waited
//! for.
use super::BufferHandle;
use crate::{Error, Result};
use std::ffi::{CStr, c_void};
type Handle = *mut c_void;
type HostAlloc = unsafe extern "C" fn(*mut Handle, usize, u32) -> i32;
type HandleCall = unsafe extern "C" fn(Handle) -> i32;
type EventCreate = unsafe extern "C" fn(*mut Handle, u32) -> i32;
type EventRecord = unsafe extern "C" fn(Handle, Handle) -> i32;
type StreamWait = unsafe extern "C" fn(Handle, Handle, u32) -> i32;
type DtoHAsync = unsafe extern "C" fn(*mut c_void, u64, usize, Handle) -> i32;
type MemsetAsync = unsafe extern "C" fn(u64, u8, usize, Handle) -> i32;
fn check(name: &'static str, code: i32) -> Result<()> {
    if code == 0 { Ok(()) } else { Err(Error::Driver { operation: name, code }) }
}
pub(crate) struct HostBuffer {
    address: usize,
    bytes: usize,
}
impl HostBuffer {
    pub(crate) fn bytes(&self) -> usize {
        self.bytes
    }
    /// The first `len` bytes. SAFETY contract (checked by the caller's protocol, not here): the event of the last copy
    /// into this buffer has completed, and no copy into it is in flight.
    pub(crate) fn view(&self, len: usize) -> Result<&[u8]> {
        if len > self.bytes {
            return Err(Error::InvalidSize);
        }
        // SAFETY: `address` is a live pinned allocation of `bytes` bytes owned by `self`; `len <= bytes`; the
        // protocol above guarantees no concurrent writer.
        Ok(unsafe { std::slice::from_raw_parts(self.address as *const u8, len) })
    }
}
// usize is the real dlopen handle; the table holds only immutable C ABI function pointers.
pub(crate) struct Api {
    library: usize,
    host_alloc: HostAlloc,
    host_free: HandleCall,
    event_create: EventCreate,
    event_destroy: HandleCall,
    event_sync: HandleCall,
    event_record: EventRecord,
    stream_wait: StreamWait,
    dtoh: DtoHAsync,
    memset: MemsetAsync,
}
impl Drop for Api {
    fn drop(&mut self) {
        // SAFETY: the handle returned by dlopen in `load`, closed once.
        unsafe {
            libc::dlclose(self.library as Handle);
        }
    }
}
/// A dlopen handle that is closed again unless `Api::load` forgets it once every symbol resolved.
struct Opening(Handle);
impl Drop for Opening {
    fn drop(&mut self) {
        // SAFETY: dlopen handle not yet transferred to `Api`.
        unsafe {
            libc::dlclose(self.0);
        }
    }
}
fn symbol(l: Handle, n: &'static CStr) -> Result<Handle> {
    // SAFETY: valid dlopen handle and NUL-terminated name.
    let p = unsafe { libc::dlsym(l, n.as_ptr()) };
    if p.is_null() { Err(Error::MissingSymbol(n.to_str().unwrap_or("deferred status symbol"))) } else { Ok(p) }
}
impl Api {
    pub(crate) fn load() -> Result<Self> {
        // SAFETY: NUL-terminated literal name.
        let l = unsafe { libc::dlopen(c"libcuda.so.1".as_ptr(), libc::RTLD_NOW | libc::RTLD_LOCAL) };
        if l.is_null() {
            return Err(Error::LibraryUnavailable);
        }
        let opening = Opening(l);
        macro_rules! sym {
            ($n:literal,$t:ty) => {
                // SAFETY: the CUDA driver ABI of this symbol is exactly the declared function type.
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
            event_record: sym!(c"cuEventRecord", EventRecord),
            stream_wait: sym!(c"cuStreamWaitEvent", StreamWait),
            dtoh: sym!(c"cuMemcpyDtoHAsync_v2", DtoHAsync),
            memset: sym!(c"cuMemsetD8Async", MemsetAsync),
        };
        std::mem::forget(opening);
        Ok(result)
    }
    pub(crate) fn host_buffer(&self, bytes: usize) -> Result<HostBuffer> {
        if bytes == 0 {
            return Err(Error::InvalidSize);
        }
        let mut p = std::ptr::null_mut();
        // SAFETY: valid out pointer, nonzero size, flags 0 (plain page-locked memory).
        check("cuMemHostAlloc", unsafe { (self.host_alloc)(&mut p, bytes, 0) })?;
        if p.is_null() {
            return Err(Error::InvalidDriverValue("cuMemHostAlloc"));
        }
        Ok(HostBuffer { address: p as usize, bytes })
    }
    pub(crate) fn free_host(&self, buffer: HostBuffer) -> Result<()> {
        // SAFETY: the address came from `host_buffer`; the caller has waited for every copy into it.
        check("cuMemFreeHost", unsafe { (self.host_free)(buffer.address as Handle) })
    }
    pub(crate) fn event(&self) -> Result<usize> {
        let mut e = std::ptr::null_mut();
        // SAFETY: valid out pointer; flags 2 = CU_EVENT_DISABLE_TIMING.
        check("cuEventCreate", unsafe { (self.event_create)(&mut e, 2) })?;
        Ok(e as usize)
    }
    pub(crate) fn destroy_event(&self, event: usize) -> Result<()> {
        // SAFETY: event created by `event`, no pending waits the caller still needs.
        check("cuEventDestroy_v2", unsafe { (self.event_destroy)(event as Handle) })
    }
    pub(crate) fn record(&self, event: usize, stream: usize) -> Result<()> {
        // SAFETY: live event and stream handles of the current context.
        check("cuEventRecord", unsafe { (self.event_record)(event as Handle, stream as Handle) })
    }
    /// Block the host until the event has completed (a spin wait is the driver default).
    pub(crate) fn wait_host(&self, event: usize) -> Result<()> {
        // SAFETY: live event of the current context.
        check("cuEventSynchronize", unsafe { (self.event_sync)(event as Handle) })
    }
    /// Order `stream` (0 = the legacy default stream) after the work recorded in `event`, device side.
    pub(crate) fn wait_stream(&self, stream: usize, event: usize) -> Result<()> {
        // SAFETY: live event and stream (or the null stream) of the current context.
        check("cuStreamWaitEvent", unsafe { (self.stream_wait)(stream as Handle, event as Handle, 0) })
    }
    pub(crate) fn zero_async(&self, buffer: BufferHandle, bytes: usize, stream: usize) -> Result<()> {
        if bytes == 0 {
            return Err(Error::InvalidSize);
        }
        buffer.validate_extent(bytes)?;
        // SAFETY: validated extent of a live allocation of the current context; stream handle of the same context.
        check("cuMemsetD8Async", unsafe { (self.memset)(buffer.0, 0, bytes, stream as Handle) })
    }
    pub(crate) fn read_async(
        &self,
        host: &HostBuffer,
        source: BufferHandle,
        bytes: usize,
        stream: usize,
    ) -> Result<()> {
        if bytes == 0 || bytes > host.bytes {
            return Err(Error::InvalidSize);
        }
        source.validate_extent(bytes)?;
        // SAFETY: pinned destination of at least `bytes`, validated device extent, same-context stream; the caller
        // keeps both alive and does not read or reuse the host buffer before the event recorded after this copy has
        // completed.
        check("cuMemcpyDtoHAsync_v2", unsafe {
            (self.dtoh)(host.address as *mut c_void, source.0, bytes, stream as Handle)
        })
    }
}
