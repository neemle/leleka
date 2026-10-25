//! Audited child of ffi. Only the closed Stager creates these address records.
//! Actors retain real immutable bank spans, host buffers and destination owners
//! until worker join AND DMA drain. No Context/Rc/session crosses a thread.
use super::{BufferHandle, ContextHandle};
use crate::{Error, Result};
use std::ffi::{CStr, c_void};
type Handle = *mut c_void;
type HostAlloc = unsafe extern "C" fn(*mut Handle, usize, u32) -> i32;
type HandleCall = unsafe extern "C" fn(Handle) -> i32;
type EventCreate = unsafe extern "C" fn(*mut Handle, u32) -> i32;
type EventRecord = unsafe extern "C" fn(Handle, Handle) -> i32;
type StreamWait = unsafe extern "C" fn(Handle, Handle, u32) -> i32;
type Copy = unsafe extern "C" fn(u64, *const c_void, usize, Handle) -> i32;
type Pop = unsafe extern "C" fn(*mut Handle) -> i32;
type Elapsed = unsafe extern "C" fn(*mut f32, Handle, Handle) -> i32;
fn check(name: &'static str, code: i32) -> Result<()> {
    if code == 0 {
        Ok(())
    } else {
        Err(Error::Driver {
            operation: name,
            code,
        })
    }
}
// usize is the real dlopen handle, not a CUDA owner. This auto-Send/Sync table
// holds only immutable C ABI function pointers; there is no unsafe Send impl.
pub(crate) struct Api {
    library: usize,
    host_alloc: HostAlloc,
    host_free: HandleCall,
    event_create: EventCreate,
    event_destroy: HandleCall,
    event_sync: HandleCall,
    event_query: HandleCall,
    event_record: EventRecord,
    stream_wait: StreamWait,
    copy: Copy,
    push: HandleCall,
    pop: Pop,
    event_elapsed: Elapsed,
}
impl Drop for Api {
    fn drop(&mut self) {
        // SAFETY: `library` is the single dlopen reference taken by `load`; workers hold `Arc<Api>` clones, so this runs after the last user of any function pointer.
        unsafe {
            libc::dlclose(self.library as Handle);
        }
    }
}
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
// Actual fallback allocation remains on the actor. Workers receive only this
// allocation's checked address, never a Vec/Rc or thread-confined CUDA owner.
pub(crate) struct HostBuffer {
    address: usize,
    bytes: usize,
    pinned: bool,
    pageable: Option<Vec<u8>>,
}
impl HostBuffer {
    pub(crate) fn pinned(&self) -> bool {
        self.pinned
    }
    pub(crate) fn capacity(&self) -> usize {
        self.pageable.as_ref().map_or(self.bytes, Vec::capacity)
    }
    pub(crate) fn slot(&self, event: usize) -> WorkerSlot {
        WorkerSlot {
            address: self.address,
            bytes: self.bytes,
            event,
        }
    }
}
#[derive(Clone, Copy)]
pub(crate) struct WorkerSlot {
    address: usize,
    bytes: usize,
    pub(crate) event: usize,
}
#[derive(Clone, Copy)]
pub(crate) struct CopyJob {
    source: [(usize, usize); 3],
    bytes: usize,
}
impl CopyJob {
    // Audit: the slices' lifetimes are erased into raw addresses here, and `copy_to` (a safe fn) dereferences
    // them later on a worker thread. Crate-private; sound only because every caller (`Source::job`/`raw_at`)
    // borrows them from owners the stager retains until its workers are joined.
    pub(crate) fn from_slices(parts: [&[u8]; 3], slot_capacity: usize) -> Result<Self> {
        let mut bytes = 0usize;
        let mut source = [(0, 0); 3];
        for (i, part) in parts.into_iter().enumerate() {
            if part.is_empty() {
                return Err(Error::InvalidSize);
            }
            bytes = bytes.checked_add(part.len()).ok_or(Error::InvalidSize)?;
            source[i] = (part.as_ptr() as usize, part.len());
        }
        if bytes > slot_capacity {
            return Err(Error::InvalidSize);
        }
        Ok(Self { source, bytes })
    }
    pub(crate) fn bytes(&self) -> usize {
        self.bytes
    }
    pub(crate) fn copy_to(&self, slot: WorkerSlot) -> Result<()> {
        if self.bytes > slot.bytes || slot.address == 0 {
            return Err(Error::InvalidSize);
        }
        let mut offset = 0usize;
        for (source, bytes) in self.source {
            let destination = slot.address.checked_add(offset).ok_or(Error::InvalidSize)?;
            let source_end = source.checked_add(bytes).ok_or(Error::InvalidSize)?;
            let destination_end = destination.checked_add(bytes).ok_or(Error::InvalidSize)?;
            if source == 0 || (source < destination_end && destination < source_end) {
                return Err(Error::InvalidSize);
            }
            // SAFETY: private construction used initialized immutable retained bank
            // slices; actor holds them until active==0. The claimed ring slot cannot
            // be overwritten until its recorded DMA event completes, and every active
            // claim is generation-fenced. Buffers outlive all joined workers.
            // Audit: after `Shared::stop` (abort/drain) the `issued` wait is released, so a late
            // worker may write a slot whose earlier job is still being copied by another worker or
            // whose DMA was never issued; that batch is being abandoned (never read), and the slot
            // buffers are freed only after every worker joined, so this stays confined to dead bytes.
            unsafe {
                std::ptr::copy_nonoverlapping(source as *const u8, destination as *mut u8, bytes);
            }
            offset = offset.checked_add(bytes).ok_or(Error::InvalidSize)?;
        }
        Ok(())
    }
}

pub(crate) struct ExpertFileMap {
    address: usize,
    bytes: usize,
}
impl ExpertFileMap {
    pub(crate) fn open(
        owner: &leleka_model_format::qwen4exp::FileExpertSourceLease,
    ) -> Result<Self> {
        #[cfg(unix)]
        use std::os::fd::AsRawFd;
        owner.validate_current().map_err(|_| Error::InvalidSize)?;
        let bytes = usize::try_from(owner.indexed_bytes()).map_err(|_| Error::InvalidSize)?;
        if bytes == 0 {
            return Err(Error::InvalidSize);
        }
        // SAFETY: actual admitted regular-file FD/extent, retained by Source through
        // all workers and DMA. Published stable-source contract forbids in-place writes.
        // Audit RISK: a file truncated after the `validate_current` checks faults (SIGBUS) on the
        // missing pages; this is the same contract as `VerifiedGgufFile`, not detectable here.
        #[cfg(unix)]
        let ptr = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                bytes,
                libc::PROT_READ,
                libc::MAP_SHARED,
                owner.file().as_raw_fd(),
                0,
            )
        };
        #[cfg(unix)]
        if ptr == libc::MAP_FAILED {
            return Err(Error::HostAllocation);
        }
        // Windows: a read-only view of the whole file (CreateFileMapping + MapViewOfFile); the same contract as the Linux mmap above.
        #[cfg(windows)]
        let ptr = {
            use std::os::windows::io::AsRawHandle;
            // SAFETY: the admitted regular-file handle, retained by Source through all workers and DMA.
            unsafe { libc::map_file_readonly(owner.file().as_raw_handle().cast(), 0, bytes) }
        };
        #[cfg(windows)]
        if ptr.is_null() {
            return Err(Error::HostAllocation);
        }
        #[cfg(unix)]
        if ptr.is_null() {
            // SAFETY: `ptr` is the mapping (at address 0) that `mmap` just returned, `bytes` the length mapped; nothing references it yet.
            unsafe {
                libc::munmap(ptr, bytes);
            }
            return Err(Error::InvalidSize);
        }
        let map = Self {
            address: ptr as usize,
            bytes,
        };
        owner.validate_current().map_err(|_| Error::InvalidSize)?;
        Ok(map)
    }
    pub(crate) fn part(&self, absolute: u64, bytes: usize) -> Result<&[u8]> {
        let first = usize::try_from(absolute).map_err(|_| Error::InvalidSize)?;
        if first.checked_add(bytes).is_none_or(|n| n > self.bytes) {
            return Err(Error::InvalidSize);
        }
        // SAFETY: range checked inside live readonly mmap whose actual file is retained.
        Ok(unsafe { std::slice::from_raw_parts((self.address + first) as *const u8, bytes) })
    }
}
impl Drop for ExpertFileMap {
    fn drop(&mut self) {
        // SAFETY: exact base/length `mmap` returned. Every `&[u8]` from `part` borrows `&self`; the raw addresses copied into worker `CopyJob`s
        // are only dereferenced until the stager has joined its workers (`close_inner`), which happens before the `Source` holding this map drops.
        #[cfg(unix)]
        unsafe {
            libc::munmap(self.address as *mut c_void, self.bytes);
        }
        #[cfg(windows)]
        unsafe {
            libc::unmap_file(self.address as *mut c_void);
        }
    }
}
impl CopyJob {
    pub(crate) fn owned_blob(&self) -> Result<Box<[u8]>> {
        let mut data = Vec::new();
        data.try_reserve_exact(self.bytes)
            .map_err(|_| Error::HostAllocation)?;
        if data.capacity() > self.bytes {
            return Err(Error::BudgetExceeded);
        }
        data.resize(self.bytes, 0);
        self.copy_to(WorkerSlot {
            address: data.as_mut_ptr() as usize,
            bytes: data.len(),
            event: 0,
        })?;
        Ok(data.into_boxed_slice())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A `CopyJob` keeps only raw addresses; its own checks are what bound the worker's `copy_nonoverlapping`.
    #[test]
    fn copy_job_is_bounded_by_the_slot_and_refuses_empty_or_overlapping_parts() {
        let (a, b, c) = ([1u8; 4], [2u8; 6], [3u8; 2]);
        assert!(CopyJob::from_slices([&a, &b, &c], 11).is_err(), "12 bytes into an 11-byte slot");
        assert!(CopyJob::from_slices([&a, &[], &c], 64).is_err(), "empty part");
        let job = CopyJob::from_slices([&a, &b, &c], 12).unwrap();
        assert_eq!(job.bytes(), 12);
        let mut slot = vec![0u8; 12];
        let at = |bytes| WorkerSlot { address: slot.as_ptr() as usize, bytes, event: 0 };
        assert!(job.copy_to(at(11)).is_err(), "slot smaller than the job");
        assert!(slot.iter().all(|b| *b == 0), "nothing written on refusal");
        assert!(job.copy_to(WorkerSlot { address: 0, bytes: 12, event: 0 }).is_err());
        job.copy_to(WorkerSlot { address: slot.as_mut_ptr() as usize, bytes: 12, event: 0 }).unwrap();
        assert_eq!(slot, [1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 3, 3]);
        // a destination that overlaps a source is refused before any byte moves
        let mut shared = vec![9u8; 16];
        let overlapping = CopyJob::from_slices([&shared[0..4], &shared[4..10], &shared[10..12]], 12).unwrap();
        let base = shared.as_mut_ptr() as usize;
        assert!(overlapping.copy_to(WorkerSlot { address: base + 2, bytes: 12, event: 0 }).is_err());
        assert!(shared.iter().all(|b| *b == 9));
    }

    /// `part` is the only way a worker source slice is made from the mapping.
    #[test]
    fn expert_file_map_part_is_bounded_by_the_mapping() {
        #[cfg(windows)]
        let ptr = {
            use std::os::windows::io::AsRawHandle;
            let path = std::env::temp_dir().join(format!("leleka-expert-map-{}.bin", std::process::id()));
            std::fs::write(&path, vec![7u8; 8192]).unwrap();
            let file = std::fs::File::open(&path).unwrap();
            // SAFETY: a live handle; the view is unmapped by the map's own Drop (the file may be deleted afterwards).
            let view = unsafe { libc::map_file_readonly(file.as_raw_handle().cast(), 0, 8192) };
            drop(file);
            let _ = std::fs::remove_file(&path);
            view
        };
        #[cfg(unix)]
        // SAFETY: anonymous private mapping; unmapped by the map's own Drop.
        let ptr = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                8192,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
                -1,
                0,
            )
        };
        #[cfg(unix)]
        assert_ne!(ptr, libc::MAP_FAILED);
        #[cfg(windows)]
        assert!(!ptr.is_null());
        let map = ExpertFileMap { address: ptr as usize, bytes: 8192 };
        assert_eq!(map.part(0, 8192).unwrap().len(), 8192);
        assert_eq!(map.part(8191, 1).unwrap().len(), 1);
        assert!(map.part(0, 8193).is_err());
        assert!(map.part(8192, 1).is_err());
        assert!(map.part(8191, 2).is_err());
        assert!(map.part(u64::MAX, 1).is_err());
        assert!(map.part(1, usize::MAX).is_err());
    }
}
