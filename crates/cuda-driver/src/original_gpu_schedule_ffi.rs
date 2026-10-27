//! Private CUDA Driver ABI, matching Original runtime stream/event/graph calls.
use crate::{Error, Result};
#[cfg(all(
    feature = "cuda-driver",
    any(target_os = "linux", target_os = "windows"),
    target_pointer_width = "64"
))]
mod platform {
    use super::*;
    use std::ffi::{CStr, c_void};
    type Handle = *mut c_void;
    struct Library(Handle);
    impl Drop for Library {
        fn drop(&mut self) {
            if !self.0.is_null() {
                // SAFETY: `self.0` is the live, non-null dlopen handle; closed once when the table (or a failed `load`) drops.
                unsafe {
                    libc::dlclose(self.0);
                }
            }
        }
    }
    fn check(name: &'static str, n: i32) -> Result<()> {
        if n == 0 {
            Ok(())
        } else {
            Err(Error::Driver {
                operation: name,
                code: n,
            })
        }
    }
    type StreamCreate = unsafe extern "C" fn(*mut Handle, u32) -> i32;
    type StreamCall = unsafe extern "C" fn(Handle) -> i32;
    type StreamPriority = unsafe extern "C" fn(Handle, *mut i32) -> i32;
    type StreamWait = unsafe extern "C" fn(Handle, Handle, u32) -> i32;
    type EventCreate = unsafe extern "C" fn(*mut Handle, u32) -> i32;
    type EventCall = unsafe extern "C" fn(Handle) -> i32;
    type EventRecord = unsafe extern "C" fn(Handle, Handle) -> i32;
    type EventElapsed = unsafe extern "C" fn(*mut f32, Handle, Handle) -> i32;
    type Begin = unsafe extern "C" fn(Handle, u32) -> i32;
    type End = unsafe extern "C" fn(Handle, *mut Handle) -> i32;
    type Nodes = unsafe extern "C" fn(Handle, *mut Handle, *mut usize) -> i32;
    type Instantiate = unsafe extern "C" fn(*mut Handle, Handle, u64) -> i32;
    type GraphCall = unsafe extern "C" fn(Handle) -> i32;
    type GraphStream = unsafe extern "C" fn(Handle, Handle) -> i32;
    type CopyH2d = unsafe extern "C" fn(u64, *const c_void, usize, Handle) -> i32;
    type HostFn = unsafe extern "C" fn(*mut c_void);
    /// `cuMemcpyBatchAsync_v2` (CUDA 12.8+/13): dsts, srcs, sizes, count, attrs, attrsIdxs, numAttrs, stream.
    type CopyBatch = unsafe extern "C" fn(*mut u64, *mut u64, *mut usize, usize, *mut BatchAttributes, *mut usize, usize, Handle) -> i32;
    /// `cuStreamWriteValue32_v2`: stream, device address, value, flags.
    type WriteValue = unsafe extern "C" fn(Handle, u64, u32, u32) -> i32;
    /// `CUmemcpyAttributes`: srcAccessOrder, srcLocHint {type, id}, dstLocHint {type, id}, flags.
    #[repr(C)]
    #[derive(Clone, Copy)]
    struct BatchAttributes {
        src_access_order: u32,
        src_loc: [i32; 2],
        dst_loc: [i32; 2],
        flags: u32,
    }
    type LaunchHostFn = unsafe extern "C" fn(Handle, HostFn, *mut c_void) -> i32;
    /// One `fetch_dma` flag raise: the mapped host word and the ring value it must reach.
    struct Raise {
        word: usize,
        value: u32,
    }
    /// `cudaLaunchHostFunc` body of `Verifier::fetch_dma`: `raise_flag(flag, value)` (only rises).
    unsafe extern "C" fn raise_after_copies(data: *mut c_void) {
        // SAFETY: `data` is the Box leaked by `raise_u32_after` for exactly this one call.
        let raise = unsafe { Box::from_raw(data.cast::<Raise>()) };
        // SAFETY: the word is a 4-byte-aligned mapped host allocation the verifier bank keeps alive until the
        // context is synchronized at its close, after every host function of its streams has run.
        let word = unsafe { &*(raise.word as *const std::sync::atomic::AtomicU32) };
        word.fetch_max(raise.value, std::sync::atomic::Ordering::SeqCst);
    }
    /// The no-op host function of the callback-thread warm-up.
    #[cfg(target_os = "linux")]
    unsafe extern "C" fn noop_host_fn(_: *mut c_void) {}
    /// `LELEKA_CB_WARMUP=off|0|no` skips the warm-up of [`Api::warm_callback_thread`] (A/B arm; docs/upstream-port-plan.md row 0.6).
    #[cfg(target_os = "linux")]
    fn callback_warmup_enabled() -> bool {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *ON.get_or_init(|| !matches!(std::env::var("LELEKA_CB_WARMUP").as_deref(), Ok("off" | "0" | "no")))
    }
    pub(crate) struct Api {
        _library: Library,
        create: StreamCreate,
        destroy: StreamCall,
        sync: StreamCall,
        query: StreamCall,
        priority: StreamPriority,
        wait: StreamWait,
        event_create: EventCreate,
        event_destroy: EventCall,
        event_record: EventRecord,
        event_query: EventCall,
        event_sync: EventCall,
        elapsed: EventElapsed,
        begin: Begin,
        end: End,
        nodes: Nodes,
        instantiate: Instantiate,
        graph_destroy: GraphCall,
        exec_destroy: GraphCall,
        upload: GraphStream,
        launch: GraphStream,
        copy_h2d: CopyH2d,
        host_fn: LaunchHostFn,
        copy_batch: Option<CopyBatch>,
        write_value: Option<WriteValue>,
        /// set when the driver refused the batch / stream-write call once (WSL, older drivers): the plain calls take over
        batch_refused: std::sync::atomic::AtomicBool,
        write_refused: std::sync::atomic::AtomicBool,
    }
    impl Api {
        pub(crate) fn load() -> Result<Self> {
            // SAFETY: fixed NUL-terminated library name and flags.
            let l = Library(unsafe {
                libc::dlopen(c"libcuda.so.1".as_ptr(), libc::RTLD_NOW | libc::RTLD_LOCAL)
            });
            if l.0.is_null() {
                return Err(Error::LibraryUnavailable);
            }
            fn symbol(l: &Library, n: &'static CStr) -> Result<Handle> {
                // SAFETY: live dlopen handle and a NUL-terminated static symbol name.
                let p = unsafe { libc::dlsym(l.0, n.as_ptr()) };
                if p.is_null() {
                    Err(Error::MissingSymbol(
                        n.to_str().unwrap_or("Original schedule symbol"),
                    ))
                } else {
                    Ok(p)
                }
            }
            macro_rules! sym {
                ($n:literal,$t:ty) => {
                    // SAFETY: non-null address of the named CUDA Driver symbol; every `$t` is that symbol's exact Linux64 C signature.
                    unsafe { std::mem::transmute::<Handle, $t>(symbol(&l, $n)?) }
                };
            }
            Ok(Self {
                create: sym!(c"cuStreamCreate", StreamCreate),
                destroy: sym!(c"cuStreamDestroy_v2", StreamCall),
                sync: sym!(c"cuStreamSynchronize", StreamCall),
                query: sym!(c"cuStreamQuery", StreamCall),
                priority: sym!(c"cuStreamGetPriority", StreamPriority),
                wait: sym!(c"cuStreamWaitEvent", StreamWait),
                event_create: sym!(c"cuEventCreate", EventCreate),
                event_destroy: sym!(c"cuEventDestroy_v2", EventCall),
                event_record: sym!(c"cuEventRecord", EventRecord),
                event_query: sym!(c"cuEventQuery", EventCall),
                event_sync: sym!(c"cuEventSynchronize", EventCall),
                elapsed: sym!(c"cuEventElapsedTime", EventElapsed),
                begin: sym!(c"cuStreamBeginCapture_v2", Begin),
                end: sym!(c"cuStreamEndCapture", End),
                nodes: sym!(c"cuGraphGetNodes", Nodes),
                instantiate: sym!(c"cuGraphInstantiateWithFlags", Instantiate),
                graph_destroy: sym!(c"cuGraphDestroy", GraphCall),
                exec_destroy: sym!(c"cuGraphExecDestroy", GraphCall),
                upload: sym!(c"cuGraphUpload", GraphStream),
                launch: sym!(c"cuGraphLaunch", GraphStream),
                copy_h2d: sym!(c"cuMemcpyHtoDAsync_v2", CopyH2d),
                host_fn: sym!(c"cuLaunchHostFunc", LaunchHostFn),
                copy_batch: {
                    // SAFETY: optional symbol; a null address is mapped to `None` below.
                    let p = unsafe { libc::dlsym(l.0, c"cuMemcpyBatchAsync_v2".as_ptr()) };
                    // SAFETY: non-null `cuMemcpyBatchAsync_v2` (CUDA 13 signature without `failIdx`); `CopyBatch` is that exact C signature.
                    (!p.is_null()).then(|| unsafe { std::mem::transmute::<Handle, CopyBatch>(p) })
                },
                write_value: {
                    // SAFETY: optional symbol; a null address is mapped to `None` below.
                    let p = unsafe { libc::dlsym(l.0, c"cuStreamWriteValue32_v2".as_ptr()) };
                    // SAFETY: non-null `cuStreamWriteValue32_v2`; `WriteValue` is its exact C signature.
                    (!p.is_null()).then(|| unsafe { std::mem::transmute::<Handle, WriteValue>(p) })
                },
                batch_refused: std::sync::atomic::AtomicBool::new(false),
                write_refused: std::sync::atomic::AtomicBool::new(false),
                _library: l,
            })
        }
        pub(crate) fn stream_create(&self, nonblocking: bool) -> Result<usize> {
            let mut s = std::ptr::null_mut();
            // SAFETY: valid out pointer; the caller's Context is entered.
            check("cuStreamCreate", unsafe {
                (self.create)(&mut s, u32::from(nonblocking))
            })?;
            if s.is_null() {
                return Err(Error::InvalidDriverValue("cuStreamCreate"));
            }
            crate::compute_drain::register(s as usize);
            self.warm_callback_thread(s);
            Ok(s as usize)
        }
        /// Linux: the driver creates the thread that runs host functions lazily, at the first `cuLaunchHostFunc` of the process, and the
        /// new thread inherits the CPU mask of the thread that made the call. The CPU expert pool later pins the host thread to one
        /// core (`rust_platform::pin`); a callback thread created after that would share the core with the host's spin-wait (upstream
        /// measured 985 us instead of 4 us per callback, `0e20d9ae`/`c08fd902`, `STRATA_ADAPT_CALLBACK_WARMUP`). One no-op host function and a
        /// stream synchronize at the first stream's creation start the thread while the host thread is still unpinned. Windows CPU
        /// sets are per thread and not inherited, so nothing is done there. A failure is ignored: the first real callback creates the thread.
        #[cfg(target_os = "linux")]
        fn warm_callback_thread(&self, s: Handle) {
            static WARMED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
            if !callback_warmup_enabled() || WARMED.swap(true, std::sync::atomic::Ordering::Relaxed) {
                return;
            }
            // SAFETY: `s` is the stream just created through this Api in the entered Context; the host function ignores its argument.
            let launched = unsafe { (self.host_fn)(s, noop_host_fn, std::ptr::null_mut()) };
            // SAFETY: C ABI call on the live handle; no host memory is passed.
            let synced = if launched == 0 { unsafe { (self.sync)(s) } } else { launched };
            if synced == 0 {
                eprintln!("leleka-serve: GPU host-callback thread started before host-core pinning (LELEKA_CB_WARMUP=off skips it)");
            } else {
                eprintln!("leleka-serve: could not warm up the GPU host-callback thread (driver code {synced}); continuing");
            }
        }
        #[cfg(not(target_os = "linux"))]
        fn warm_callback_thread(&self, _: Handle) {}
        pub(crate) fn stream_destroy(&self, s: usize) -> Result<()> {
            crate::compute_drain::unregister(s);
            // SAFETY: stream created through this Api; `Stream::close` destroys it once, after `stream_sync` succeeded (host functions included).
            check("cuStreamDestroy_v2", unsafe { (self.destroy)(s as Handle) })
        }
        pub(crate) fn stream_sync(&self, s: usize) -> Result<()> {
            // SAFETY: C ABI call on a live handle created through this `Api` and not yet destroyed; no host memory is passed.
            crate::compute_drain::timed(7, || check("cuStreamSynchronize", unsafe { (self.sync)(s as Handle) }))
        }
        pub(crate) fn stream_query(&self, s: usize) -> Result<bool> {
            // SAFETY: C ABI call on a live handle created through this `Api` and not yet destroyed; no host memory is passed.
            let q = unsafe { (self.query)(s as Handle) };
            if q == 600 {
                Ok(false)
            } else {
                check("cuStreamQuery", q).map(|()| true)
            }
        }
        pub(crate) fn stream_priority(&self, s: usize) -> Result<i32> {
            let mut p = 0;
            // SAFETY: C ABI call on a live handle; the out pointer is a valid local.
            check("cuStreamGetPriority", unsafe {
                (self.priority)(s as Handle, &mut p)
            })?;
            Ok(p)
        }
        pub(crate) fn stream_wait(&self, s: usize, e: usize) -> Result<()> {
            // SAFETY: C ABI call on a live handle created through this `Api` and not yet destroyed; no host memory is passed.
            check("cuStreamWaitEvent", unsafe {
                (self.wait)(s as Handle, e as Handle, 0)
            })
        }
        pub(crate) fn event_create(&self, timing: bool) -> Result<usize> {
            let mut e = std::ptr::null_mut();
            // SAFETY: valid out pointer; flags select timing / DISABLE_TIMING.
            check("cuEventCreate", unsafe {
                (self.event_create)(&mut e, if timing { 0 } else { 2 })
            })?;
            if e.is_null() {
                return Err(Error::InvalidDriverValue("cuEventCreate"));
            }
            Ok(e as usize)
        }
        pub(crate) fn event_destroy(&self, e: usize) -> Result<()> {
            // SAFETY: event created through this Api; destroyed once by `OriginalGpuEvent::close_inner` after it (and its waiter streams) were synchronized.
            check("cuEventDestroy_v2", unsafe {
                (self.event_destroy)(e as Handle)
            })
        }
        pub(crate) fn event_record(&self, e: usize, s: usize) -> Result<()> {
            // SAFETY: C ABI call on a live handle created through this `Api` and not yet destroyed; no host memory is passed.
            check("cuEventRecord", unsafe {
                (self.event_record)(e as Handle, s as Handle)
            })
        }
        pub(crate) fn event_query(&self, e: usize) -> Result<bool> {
            // SAFETY: C ABI call on a live handle created through this `Api` and not yet destroyed; no host memory is passed.
            let q = unsafe { (self.event_query)(e as Handle) };
            if q == 600 {
                Ok(false)
            } else {
                check("cuEventQuery", q).map(|()| true)
            }
        }
        pub(crate) fn event_sync(&self, e: usize) -> Result<()> {
            // SAFETY: C ABI call on a live handle created through this `Api` and not yet destroyed; no host memory is passed.
            crate::compute_drain::timed(7, || check("cuEventSynchronize", unsafe {
                (self.event_sync)(e as Handle)
            }))
        }
        pub(crate) fn elapsed(&self, a: usize, b: usize) -> Result<f32> {
            let mut ms = 0.;
            // SAFETY: valid out pointer; both events were created with timing enabled and recorded (checked by the caller).
            check("cuEventElapsedTime", unsafe {
                (self.elapsed)(&mut ms, a as Handle, b as Handle)
            })?;
            if !ms.is_finite() || ms < 0. {
                return Err(Error::InvalidDriverValue("cuEventElapsedTime"));
            }
            Ok(ms)
        }
        pub(crate) fn begin(&self, s: usize) -> Result<()> {
            // SAFETY: C ABI call on a live handle created through this `Api` and not yet destroyed; no host memory is passed.
            check("cuStreamBeginCapture_v2", unsafe {
                (self.begin)(s as Handle, 1)
            })
        } // ThreadLocal
        pub(crate) fn end(&self, s: usize) -> Result<usize> {
            let mut g = std::ptr::null_mut();
            // SAFETY: C ABI call on a live handle; the out pointer is a valid local.
            check("cuStreamEndCapture", unsafe {
                (self.end)(s as Handle, &mut g)
            })?;
            if g.is_null() {
                return Err(Error::InvalidDriverValue("cuStreamEndCapture"));
            }
            Ok(g as usize)
        }
        pub(crate) fn nodes(&self, g: usize) -> Result<usize> {
            let mut n = 0;
            // SAFETY: live graph; a null node array with a valid count out pointer only queries the count.
            check("cuGraphGetNodes", unsafe {
                (self.nodes)(g as Handle, std::ptr::null_mut(), &mut n)
            })?;
            Ok(n)
        }
        pub(crate) fn instantiate(&self, g: usize) -> Result<usize> {
            let mut e = std::ptr::null_mut();
            // SAFETY: C ABI call on a live handle; the out pointer is a valid local.
            check("cuGraphInstantiateWithFlags", unsafe {
                (self.instantiate)(&mut e, g as Handle, 0)
            })?;
            if e.is_null() {
                return Err(Error::InvalidDriverValue("cuGraphInstantiateWithFlags"));
            }
            Ok(e as usize)
        }
        pub(crate) fn graph_destroy(&self, g: usize) -> Result<()> {
            // SAFETY: C ABI call on a live handle created through this `Api` and not yet destroyed; no host memory is passed.
            check("cuGraphDestroy", unsafe {
                (self.graph_destroy)(g as Handle)
            })
        }
        pub(crate) fn exec_destroy(&self, e: usize) -> Result<()> {
            // SAFETY: executable created through this Api; destroyed once by `OriginalGpuGraph::close_inner` after its stream was drained.
            check("cuGraphExecDestroy", unsafe {
                (self.exec_destroy)(e as Handle)
            })
        }
        pub(crate) fn upload(&self, e: usize, s: usize) -> Result<()> {
            // SAFETY: C ABI call on a live handle created through this `Api` and not yet destroyed; no host memory is passed.
            check("cuGraphUpload", unsafe {
                (self.upload)(e as Handle, s as Handle)
            })
        }
        pub(crate) fn launch(&self, e: usize, s: usize) -> Result<()> {
            // SAFETY: live executable and stream; the graph's resources (`R`: device/mapped owners) are retained by `OriginalGpuGraph` until drained.
            check("cuGraphLaunch", unsafe {
                (self.launch)(e as Handle, s as Handle)
            })
        }
        /// `cudaMemcpyAsync(H2D)` of `fetch_dma`. The caller keeps `src` (a registered bank) and `dst` alive
        /// until the stream's fence.
        pub(crate) fn copy_h2d(&self, dst: u64, src: &[u8], s: usize) -> Result<()> {
            // SAFETY: `dst` is a validated device range; `src` is a registered bank slice the caller keeps alive and registered
            // until this stream's next fence (documented contract of `enqueue_copy_h2d`).
            check("cuMemcpyHtoDAsync_v2", unsafe {
                (self.copy_h2d)(dst, src.as_ptr().cast(), src.len(), s as Handle)
            })
        }
        /// Every `(destination, source)` piece of a group in stream order: one `cuMemcpyBatchAsync` when `batch` and the
        /// driver has it, else one `cuMemcpyHtoDAsync` per piece. The caller keeps every source (a registered bank) and
        /// destination alive until the stream's fence.
        pub(crate) fn copy_h2d_many(&self, pieces: &[(u64, &[u8])], s: usize, batch: bool) -> Result<()> {
            if let (true, Some(f), false) = (batch, self.copy_batch, self.batch_refused.load(std::sync::atomic::Ordering::Relaxed)) {
                let mut dsts: Vec<u64> = pieces.iter().map(|p| p.0).collect();
                let mut srcs: Vec<u64> = pieces.iter().map(|p| p.1.as_ptr() as u64).collect();
                let mut sizes: Vec<usize> = pieces.iter().map(|p| p.1.len()).collect();
                // srcAccessOrder STREAM (1): the registered bank stays valid until the stream's fence
                let mut attr = BatchAttributes { src_access_order: 1, src_loc: [0, 0], dst_loc: [0, 0], flags: 0 };
                let mut index = 0usize;
                // SAFETY: `dsts/srcs/sizes/attr/index` are locals alive across the call and consumed by the driver during it (CUDA copies the
                // descriptor arrays); `count`/`numAttrs` match; the source bytes stay retained by the caller until the stream fence (srcAccessOrder STREAM).
                let code = unsafe {
                    f(dsts.as_mut_ptr(), srcs.as_mut_ptr(), sizes.as_mut_ptr(), pieces.len(), &mut attr, &mut index, 1, s as Handle)
                };
                if code == 0 {
                    return Ok(());
                }
                // refused (not supported here, or an argument it does not take): never again; the plain calls below
                // enqueue every piece (a piece the refused call may have queued is copied again with the same bytes)
                self.batch_refused.store(true, std::sync::atomic::Ordering::Relaxed);
            }
            for (dst, src) in pieces {
                self.copy_h2d(*dst, src, s)?;
            }
            Ok(())
        }
        pub(crate) fn can_write_u32(&self) -> bool {
            self.write_value.is_some()
        }
        /// `cuStreamWriteValue32` of a device-visible mapped host word after every earlier operation of the stream
        /// (no host callback thread). `MissingSymbol` when the driver lacks the call.
        pub(crate) fn write_u32_after(&self, s: usize, device_address: u64, value: u32) -> Result<()> {
            let f = self.write_value.ok_or(Error::MissingSymbol("cuStreamWriteValue32_v2"))?;
            // SAFETY: `device_address` is the device alias of a live 4-byte mapped host word the caller keeps allocated past this stream's fence.
            check("cuStreamWriteValue32_v2", unsafe { f(s as Handle, device_address, value, 0) })
        }
        /// Flag B after the copies: a stream write of the device alias when the driver takes it, else (or after one
        /// refusal) the host callback raising the mapped host word.
        pub(crate) fn raise_flag_after(&self, s: usize, host_word: usize, device_address: u64, value: u32) -> Result<()> {
            use std::sync::atomic::Ordering::Relaxed;
            if let (Some(f), false, true) = (self.write_value, self.write_refused.load(Relaxed), device_address != 0 && device_address % 4 == 0) {
                // SAFETY: as `write_u32_after`; the alias is non-null and 4-byte aligned (checked in the condition).
                if unsafe { f(s as Handle, device_address, value, 0) } == 0 {
                    return Ok(());
                }
                self.write_refused.store(true, Relaxed);
            }
            self.raise_u32_after(s, host_word, value)
        }
        /// `cudaLaunchHostFunc(raise_flag)` of `fetch_dma`: `word` rises to at least `value` once every earlier
        /// operation of the stream completed. `word` must be a live 4-byte-aligned mapped host word.
        pub(crate) fn raise_u32_after(&self, s: usize, word: usize, value: u32) -> Result<()> {
            if word == 0 || word % 4 != 0 {
                return Err(Error::InvalidSize);
            }
            let data = Box::into_raw(Box::new(Raise { word, value }));
            // SAFETY: `data` is a leaked `Box<Raise>` owned by the callback from here on (reclaimed there, or below if the launch is refused);
            // `word` is a live 4-byte-aligned mapped host word whose owner synchronizes the Context before freeing it.
            let launched = check("cuLaunchHostFunc", unsafe {
                (self.host_fn)(s as Handle, raise_after_copies, data.cast())
            });
            if launched.is_err() {
                // SAFETY: the driver refused the launch, so the callback will never take this Box.
                drop(unsafe { Box::from_raw(data) });
            }
            launched
        }
    }
}
#[cfg(all(
    feature = "cuda-driver",
    any(target_os = "linux", target_os = "windows"),
    target_pointer_width = "64"
))]
pub(crate) use platform::Api;
#[cfg(not(all(
    feature = "cuda-driver",
    any(target_os = "linux", target_os = "windows"),
    target_pointer_width = "64"
)))]
pub(crate) struct Api;
#[cfg(not(all(
    feature = "cuda-driver",
    any(target_os = "linux", target_os = "windows"),
    target_pointer_width = "64"
)))]
impl Api {
    pub(crate) fn load() -> Result<Self> {
        Err(Error::UnsupportedPlatform)
    }
    pub(crate) fn stream_create(&self, _: bool) -> Result<usize> {
        Err(Error::UnsupportedPlatform)
    }
    pub(crate) fn stream_destroy(&self, _: usize) -> Result<()> {
        Err(Error::UnsupportedPlatform)
    }
    pub(crate) fn stream_sync(&self, _: usize) -> Result<()> {
        Err(Error::UnsupportedPlatform)
    }
    pub(crate) fn stream_query(&self, _: usize) -> Result<bool> {
        Err(Error::UnsupportedPlatform)
    }
    pub(crate) fn stream_priority(&self, _: usize) -> Result<i32> {
        Err(Error::UnsupportedPlatform)
    }
    pub(crate) fn stream_wait(&self, _: usize, _: usize) -> Result<()> {
        Err(Error::UnsupportedPlatform)
    }
    pub(crate) fn event_create(&self, _: bool) -> Result<usize> {
        Err(Error::UnsupportedPlatform)
    }
    pub(crate) fn event_destroy(&self, _: usize) -> Result<()> {
        Err(Error::UnsupportedPlatform)
    }
    pub(crate) fn event_record(&self, _: usize, _: usize) -> Result<()> {
        Err(Error::UnsupportedPlatform)
    }
    pub(crate) fn event_query(&self, _: usize) -> Result<bool> {
        Err(Error::UnsupportedPlatform)
    }
    pub(crate) fn event_sync(&self, _: usize) -> Result<()> {
        Err(Error::UnsupportedPlatform)
    }
    pub(crate) fn elapsed(&self, _: usize, _: usize) -> Result<f32> {
        Err(Error::UnsupportedPlatform)
    }
    pub(crate) fn begin(&self, _: usize) -> Result<()> {
        Err(Error::UnsupportedPlatform)
    }
    pub(crate) fn end(&self, _: usize) -> Result<usize> {
        Err(Error::UnsupportedPlatform)
    }
    pub(crate) fn nodes(&self, _: usize) -> Result<usize> {
        Err(Error::UnsupportedPlatform)
    }
    pub(crate) fn instantiate(&self, _: usize) -> Result<usize> {
        Err(Error::UnsupportedPlatform)
    }
    pub(crate) fn graph_destroy(&self, _: usize) -> Result<()> {
        Err(Error::UnsupportedPlatform)
    }
    pub(crate) fn exec_destroy(&self, _: usize) -> Result<()> {
        Err(Error::UnsupportedPlatform)
    }
    pub(crate) fn upload(&self, _: usize, _: usize) -> Result<()> {
        Err(Error::UnsupportedPlatform)
    }
    pub(crate) fn launch(&self, _: usize, _: usize) -> Result<()> {
        Err(Error::UnsupportedPlatform)
    }
    pub(crate) fn copy_h2d(&self, _: u64, _: &[u8], _: usize) -> Result<()> {
        Err(Error::UnsupportedPlatform)
    }
    pub(crate) fn raise_u32_after(&self, _: usize, _: usize, _: u32) -> Result<()> {
        Err(Error::UnsupportedPlatform)
    }
    pub(crate) fn copy_h2d_many(&self, _: &[(u64, &[u8])], _: usize, _: bool) -> Result<()> {
        Err(Error::UnsupportedPlatform)
    }
    pub(crate) fn write_u32_after(&self, _: usize, _: u64, _: u32) -> Result<()> {
        Err(Error::UnsupportedPlatform)
    }
    pub(crate) fn can_write_u32(&self) -> bool {
        false
    }
    pub(crate) fn raise_flag_after(&self, _: usize, _: usize, _: u64, _: u32) -> Result<()> {
        Err(Error::UnsupportedPlatform)
    }
}
