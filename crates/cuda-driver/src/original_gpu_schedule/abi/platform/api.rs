//! Driver table of the GPU schedule: dlopen of the CUDA driver and binding of every symbol (plus the optional batch
//! copy and stream-write ones), then the stream, event, graph capture and launch calls and callback-thread warm-up.

use super::{
    Api, Begin, CStr, CopyBatch, CopyH2d, End, Error, EventCall, EventCreate, EventElapsed, EventRecord, GraphCall,
    GraphStream, Handle, Instantiate, LaunchHostFn, Library, Nodes, Result, StreamCall, StreamCreate, StreamPriority,
    StreamWait, WriteValue, check,
};
#[cfg(target_os = "linux")]
use super::{callback_warmup_enabled, noop_host_fn};

fn symbol(l: &Library, n: &'static CStr) -> Result<Handle> {
    // SAFETY: live dlopen handle and a NUL-terminated static symbol name.
    let p = unsafe { libc::dlsym(l.0, n.as_ptr()) };
    if p.is_null() { Err(Error::MissingSymbol(n.to_str().unwrap_or("Original schedule symbol"))) } else { Ok(p) }
}
/// `Api::bind`: every required symbol of the table in declaration order (the first missing one is reported), then the
/// two optional symbols, which only ever map to `None`.
macro_rules! api_table {
    ($($field:ident: $name:literal as $ty:ty,)*) => {
        fn bind(l: Library) -> Result<Self> {
            Ok(Self {
                // SAFETY: non-null address of the named CUDA Driver symbol; every `$ty` is that symbol's exact Linux64
                // C signature.
                $($field: unsafe { std::mem::transmute::<Handle, $ty>(symbol(&l, $name)?) },)*
                copy_batch: {
                    // SAFETY: optional symbol; a null address is mapped to `None` below.
                    let p = unsafe { libc::dlsym(l.0, c"cuMemcpyBatchAsync_v2".as_ptr()) };
                    // SAFETY: non-null `cuMemcpyBatchAsync_v2` (CUDA 13 signature without `failIdx`); `CopyBatch` is
                    // that exact C signature.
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
    };
}

impl Api {
    pub(crate) fn load() -> Result<Self> {
        // SAFETY: fixed NUL-terminated library name and flags.
        let l = Library(unsafe { libc::dlopen(c"libcuda.so.1".as_ptr(), libc::RTLD_NOW | libc::RTLD_LOCAL) });
        if l.0.is_null() {
            return Err(Error::LibraryUnavailable);
        }
        Self::bind(l)
    }
    api_table! {
        create: c"cuStreamCreate" as StreamCreate,
        destroy: c"cuStreamDestroy_v2" as StreamCall,
        sync: c"cuStreamSynchronize" as StreamCall,
        query: c"cuStreamQuery" as StreamCall,
        priority: c"cuStreamGetPriority" as StreamPriority,
        wait: c"cuStreamWaitEvent" as StreamWait,
        event_create: c"cuEventCreate" as EventCreate,
        event_destroy: c"cuEventDestroy_v2" as EventCall,
        event_record: c"cuEventRecord" as EventRecord,
        event_query: c"cuEventQuery" as EventCall,
        event_sync: c"cuEventSynchronize" as EventCall,
        elapsed: c"cuEventElapsedTime" as EventElapsed,
        begin: c"cuStreamBeginCapture_v2" as Begin,
        end: c"cuStreamEndCapture" as End,
        nodes: c"cuGraphGetNodes" as Nodes,
        instantiate: c"cuGraphInstantiateWithFlags" as Instantiate,
        graph_destroy: c"cuGraphDestroy" as GraphCall,
        exec_destroy: c"cuGraphExecDestroy" as GraphCall,
        upload: c"cuGraphUpload" as GraphStream,
        launch: c"cuGraphLaunch" as GraphStream,
        copy_h2d: c"cuMemcpyHtoDAsync_v2" as CopyH2d,
        host_fn: c"cuLaunchHostFunc" as LaunchHostFn,
    }
    pub(crate) fn stream_create(&self, nonblocking: bool) -> Result<usize> {
        let mut s = std::ptr::null_mut();
        // SAFETY: valid out pointer; the caller's Context is entered.
        check("cuStreamCreate", unsafe { (self.create)(&mut s, u32::from(nonblocking)) })?;
        if s.is_null() {
            return Err(Error::InvalidDriverValue("cuStreamCreate"));
        }
        crate::compute_drain::register(s as usize);
        self.warm_callback_thread(s);
        Ok(s as usize)
    }
    /// Linux: the driver creates the thread that runs host functions lazily, at the first `cuLaunchHostFunc` of the
    /// process, and the new thread inherits the CPU mask of the thread that made the call. The CPU expert pool later
    /// pins the host thread to one core (`rust_platform::pin`); a callback thread created after that would share the
    /// core with the host's spin-wait (upstream measured 985 us instead of 4 us per callback, `0e20d9ae`/`c08fd902`,
    /// `STRATA_ADAPT_CALLBACK_WARMUP`). One no-op host function and a stream synchronize at the first stream's creation
    /// start the thread while the host thread is still unpinned. Windows CPU sets are per thread and not inherited, so
    /// nothing is done there. A failure is ignored: the first real callback creates the thread.
    #[cfg(target_os = "linux")]
    pub(super) fn warm_callback_thread(&self, s: Handle) {
        static WARMED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
        if !callback_warmup_enabled() || WARMED.swap(true, std::sync::atomic::Ordering::Relaxed) {
            return;
        }
        // SAFETY: `s` is the stream just created through this Api in the entered Context; the host function ignores its
        // argument.
        let launched = unsafe { (self.host_fn)(s, noop_host_fn, std::ptr::null_mut()) };
        // SAFETY: C ABI call on the live handle; no host memory is passed.
        let synced = if launched == 0 { unsafe { (self.sync)(s) } } else { launched };
        if synced == 0 {
            eprintln!(
                "leleka-serve: GPU host-callback thread started before host-core pinning \
                 (LELEKA_CB_WARMUP=off skips it)"
            );
        } else {
            eprintln!(
                "leleka-serve: could not warm up the GPU host-callback thread (driver code {synced}); continuing"
            );
        }
    }
    #[cfg(not(target_os = "linux"))]
    pub(super) fn warm_callback_thread(&self, _: Handle) {}
    pub(crate) fn stream_destroy(&self, s: usize) -> Result<()> {
        crate::compute_drain::unregister(s);
        // SAFETY: stream created through this Api; `Stream::close` destroys it once, after `stream_sync` succeeded
        // (host functions included).
        check("cuStreamDestroy_v2", unsafe { (self.destroy)(s as Handle) })
    }
    pub(crate) fn stream_sync(&self, s: usize) -> Result<()> {
        // SAFETY: C ABI call on a live handle created through this `Api` and not yet destroyed; no host memory is
        // passed.
        crate::compute_drain::timed(7, || check("cuStreamSynchronize", unsafe { (self.sync)(s as Handle) }))
    }
    pub(crate) fn stream_query(&self, s: usize) -> Result<bool> {
        // SAFETY: C ABI call on a live handle created through this `Api` and not yet destroyed; no host memory is
        // passed.
        let q = unsafe { (self.query)(s as Handle) };
        if q == 600 { Ok(false) } else { check("cuStreamQuery", q).map(|()| true) }
    }
    pub(crate) fn stream_priority(&self, s: usize) -> Result<i32> {
        let mut p = 0;
        // SAFETY: C ABI call on a live handle; the out pointer is a valid local.
        check("cuStreamGetPriority", unsafe { (self.priority)(s as Handle, &mut p) })?;
        Ok(p)
    }
    pub(crate) fn stream_wait(&self, s: usize, e: usize) -> Result<()> {
        // SAFETY: C ABI call on a live handle created through this `Api` and not yet destroyed; no host memory is
        // passed.
        check("cuStreamWaitEvent", unsafe { (self.wait)(s as Handle, e as Handle, 0) })
    }
    pub(crate) fn event_create(&self, timing: bool) -> Result<usize> {
        let mut e = std::ptr::null_mut();
        // SAFETY: valid out pointer; flags select timing / DISABLE_TIMING.
        check("cuEventCreate", unsafe { (self.event_create)(&mut e, if timing { 0 } else { 2 }) })?;
        if e.is_null() {
            return Err(Error::InvalidDriverValue("cuEventCreate"));
        }
        Ok(e as usize)
    }
    pub(crate) fn event_destroy(&self, e: usize) -> Result<()> {
        // SAFETY: event created through this Api; destroyed once by `OriginalGpuEvent::close_inner` after it (and its
        // waiter streams) were synchronized.
        check("cuEventDestroy_v2", unsafe { (self.event_destroy)(e as Handle) })
    }
    pub(crate) fn event_record(&self, e: usize, s: usize) -> Result<()> {
        // SAFETY: C ABI call on a live handle created through this `Api` and not yet destroyed; no host memory is
        // passed.
        check("cuEventRecord", unsafe { (self.event_record)(e as Handle, s as Handle) })
    }
    pub(crate) fn event_query(&self, e: usize) -> Result<bool> {
        // SAFETY: C ABI call on a live handle created through this `Api` and not yet destroyed; no host memory is
        // passed.
        let q = unsafe { (self.event_query)(e as Handle) };
        if q == 600 { Ok(false) } else { check("cuEventQuery", q).map(|()| true) }
    }
    pub(crate) fn event_sync(&self, e: usize) -> Result<()> {
        // SAFETY: C ABI call on a live handle created through this `Api` and not yet destroyed; no host memory is
        // passed.
        crate::compute_drain::timed(7, || check("cuEventSynchronize", unsafe { (self.event_sync)(e as Handle) }))
    }
    pub(crate) fn elapsed(&self, a: usize, b: usize) -> Result<f32> {
        let mut ms = 0.;
        // SAFETY: valid out pointer; both events were created with timing enabled and recorded (checked by the caller).
        check("cuEventElapsedTime", unsafe { (self.elapsed)(&mut ms, a as Handle, b as Handle) })?;
        if !ms.is_finite() || ms < 0. {
            return Err(Error::InvalidDriverValue("cuEventElapsedTime"));
        }
        Ok(ms)
    }
    pub(crate) fn begin(&self, s: usize) -> Result<()> {
        // SAFETY: C ABI call on a live handle created through this `Api` and not yet destroyed; no host memory is
        // passed.
        check("cuStreamBeginCapture_v2", unsafe { (self.begin)(s as Handle, 1) })
    } // ThreadLocal
    pub(crate) fn end(&self, s: usize) -> Result<usize> {
        let mut g = std::ptr::null_mut();
        // SAFETY: C ABI call on a live handle; the out pointer is a valid local.
        check("cuStreamEndCapture", unsafe { (self.end)(s as Handle, &mut g) })?;
        if g.is_null() {
            return Err(Error::InvalidDriverValue("cuStreamEndCapture"));
        }
        Ok(g as usize)
    }
    pub(crate) fn nodes(&self, g: usize) -> Result<usize> {
        let mut n = 0;
        // SAFETY: live graph; a null node array with a valid count out pointer only queries the count.
        check("cuGraphGetNodes", unsafe { (self.nodes)(g as Handle, std::ptr::null_mut(), &mut n) })?;
        Ok(n)
    }
    pub(crate) fn instantiate(&self, g: usize) -> Result<usize> {
        let mut e = std::ptr::null_mut();
        // SAFETY: C ABI call on a live handle; the out pointer is a valid local.
        check("cuGraphInstantiateWithFlags", unsafe { (self.instantiate)(&mut e, g as Handle, 0) })?;
        if e.is_null() {
            return Err(Error::InvalidDriverValue("cuGraphInstantiateWithFlags"));
        }
        Ok(e as usize)
    }
    pub(crate) fn graph_destroy(&self, g: usize) -> Result<()> {
        // SAFETY: C ABI call on a live handle created through this `Api` and not yet destroyed; no host memory is
        // passed.
        check("cuGraphDestroy", unsafe { (self.graph_destroy)(g as Handle) })
    }
    pub(crate) fn exec_destroy(&self, e: usize) -> Result<()> {
        // SAFETY: executable created through this Api; destroyed once by `OriginalGpuGraph::close_inner` after its
        // stream was drained.
        check("cuGraphExecDestroy", unsafe { (self.exec_destroy)(e as Handle) })
    }
    pub(crate) fn upload(&self, e: usize, s: usize) -> Result<()> {
        // SAFETY: C ABI call on a live handle created through this `Api` and not yet destroyed; no host memory is
        // passed.
        check("cuGraphUpload", unsafe { (self.upload)(e as Handle, s as Handle) })
    }
    pub(crate) fn launch(&self, e: usize, s: usize) -> Result<()> {
        // SAFETY: live executable and stream; the graph's resources (`R`: device/mapped owners) are retained by
        // `OriginalGpuGraph` until drained.
        check("cuGraphLaunch", unsafe { (self.launch)(e as Handle, s as Handle) })
    }
}
