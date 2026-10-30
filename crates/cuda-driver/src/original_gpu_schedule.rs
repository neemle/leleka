//! Original CUDA scheduling owners. Capture resources are real owned/borrowed
//! producers, retained through every replay and through uncertain retirement.
//! No public raw stream, graph, event, kernel address or readiness constructor.
#[path = "original_gpu_schedule_ffi.rs"]
mod abi;
use crate::{Context, Error, Result, combine};
use std::{
    cell::Cell,
    rc::Rc,
    time::{Duration, Instant},
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OriginalStreamKind {
    BlockingCapture,
    NonBlocking,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OriginalEventKind {
    Timing,
    Completion,
}
/// Concrete Original call-site policies: session graphs do not explicitly upload;
/// MTP and verifier window graphs upload+sync; the verifier commit does not.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OriginalCapturePolicy {
    Session,
    VerifierWindow,
    VerifierCommit,
    Mtp,
    Registry,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OriginalWait {
    Complete,
    TimedOut,
}
/// Implemented only by actual closed driver producer banks. Arbitrary public
/// host floats, pointer tables or caller readiness bits cannot mint this trait.
pub(crate) mod resources {
    pub trait Sealed {}
}
pub trait OriginalGraphResources: resources::Sealed {
    fn validate_context(&self, context: &Context<'_>) -> Result<()>;
    fn validate_replay_context(&self, context: &Context<'_>) -> Result<()> {
        self.validate_context(context)
    }
}

#[path = "mtp_original_full_graph.rs"]
mod mtp_full_graph;
fn transport(e: &Error) -> bool {
    match e {
        Error::Driver { .. } | Error::ContextPoisoned | Error::UnexpectedContext => true,
        Error::Multiple { primary, secondary } => transport(primary) || transport(secondary),
        _ => false,
    }
}
fn poison(c: &Context<'_>) {
    c.poison();
    c.retain_driver();
}
fn healthy(c: &Context<'_>) -> Result<()> {
    if c.is_poisoned() || c.handle.is_none() {
        Err(Error::ContextPoisoned)
    } else {
        Ok(())
    }
}
/// `CUDA_ERROR_OUT_OF_MEMORY` of the driver API. Not sticky: the context is intact after it.
const CUDA_ERROR_OUT_OF_MEMORY: i32 = 2;
/// A graph instantiate (or upload) that ran out of device memory. Recoverable: the call did not run, no state changed, and the
/// driver returns the memory-allocation error without a sticky error (upstream a8c1d4b7 / 2a9a67c1: their engine died on it).
/// Only a bare driver error counts; one wrapped in `Multiple` carries a cleanup failure too, and that is fatal.
pub(crate) fn is_graph_out_of_memory(e: &Error) -> bool {
    matches!(
        e,
        Error::Driver { operation: "cuGraphInstantiateWithFlags" | "cuGraphUpload", code: CUDA_ERROR_OUT_OF_MEMORY }
    )
}
/// Whether a driver call that ended with `op` (and whose context pop gave `pop_failed`) leaves the context unusable.
fn poisons<T>(op: &Result<T>, pop_failed: bool, recoverable: fn(&Error) -> bool) -> bool {
    pop_failed || op.as_ref().err().is_some_and(|e| !recoverable(e))
}
fn call<T>(c: &Context<'_>, api: &abi::Api, f: impl FnOnce(&abi::Api) -> Result<T>) -> Result<T> {
    call_unless(c, api, f, |_| false)
}
/// `call`, except that an error `recoverable` accepts does not poison the context (the caller undoes what it did and goes on).
fn call_unless<T>(c: &Context<'_>, api: &abi::Api, f: impl FnOnce(&abi::Api) -> Result<T>, recoverable: fn(&Error) -> bool) -> Result<T> {
    healthy(c)?;
    let guard = c.enter().inspect_err(|_| poison(c))?;
    let op = f(api);
    let pop = guard.finish();
    if poisons(&op, pop.is_err(), recoverable) {
        poison(c);
    }
    combine(op, pop)
}
/// Test hook (off unless set): `LELEKA_TEST_WINDOW_INSTANTIATE_OOM_AT=N` makes the N-th (1-based) verifier-window graph
/// instantiation of the process fail once with the driver's out-of-memory code, so the fallback can be exercised on a card with room.
fn injected_window_oom(policy: OriginalCapturePolicy) -> bool {
    static AT: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    static SEEN: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    if policy != OriginalCapturePolicy::VerifierWindow {
        return false;
    }
    let at = *AT.get_or_init(|| std::env::var("LELEKA_TEST_WINDOW_INSTANTIATE_OOM_AT").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(0));
    at != 0 && SEEN.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1 == at
}
struct Stream<'ctx> {
    context: &'ctx Context<'ctx>,
    api: Rc<abi::Api>,
    handle: Cell<Option<usize>>,
    capture: Cell<bool>,
    failed: Cell<bool>,
    sequence: Cell<u64>,
}
impl Stream<'_> {
    fn bump(&self) -> Result<u64> {
        let next = self
            .sequence
            .get()
            .checked_add(1)
            .ok_or(Error::InvalidQwenShape)?;
        self.sequence.set(next);
        Ok(next)
    }
    fn validate(&self) -> Result<usize> {
        healthy(self.context)?;
        if self.failed.get() {
            return Err(Error::ContextPoisoned);
        }
        self.handle.get().ok_or(Error::ContextPoisoned)
    }
    fn run<T>(&self, f: impl FnOnce(&abi::Api, usize) -> Result<T>) -> Result<T> {
        let h = self.validate()?;
        let r = call(self.context, &self.api, |a| f(a, h));
        if r.is_err() {
            self.failed.set(true);
        }
        r
    }
    fn close(&self) -> Result<()> {
        let Some(h) = self.handle.take() else {
            return Ok(());
        };
        if self.context.is_poisoned() {
            self.failed.set(true);
            std::mem::forget(self.api.clone());
            return Err(Error::ContextPoisoned);
        }
        // Ending a capture is mandatory even when its typed body failed.
        let mut graph = None;
        let op = call(self.context, &self.api, |a| {
            let ended = if self.capture.replace(false) {
                match a.end(h) {
                    Ok(g) => {
                        graph = Some(g);
                        Ok(())
                    }
                    Err(e) => Err(e),
                }
            } else {
                Ok(())
            };
            let sync = a.stream_sync(h);
            let destroy = if sync.is_ok() {
                if h == 0 { Ok(()) } else { a.stream_destroy(h) }
            } else {
                Err(Error::ContextPoisoned)
            };
            let destroy_graph = if sync.is_ok() {
                graph.take().map_or(Ok(()), |g| a.graph_destroy(g))
            } else {
                Err(Error::ContextPoisoned)
            };
            combine(combine(combine(ended, sync), destroy), destroy_graph)
        });
        if op.is_err() {
            self.failed.set(true);
            std::mem::forget(self.api.clone());
        }
        op
    }
}
impl Drop for Stream<'_> {
    fn drop(&mut self) {
        let _ = self.close();
    }
}
/// Rc is private and only genuine dependencies can retain the actual stream.
pub struct OriginalGpuStream<'ctx> {
    inner: Rc<Stream<'ctx>>,
}
impl Context<'_> {
    /// Genuine legacy default CUDA stream for Original Prefill arithmetic. No
    /// stream-create call and no destroy0; Context-affine actual owner identity.
    pub fn original_default_gpu_stream(&self) -> Result<OriginalGpuStream<'_>> {
        healthy(self)?;
        let api = Rc::new(abi::Api::load()?);
        Ok(OriginalGpuStream {
            inner: Rc::new(Stream {
                context: self,
                api,
                handle: Cell::new(Some(0)),
                capture: Cell::new(false),
                failed: Cell::new(false),
                sequence: Cell::new(0),
            }),
        })
    }
    pub fn original_gpu_stream(&self, kind: OriginalStreamKind) -> Result<OriginalGpuStream<'_>> {
        healthy(self)?;
        let api = Rc::new(abi::Api::load()?);
        let h = call(self, &api, |a| {
            a.stream_create(kind == OriginalStreamKind::NonBlocking)
        })
        .inspect_err(|_| std::mem::forget(api.clone()))?;
        Ok(OriginalGpuStream {
            inner: Rc::new(Stream {
                context: self,
                api,
                handle: Cell::new(Some(h)),
                capture: Cell::new(false),
                failed: Cell::new(false),
                sequence: Cell::new(0),
            }),
        })
    }
    pub fn original_gpu_event(&self, kind: OriginalEventKind) -> Result<OriginalGpuEvent<'_>> {
        healthy(self)?;
        let api = Rc::new(abi::Api::load()?);
        let h = call(self, &api, |a| {
            a.event_create(kind == OriginalEventKind::Timing)
        })
        .inspect_err(|_| std::mem::forget(api.clone()))?;
        Ok(OriginalGpuEvent {
            context: self,
            api,
            handle: Some(h),
            kind,
            source: None,
            waiters: std::array::from_fn(|_| None),
            recorded: false,
            sequence: 0,
        })
    }
}
impl<'ctx> OriginalGpuStream<'ctx> {
    pub fn validate_context(&self, c: &Context<'_>) -> Result<()> {
        if !std::ptr::eq(c, self.inner.context) {
            return Err(Error::ContextMismatch);
        }
        self.inner.validate().map(|_| ())
    }
    pub fn is_failed(&self) -> bool {
        self.inner.failed.get()
            || self.inner.context.is_poisoned()
            || self.inner.handle.get().is_none()
    }
    pub fn priority(&self) -> Result<i32> {
        self.inner.run(|a, h| a.stream_priority(h))
    } // Observational only; Original never overrides priority.
    pub fn query(&self) -> Result<bool> {
        if self.inner.capture.get() {
            return Err(Error::InvalidQwenShape);
        }
        self.inner.run(|a, h| a.stream_query(h))
    }
    pub fn synchronize(&self) -> Result<()> {
        if self.inner.capture.get() {
            return Err(Error::InvalidQwenShape);
        }
        self.inner.run(|a, h| a.stream_sync(h))
    }
    /// `fetch_dma`'s `cudaMemcpyAsync` of one registered source span into device staging. The caller retains
    /// the registered source and the destination allocation until this stream's next fence.
    pub(crate) fn enqueue_copy_h2d(&mut self, destination: u64, source: &[u8]) -> Result<()> {
        if self.inner.capture.get() || source.is_empty() || destination == 0 {
            return Err(Error::InvalidQwenShape);
        }
        self.inner.bump()?;
        self.inner.run(|a, h| a.copy_h2d(destination, source, h))
    }
    /// All the DMA pieces of one group in a single context entry (`batch`: one `cuMemcpyBatchAsync`). Same contract as
    /// `enqueue_copy_h2d` for every piece.
    pub(crate) fn enqueue_copy_h2d_many(&mut self, pieces: &[(u64, &[u8])], batch: bool) -> Result<()> {
        if self.inner.capture.get() || pieces.is_empty() || pieces.iter().any(|p| p.0 == 0 || p.1.is_empty()) {
            return Err(Error::InvalidQwenShape);
        }
        self.inner.bump()?;
        self.inner.run(|a, h| a.copy_h2d_many(pieces, h, batch))
    }
    /// Flag B after every earlier operation of this stream: `cuStreamWriteValue32` of the word's device alias when the
    /// driver takes it (no callback thread), else the host callback of `enqueue_raise_u32`. The word's owner must outlive
    /// this stream's next fence.
    pub(crate) fn enqueue_raise_flag(&mut self, host_word: usize, device_address: u64, value: u32) -> Result<()> {
        if self.inner.capture.get() {
            return Err(Error::InvalidQwenShape);
        }
        self.inner.bump()?;
        self.inner.run(|a, h| a.raise_flag_after(h, host_word, device_address, value))
    }
    /// `fetch_dma`'s `cudaLaunchHostFunc(raise_flag)`: the mapped host word rises to `value` after every
    /// earlier operation of this stream. The word's owner must outlive this stream's next fence.
    pub(crate) fn enqueue_raise_u32(&mut self, word: usize, value: u32) -> Result<()> {
        if self.inner.capture.get() {
            return Err(Error::InvalidQwenShape);
        }
        self.inner.bump()?;
        self.inner.run(|a, h| a.raise_u32_after(h, word, value))
    }
    /// Only closed typed driver producers may enqueue via this private validated handle.
    /// Their stable ABI/device/mapped owners MUST live in capture resources R.
    pub(crate) fn with_enqueue<T>(&mut self, f: impl FnOnce(usize) -> Result<T>) -> Result<T> {
        let h = self.inner.validate()?;
        if self.inner.capture.get() {
            return Err(Error::InvalidQwenShape);
        }
        let _sequence = self.inner.bump()?;
        let guard = self
            .inner
            .context
            .enter()
            .inspect_err(|_| poison(self.inner.context))?;
        let op = f(h);
        let pop = guard.finish();
        if op.as_ref().err().is_some_and(transport) || pop.is_err() {
            poison(self.inner.context);
            self.inner.failed.set(true);
        }
        combine(op, pop)
    }
    pub fn capture_owned<R: OriginalGraphResources>(
        &mut self,
        policy: OriginalCapturePolicy,
        resources: R,
        body: impl FnOnce(&mut OriginalCapture<'_, 'ctx>, &mut R) -> Result<()>,
    ) -> Result<OriginalGpuGraph<'ctx, R>> {
        let started = std::time::Instant::now();
        resources.validate_context(self.inner.context)?;
        let h = self.inner.validate()?;
        if h == 0 {
            return Err(Error::InvalidQwenShape);
        }
        if self.inner.capture.replace(true) {
            return Err(Error::InvalidQwenShape);
        }
        let mut g = OriginalGpuGraph {
            context: self.inner.context,
            api: self.inner.api.clone(),
            graph: None,
            exec: None,
            done: None,
            resources: Some(resources),
            last: None,
            launched: false,
            nodes: None,
            policy,
            last_sequence: 0,
        };
        // SIDE_MIXER: the side streams and their events exist before the capture begins (stream / event creation is not a capture-time call)
        let side = if policy == OriginalCapturePolicy::VerifierWindow && SIDE_STREAMS_WANTED.load(std::sync::atomic::Ordering::Relaxed) {
            match make_side(self.inner.context, &self.inner.api) {
                Ok(side) => Some(side),
                Err(e) => {
                    self.inner.capture.set(false);
                    return combine(Err(e), g.close_inner());
                }
            }
        } else {
            None
        };
        let begin = call(self.inner.context, &self.inner.api, |a| a.begin(h));
        if let Err(primary) = begin {
            self.inner.capture.set(false);
            let dropped = side.map_or(Ok(()), |side| drop_side(self.inner.context, &self.inner.api, side));
            return combine(combine(Err(primary), dropped), g.close_inner());
        }
        let guard = match self.inner.context.enter() {
            Ok(v) => v,
            Err(e) => {
                poison(self.inner.context);
                return combine(Err(e), g.close_inner());
            }
        };
        // Body errors are primary, but EndCapture is always attempted before retirement.
        let mut token = OriginalCapture {
            stream: &self.inner,
            side,
            target: Cell::new(None),
        };
        let body_result = match g.resources.as_mut() {
            Some(r) => body(&mut token, r),
            None => Err(Error::ContextPoisoned),
        };
        let resource_result = g
            .resources
            .as_ref()
            .map_or(Err(Error::ContextPoisoned), |r| {
                r.validate_context(self.inner.context)
            });
        let body_result = combine(body_result, resource_result);
        let end = self.inner.api.end(h);
        self.inner.capture.set(false);
        if let Ok(graph) = end.as_ref() {
            g.graph = Some(*graph);
        }
        // the side streams ran nothing (their work is in the graph); the context is entered, so the handles are destroyed here
        let side_closed = match side {
            Some(side) => {
                let r = (0..2).fold(Ok(()), |r, i| {
                    let r = combine(r, self.inner.api.event_destroy(side.fork[i]));
                    let r = combine(r, self.inner.api.event_destroy(side.join[i]));
                    combine(r, self.inner.api.stream_destroy(side.streams[i]))
                });
                token.side = None;
                r
            }
            None => Ok(()),
        };
        let end = combine(end, side_closed);
        let pop = guard.finish();
        if end.is_err() || pop.is_err() {
            poison(self.inner.context);
            self.inner.failed.set(true);
        }
        let finish = combine(combine(body_result, end.map(|_| ())), pop);
        if let Err(primary) = finish {
            return combine(Err(primary), g.close_inner());
        }
        let graph = g.graph.ok_or(Error::ContextPoisoned)?;
        let captured = std::time::Instant::now();
        capture_timing::add(0, (captured - started).as_secs_f64() * 1e3);
        if policy == OriginalCapturePolicy::Registry || crate::host_profile::enabled() {
            let n = call(g.context, &g.api, |a| a.nodes(graph))?;
            g.nodes = Some(n);
            if n == 0 {
                return combine(
                    Err(Error::InvalidDriverValue("Original capture ZERO nodes")),
                    g.close_inner(),
                );
            }
        }
        // Instantiating needs device memory of its own; on a card filled to the limit it can be refused. That refusal is not sticky and
        // changes no state, so it must not poison the context: the caller (the window recorder) can fall back to fewer windows.
        let exec = call_unless(
            g.context,
            &g.api,
            |a| {
                if injected_window_oom(policy) {
                    return Err(Error::Driver { operation: "cuGraphInstantiateWithFlags", code: CUDA_ERROR_OUT_OF_MEMORY });
                }
                a.instantiate(graph)
            },
            is_graph_out_of_memory,
        );
        match exec {
            Ok(exec) => g.exec = Some(exec),
            Err(primary) => {
                capture_timing::add(1, captured.elapsed().as_secs_f64() * 1e3);
                if is_graph_out_of_memory(&primary) {
                    eprintln!("leleka-serve graph instantiate out of memory ({policy:?}); the context stays usable, the graph is dropped");
                }
                return combine(Err(primary), g.close_inner());
            }
        }
        let instantiate = call(g.context, &g.api, |a| {
            if policy == OriginalCapturePolicy::Registry {
                g.done = Some(a.event_create(false)?);
            } else {
                a.graph_destroy(graph)?;
                g.graph = None;
            }
            if matches!(
                policy,
                OriginalCapturePolicy::Mtp | OriginalCapturePolicy::VerifierWindow
            ) {
                let upload = a.upload(g.exec.ok_or(Error::ContextPoisoned)?, h);
                // The upload only warms the graph up (the first launch would do it): running out of memory there costs the warm-up,
                // not the engine (upstream 2a9a67c1).
                let upload = match upload {
                    Err(e) if is_graph_out_of_memory(&e) => {
                        eprintln!("leleka-serve graph upload out of memory ({policy:?}); skipped, the first launch uploads");
                        Ok(())
                    }
                    other => other,
                };
                let sync = a.stream_sync(h);
                combine(upload, sync)?;
            }
            Ok(())
        });
        capture_timing::add(1, captured.elapsed().as_secs_f64() * 1e3);
        if let Err(primary) = instantiate {
            return combine(Err(primary), g.close_inner());
        }
        Ok(g)
    }
    pub fn synchronize_with_receipt(&self) -> Result<OriginalStreamDrained<'ctx>> {
        self.synchronize()?;
        Ok(OriginalStreamDrained {
            stream: self.inner.clone(),
            sequence: self.inner.sequence.get(),
        })
    }
    pub fn close(self) -> Result<()> {
        if Rc::strong_count(&self.inner) != 1 {
            return Err(Error::InvalidQwenShape);
        }
        self.inner.close()
    }
}
/// Minted only after actual cuStreamSynchronize succeeds on this same stream.
pub struct OriginalStreamDrained<'ctx> {
    stream: Rc<Stream<'ctx>>,
    sequence: u64,
}
/// Exists only during real ThreadLocal capture. Private typed producers use the
/// actual stream handle; public callers cannot insert arbitrary kernel pointers.
pub struct OriginalCapture<'s, 'ctx> {
    stream: &'s Stream<'ctx>,
    /// claude/decode-sm120-switches (SIDE_MIXER): two side streams with their fork / join events, created before the capture begins when
    /// `set_side_streams_wanted(true)` asked for them (a verifier window with the switch on), destroyed once the capture has ended.
    side: Option<SideStreams>,
    /// While set, `stream_handle` hands out this side stream instead of the capture stream: the producers launch there.
    target: Cell<Option<usize>>,
}
#[derive(Clone, Copy)]
struct SideStreams {
    streams: [usize; 2],
    fork: [usize; 2],
    join: [usize; 2],
}
static SIDE_STREAMS_WANTED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
/// The next `VerifierWindow` capture creates the two side streams (SIDE_MIXER). Set by the window recorder around one recording.
pub(crate) fn set_side_streams_wanted(on: bool) {
    SIDE_STREAMS_WANTED.store(on, std::sync::atomic::Ordering::Relaxed);
}
fn make_side(c: &Context<'_>, api: &abi::Api) -> Result<SideStreams> {
    call(c, api, |a| {
        let mut out = SideStreams { streams: [0; 2], fork: [0; 2], join: [0; 2] };
        for i in 0..2 {
            out.streams[i] = a.stream_create(true)?;
            out.fork[i] = a.event_create(false)?;
            out.join[i] = a.event_create(false)?;
        }
        Ok(out)
    })
}
/// Streams and events of a finished (or abandoned) capture; the side streams never ran anything, so no synchronization is owed.
fn drop_side(c: &Context<'_>, api: &abi::Api, side: SideStreams) -> Result<()> {
    call(c, api, |a| {
        let mut r = Ok(());
        for i in 0..2 {
            r = combine(r, a.event_destroy(side.fork[i]));
            r = combine(r, a.event_destroy(side.join[i]));
            r = combine(r, a.stream_destroy(side.streams[i]));
        }
        r
    })
}
impl OriginalCapture<'_, '_> {
    pub(crate) fn has_side(&self) -> bool {
        self.side.is_some()
    }
    /// Branch the window's graph: everything captured on the capture stream so far is a dependency of what side stream `i` launches next, and
    /// the producers launch on side stream `i` until `side_end(i)`.
    pub(crate) fn side_fork(&self, i: usize) -> Result<()> {
        let side = self.side.ok_or(Error::InvalidQwenShape)?;
        let h = self.stream.validate()?;
        self.stream.api.event_record(side.fork[i], h)?;
        self.stream.api.stream_wait(side.streams[i], side.fork[i])?;
        self.target.set(Some(side.streams[i]));
        Ok(())
    }
    /// End of side stream `i`'s work: the producers go back to the capture stream; `side_join(i)` makes the capture stream depend on it.
    pub(crate) fn side_end(&self, i: usize) -> Result<()> {
        let side = self.side.ok_or(Error::InvalidQwenShape)?;
        self.stream.api.event_record(side.join[i], side.streams[i])?;
        self.target.set(None);
        Ok(())
    }
    pub(crate) fn side_join(&self, i: usize) -> Result<()> {
        let side = self.side.ok_or(Error::InvalidQwenShape)?;
        let h = self.stream.validate()?;
        self.stream.api.stream_wait(h, side.join[i])
    }
    pub fn validate_context(&self, c: &Context<'_>) -> Result<()> {
        if !std::ptr::eq(c, self.stream.context) {
            return Err(Error::ContextMismatch);
        }
        if !self.stream.capture.get() {
            return Err(Error::InvalidQwenShape);
        }
        self.stream.validate().map(|_| ())
    }
    pub(crate) fn stream_handle(&self, c: &Context<'_>) -> Result<usize> {
        self.validate_context(c)?;
        let capture = self.stream.validate()?;
        Ok(self.target.get().unwrap_or(capture))
    }
}
impl Drop for OriginalCapture<'_, '_> {
    fn drop(&mut self) {
        if self.stream.capture.replace(false) {
            // This also ends a capture during unwinding before the graph's real resource
            // owner is dropped. Failure poisons, causing that owner to be retained.
            let r = call(self.stream.context, &self.stream.api, |a| {
                let graph = a.end(self.stream.handle.get().ok_or(Error::ContextPoisoned)?)?;
                a.graph_destroy(graph)
            });
            if r.is_err() {
                self.stream.failed.set(true);
            }
        }
    }
}
/// One actual event. Re-records are only on its same real source stream, exactly
/// as Original stage copied/used/adapt/commit events; waits retain both streams.
pub struct OriginalGpuEvent<'ctx> {
    context: &'ctx Context<'ctx>,
    api: Rc<abi::Api>,
    handle: Option<usize>,
    kind: OriginalEventKind,
    source: Option<Rc<Stream<'ctx>>>,
    waiters: [Option<Rc<Stream<'ctx>>>; 8],
    recorded: bool,
    sequence: u64,
}
impl<'ctx> OriginalGpuEvent<'ctx> {
    fn handle(&self) -> Result<usize> {
        healthy(self.context)?;
        self.handle.ok_or(Error::ContextPoisoned)
    }
    pub fn validate_context(&self, c: &Context<'_>) -> Result<()> {
        if !std::ptr::eq(c, self.context) {
            return Err(Error::ContextMismatch);
        }
        self.handle().map(|_| ())
    }
    pub fn record(&mut self, s: &OriginalGpuStream<'ctx>) -> Result<()> {
        s.validate_context(self.context)?;
        if s.inner.capture.get() {
            return Err(Error::InvalidQwenShape);
        }
        if self
            .source
            .as_ref()
            .is_some_and(|old| !Rc::ptr_eq(old, &s.inner))
        {
            return Err(Error::ContextMismatch);
        }
        let e = self.handle()?;
        let h = s.inner.validate()?;
        let sequence = s.inner.bump()?;
        self.source = Some(s.inner.clone());
        call(self.context, &self.api, |a| a.event_record(e, h))?;
        self.recorded = true;
        self.sequence = sequence;
        Ok(())
    }
    pub fn wait_on(&mut self, s: &OriginalGpuStream<'ctx>) -> Result<()> {
        s.validate_context(self.context)?;
        if !self.recorded || s.inner.capture.get() {
            return Err(Error::InvalidQwenShape);
        }
        let e = self.handle()?;
        let h = s.inner.validate()?;
        let _sequence = s.inner.bump()?;
        if !self
            .waiters
            .iter()
            .flatten()
            .any(|x| Rc::ptr_eq(x, &s.inner))
        {
            let index = self
                .waiters
                .iter()
                .position(Option::is_none)
                .ok_or(Error::BudgetExceeded)?;
            self.waiters[index] = Some(s.inner.clone());
        }
        call(self.context, &self.api, |a| a.stream_wait(h, e))
    }
    pub fn query(&self) -> Result<bool> {
        if !self.recorded {
            return Err(Error::InvalidQwenShape);
        }
        let h = self.handle()?;
        call(self.context, &self.api, |a| a.event_query(h))
    }
    pub fn synchronize(&self) -> Result<()> {
        if !self.recorded {
            return Err(Error::InvalidQwenShape);
        }
        let h = self.handle()?;
        call(self.context, &self.api, |a| a.event_sync(h))
    }
    pub fn elapsed_ms(&self, later: &Self) -> Result<f32> {
        later.validate_context(self.context)?;
        if self.kind != OriginalEventKind::Timing
            || later.kind != OriginalEventKind::Timing
            || !self.recorded
            || !later.recorded
        {
            return Err(Error::InvalidQwenShape);
        }
        let a = self.handle()?;
        let b = later.handle()?;
        call(self.context, &self.api, |api| api.elapsed(a, b))
    }
    pub fn is_failed(&self) -> bool {
        self.context.is_poisoned() || self.handle.is_none()
    }
    pub fn close(mut self) -> Result<()> {
        self.close_inner()
    }
    fn close_inner(&mut self) -> Result<()> {
        let Some(e) = self.handle.take() else {
            return Ok(());
        };
        if self.context.is_poisoned() {
            std::mem::forget(self.api.clone());
            return Err(Error::ContextPoisoned);
        }
        let r = call(self.context, &self.api, |a| {
            let mut op = if self.recorded {
                a.event_sync(e)
            } else {
                Ok(())
            };
            for s in self.waiters.iter().flatten() {
                op = combine(op, a.stream_sync(s.validate()?));
            }
            if op.is_err() {
                return op;
            }
            a.event_destroy(e)
        });
        if r.is_err() {
            std::mem::forget(self.api.clone());
        }
        r
    }
}
impl Drop for OriginalGpuEvent<'_> {
    fn drop(&mut self) {
        let _ = self.close_inner();
    }
}
/// Keeps actual fixed-address device/mapped-host/modules/ABI resource owner R.
/// Changing replay inputs changes their DATA only, never captured kernel arguments.
pub struct OriginalGpuGraph<'ctx, R: OriginalGraphResources> {
    context: &'ctx Context<'ctx>,
    api: Rc<abi::Api>,
    graph: Option<usize>,
    exec: Option<usize>,
    done: Option<usize>,
    resources: Option<R>,
    last: Option<Rc<Stream<'ctx>>>,
    launched: bool,
    nodes: Option<usize>,
    policy: OriginalCapturePolicy,
    last_sequence: u64,
}
impl<'ctx, R: OriginalGraphResources> OriginalGpuGraph<'ctx, R> {
    fn validate(&self) -> Result<usize> {
        healthy(self.context)?;
        self.resources
            .as_ref()
            .ok_or(Error::ContextPoisoned)?
            .validate_context(self.context)?;
        self.exec.ok_or(Error::ContextPoisoned)
    }
    pub fn nodes(&self) -> Option<usize> {
        self.nodes
    }
    pub fn policy(&self) -> OriginalCapturePolicy {
        self.policy
    }
    pub fn validate_context(&self, c: &Context<'_>) -> Result<()> {
        if !std::ptr::eq(c, self.context) {
            return Err(Error::ContextMismatch);
        }
        self.validate().map(|_| ())
    }
    /// Enqueue without a host wait, matching Original pre/post/token replay loops.
    /// Same-executable overlapping launches are ordered on its same actual stream.
    pub fn enqueue(&mut self, s: &OriginalGpuStream<'ctx>) -> Result<()> {
        s.validate_context(self.context)?;
        if s.inner.capture.get() {
            return Err(Error::InvalidQwenShape);
        }
        if self.launched
            && self
                .last
                .as_ref()
                .is_some_and(|old| !Rc::ptr_eq(old, &s.inner))
        {
            return Err(Error::ContextMismatch);
        }
        let ex = self.validate()?;
        self.resources
            .as_ref()
            .ok_or(Error::ContextPoisoned)?
            .validate_replay_context(self.context)?;
        let st = s.inner.validate()?;
        let sequence = s.inner.bump()?;
        self.last = Some(s.inner.clone());
        self.launched = true;
        self.last_sequence = sequence;
        call(self.context, &self.api, |a| {
            a.launch(ex, st)?;
            if let Some(e) = self.done {
                a.event_record(e, st)?;
            }
            Ok(())
        })
    }
    pub fn launch<'g>(
        &'g mut self,
        s: &OriginalGpuStream<'ctx>,
    ) -> Result<OriginalGraphFlight<'g, 'ctx, R>> {
        self.enqueue(s)?;
        Ok(OriginalGraphFlight {
            graph: self,
            active: true,
        })
    }
    /// Actual completion receipt from the final same-stream fence. No caller
    /// boolean or other Context/stream can authorize retirement.
    pub fn resources_after_stream_drain(
        &mut self,
        done: &OriginalStreamDrained<'ctx>,
    ) -> Result<&R> {
        self.validate()?;
        healthy(self.context)?;
        if self.launched {
            let last = self.last.as_ref().ok_or(Error::ContextPoisoned)?;
            if !Rc::ptr_eq(last, &done.stream) || done.sequence < self.last_sequence {
                return Err(Error::InvalidQwenShape);
            }
            self.launched = false;
        }
        self.resources.as_ref().ok_or(Error::ContextPoisoned)
    }
    /// A real later recorded event on the SAME stream can retire many layer graphs
    /// with one Original token/commit probe. Its driver query and sequence are checked
    /// here; an earlier event or caller boolean never authorizes resource mutation.
    pub fn resources_after_event(&mut self, event: &OriginalGpuEvent<'ctx>) -> Result<&R> {
        self.validate()?;
        event.validate_context(self.context)?;
        if self.launched {
            let source = self.last.as_ref().ok_or(Error::ContextPoisoned)?;
            if !event.source.as_ref().is_some_and(|s| Rc::ptr_eq(s, source))
                || event.sequence <= self.last_sequence
                || !event.query()?
            {
                return Err(Error::InvalidQwenShape);
            }
            self.launched = false;
        }
        self.resources.as_ref().ok_or(Error::ContextPoisoned)
    }
    pub fn resources_after_wait(&mut self) -> Result<&R> {
        self.wait_inner()?;
        healthy(self.context)?;
        self.resources.as_ref().ok_or(Error::ContextPoisoned)
    }
    fn query_inner(&mut self) -> Result<bool> {
        self.validate()?;
        if !self.launched {
            return Ok(true);
        }
        let stream = self
            .last
            .as_ref()
            .ok_or(Error::ContextPoisoned)?
            .validate()?;
        let q = call(self.context, &self.api, |a| {
            if let Some(e) = self.done {
                a.event_query(e)
            } else {
                a.stream_query(stream)
            }
        })?;
        if q {
            self.launched = false;
        }
        Ok(q)
    }
    fn wait_inner(&mut self) -> Result<()> {
        self.validate()?;
        if !self.launched {
            return Ok(());
        }
        let s = self
            .last
            .as_ref()
            .ok_or(Error::ContextPoisoned)?
            .validate()?;
        call(self.context, &self.api, |a| a.stream_sync(s))?;
        self.launched = false;
        Ok(())
    }
    pub fn is_failed(&self) -> bool {
        self.context.is_poisoned() || self.exec.is_none()
    }
    pub fn close(mut self) -> Result<()> {
        self.close_inner()
    }
    fn close_inner(&mut self) -> Result<()> {
        // Failed completion retains actual R (including host DMA sources), not just an
        // accounting receipt. A poisoned Context's finalizer likewise retains VRAM.
        if self.context.is_poisoned() {
            if let Some(r) = self.resources.take() {
                std::mem::forget(r);
            }
            std::mem::forget(self.api.clone());
            self.exec.take();
            self.graph.take();
            self.done.take();
            return Err(Error::ContextPoisoned);
        }
        if self.exec.is_none() && self.graph.is_none() && self.done.is_none() {
            return Ok(());
        }
        let stream = self.last.as_ref().and_then(|s| s.handle.get());
        let r = call(self.context, &self.api, |a| {
            let drained = if self.launched {
                stream.map_or(Err(Error::ContextPoisoned), |s| a.stream_sync(s))
            } else {
                Ok(())
            };
            if drained.is_err() {
                return drained;
            }
            // Original reset order is executable -> graph -> completion event.
            let mut result = Ok(());
            if let Some(e) = self.exec.take() {
                result = combine(result, a.exec_destroy(e));
            }
            if let Some(g) = self.graph.take() {
                result = combine(result, a.graph_destroy(g));
            }
            if let Some(e) = self.done.take() {
                result = combine(result, a.event_destroy(e));
            }
            result
        });
        if r.is_err() {
            if let Some(resources) = self.resources.take() {
                std::mem::forget(resources);
            }
            std::mem::forget(self.api.clone());
            self.exec.take();
            self.graph.take();
            self.done.take();
        } else {
            self.launched = false;
            self.resources.take();
        }
        r
    }
}
impl<R: OriginalGraphResources> Drop for OriginalGpuGraph<'_, R> {
    fn drop(&mut self) {
        let _ = self.close_inner();
    }
}
/// Actual submitted work exclusively borrows its graph/resources until query or
/// sync observes completion. Dropping an unfinished flight attempts a real drain.
pub struct OriginalGraphFlight<'g, 'ctx, R: OriginalGraphResources> {
    graph: &'g mut OriginalGpuGraph<'ctx, R>,
    active: bool,
}
impl<R: OriginalGraphResources> OriginalGraphFlight<'_, '_, R> {
    pub fn query(&mut self) -> Result<bool> {
        let done = self.graph.query_inner()?;
        if done {
            self.active = false;
        }
        Ok(done)
    }
    pub fn wait(mut self) -> Result<()> {
        let result = self.graph.wait_inner();
        if result.is_ok() {
            self.active = false;
        }
        result
    }
    /// Registry's wait polls actual driver completion on a real monotonic deadline,
    /// with64 pauses between polls. Timeout keeps the graph pending; it never means ready.
    pub fn wait_ms(mut self, timeout: Duration) -> Result<OriginalWait> {
        let start = Instant::now();
        loop {
            if self.query()? {
                return Ok(OriginalWait::Complete);
            }
            if start.elapsed() >= timeout {
                self.active = false;
                return Ok(OriginalWait::TimedOut);
            }
            for _ in 0..64 {
                std::hint::spin_loop();
            }
        }
    }
}
impl<R: OriginalGraphResources> Drop for OriginalGraphFlight<'_, '_, R> {
    fn drop(&mut self) {
        if self.active {
            let _ = self.graph.wait_inner();
        }
    }
}

/// Literal graph identities, with Original layer/token/window/coupled separation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OriginalGraphKey {
    LayerPre(u8),
    LayerPost(u8),
    LayerPreA(u8),
    LayerPreB(u8),
    LayerPrefix { layer: u8, stages: u8 },
    Token,
    VerifyWindow(u8),
    VerifyCommit,
    MtpPrefill { rows: u8, device_inputs: bool },
    MtpRound { rows: u8, coupled: bool },
    MtpStep { step: u8, coupled: bool },
    Registry { qsa: bool, tokens: u32 },
}
impl OriginalGraphKey {
    fn validate(self) -> Result<()> {
        let valid = match self {
            Self::LayerPre(l) | Self::LayerPost(l) | Self::LayerPreA(l) | Self::LayerPreB(l) => {
                l < 48
            }
            Self::LayerPrefix { layer, stages } => layer < 48 && (1..=5).contains(&stages),
            Self::Token | Self::VerifyCommit => true,
            Self::VerifyWindow(t) => (1..=8).contains(&t),
            Self::MtpPrefill { rows, .. } | Self::MtpRound { rows, .. } => (1..=8).contains(&rows),
            Self::MtpStep { step, .. } => (1..=6).contains(&step),
            Self::Registry { tokens, .. } => tokens > 0,
        };
        if valid {
            Ok(())
        } else {
            Err(Error::InvalidQwenShape)
        }
    }
    fn policy(self) -> OriginalCapturePolicy {
        match self {
            Self::VerifyWindow(_) => OriginalCapturePolicy::VerifierWindow,
            Self::VerifyCommit => OriginalCapturePolicy::VerifierCommit,
            Self::MtpPrefill { .. } | Self::MtpRound { .. } | Self::MtpStep { .. } => {
                OriginalCapturePolicy::Mtp
            }
            Self::Registry { .. } => OriginalCapturePolicy::Registry,
            _ => OriginalCapturePolicy::Session,
        }
    }
}
/// Fixed upfront capacity, capture-once/replay-many: a hit never calls either
/// resource preparation or the body. No insertion can realloc captured owners.
pub struct OriginalGraphRegistry<'ctx, R: OriginalGraphResources> {
    context: &'ctx Context<'ctx>,
    entries: Vec<(OriginalGraphKey, OriginalGpuGraph<'ctx, R>)>,
    capacity: usize,
    captures: u64,
}
impl<'ctx, R: OriginalGraphResources> OriginalGraphRegistry<'ctx, R> {
    pub fn new(context: &'ctx Context<'ctx>, capacity: usize) -> Result<Self> {
        healthy(context)?;
        Self::planned_metadata_bytes(capacity)?;
        let mut entries = Vec::new();
        entries
            .try_reserve_exact(capacity)
            .map_err(|_| Error::HostAllocation)?;
        if entries
            .capacity()
            .checked_mul(std::mem::size_of::<(
                OriginalGraphKey,
                OriginalGpuGraph<'ctx, R>,
            )>())
            .and_then(|n| n.checked_add(std::mem::size_of::<Self>()))
            .is_none_or(|n| n > 16 * 1024 * 1024)
        {
            return Err(Error::BudgetExceeded);
        }
        Ok(Self {
            context,
            entries,
            capacity,
            captures: 0,
        })
    }
    pub fn planned_metadata_bytes(capacity: usize) -> Result<usize> {
        if !(1..=512).contains(&capacity) {
            return Err(Error::InvalidQwenShape);
        }
        let bytes = capacity
            .checked_mul(std::mem::size_of::<(
                OriginalGraphKey,
                OriginalGpuGraph<'ctx, R>,
            )>())
            .and_then(|n| n.checked_add(std::mem::size_of::<Self>()))
            .ok_or(Error::BudgetExceeded)?;
        if bytes > 16 * 1024 * 1024 {
            return Err(Error::BudgetExceeded);
        }
        Ok(bytes)
    }
    pub fn metadata_bytes(&self) -> usize {
        self.entries.capacity()
            * std::mem::size_of::<(OriginalGraphKey, OriginalGpuGraph<'ctx, R>)>()
            + std::mem::size_of::<Self>()
    }
    pub fn captures(&self) -> u64 {
        self.captures
    }
    pub fn len(&self) -> usize {
        self.entries.len()
    }
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }
    pub fn find_mut(
        &mut self,
        key: OriginalGraphKey,
    ) -> Result<Option<&mut OriginalGpuGraph<'ctx, R>>> {
        key.validate()?;
        healthy(self.context)?;
        Ok(self
            .entries
            .iter_mut()
            .find(|(k, _)| *k == key)
            .map(|(_, g)| g))
    }
    pub fn record(
        &mut self,
        key: OriginalGraphKey,
        stream: &mut OriginalGpuStream<'ctx>,
        prepare: impl FnOnce() -> Result<R>,
        body: impl FnOnce(&mut OriginalCapture<'_, 'ctx>, &mut R) -> Result<()>,
    ) -> Result<&mut OriginalGpuGraph<'ctx, R>> {
        key.validate()?;
        stream.validate_context(self.context)?;
        if let Some(index) = self.entries.iter().position(|(k, _)| *k == key) {
            return Ok(&mut self.entries[index].1);
        }
        if self.entries.len() == self.capacity {
            return Err(Error::BudgetExceeded);
        }
        let captures = self
            .captures
            .checked_add(1)
            .ok_or(Error::InvalidQwenShape)?;
        let graph = stream.capture_owned(key.policy(), prepare()?, body)?;
        let index = self.entries.len();
        self.entries.push((key, graph));
        self.captures = captures;
        Ok(&mut self.entries[index].1)
    }
    pub fn close(mut self) -> Result<()> {
        self.close_inner()
    }
    /// Close every cached graph but keep the registry (and its capture counter) for new captures.
    pub fn clear(&mut self) -> Result<()> {
        self.close_inner()
    }
    fn close_inner(&mut self) -> Result<()> {
        let mut result = Ok(());
        while let Some((_, g)) = self.entries.pop() {
            result = combine(result, g.close());
        }
        result
    }
}
impl<R: OriginalGraphResources> Drop for OriginalGraphRegistry<'_, R> {
    fn drop(&mut self) {
        let _ = self.close_inner();
    }
}

#[cfg(all(
    feature = "cuda-driver",
    any(target_os = "linux", target_os = "windows"),
    target_pointer_width = "64"
))]
#[path = "original_gpu_head_bridge.rs"]
mod native_head_bridge;

#[cfg(all(
    feature = "cuda-driver",
    any(target_os = "linux", target_os = "windows"),
    target_pointer_width = "64"
))]
#[path = "original_gpu_verify_bridge.rs"]
mod verifier_bridge;

/// Operator timing of `capture_owned` (host ms spent capturing, then instantiating + uploading), summed per thread
/// since the last `take`; read by the serve profile.
pub mod capture_timing {
    use std::cell::Cell;
    thread_local! { static SUMS: Cell<[f64; 3]> = const { Cell::new([0.0; 3]) }; }
    pub(crate) fn add(slot: usize, ms: f64) {
        SUMS.with(|s| {
            let mut v = s.get();
            v[slot] += ms;
            s.set(v);
        });
    }
    /// (capture ms, instantiate + upload ms, verifier window module loading ms) since the last call.
    pub fn take() -> (f64, f64, f64) {
        let v = SUMS.with(|s| s.replace([0.0; 3]));
        (v[0], v[1], v[2])
    }
}

#[cfg(test)]
mod oom_tests {
    use super::*;

    const OOM: Error = Error::Driver { operation: "cuGraphInstantiateWithFlags", code: CUDA_ERROR_OUT_OF_MEMORY };

    #[test]
    fn an_instantiate_out_of_memory_does_not_poison_the_context_but_every_other_failure_does() {
        let failed: Result<usize> = Err(OOM);
        // `call` (nothing recoverable): any error poisons, as it always did
        assert!(poisons(&failed, false, |_| false));
        // the instantiate step: the out-of-memory refusal leaves the context usable ...
        assert!(!poisons(&failed, false, is_graph_out_of_memory));
        // ... unless the context pop failed too, or the error is not that refusal
        assert!(poisons(&failed, true, is_graph_out_of_memory));
        for other in [
            Error::Driver { operation: "cuGraphInstantiateWithFlags", code: 1 },
            Error::Driver { operation: "cuGraphInstantiateWithFlags", code: 700 },
            Error::Driver { operation: "cuStreamSynchronize", code: CUDA_ERROR_OUT_OF_MEMORY },
            Error::Multiple { primary: Box::new(OOM), secondary: Box::new(Error::ContextPoisoned) },
        ] {
            assert!(poisons::<usize>(&Err(other.clone()), false, is_graph_out_of_memory), "{other:?}");
        }
        assert!(!poisons(&Ok(1usize), false, is_graph_out_of_memory));
        assert!(poisons(&Ok(1usize), true, is_graph_out_of_memory));
    }

    #[test]
    fn only_the_graph_calls_count_as_a_recoverable_out_of_memory() {
        assert!(is_graph_out_of_memory(&OOM));
        assert!(is_graph_out_of_memory(&Error::Driver { operation: "cuGraphUpload", code: 2 }));
        assert!(!is_graph_out_of_memory(&Error::Driver { operation: "cuGraphLaunch", code: 2 }));
        assert!(!is_graph_out_of_memory(&Error::Driver { operation: "cuGraphUpload", code: 999 }));
        assert!(!is_graph_out_of_memory(&Error::HostAllocation));
    }
}
