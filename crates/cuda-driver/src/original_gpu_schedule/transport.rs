//! Driver-call plumbing of the GPU schedule: error classification (transport, recoverable out-of-memory), poisoning of
//! the context on failure, the per-stream run/close guard, and the Context constructors for streams and events.

use super::{
    CUDA_ERROR_OUT_OF_MEMORY, Cell, Context, Error, OriginalCapturePolicy, OriginalEventKind, OriginalGpuEvent,
    OriginalGpuStream, OriginalStreamKind, Rc, Result, Stream, abi, combine,
};

pub(super) fn transport(e: &Error) -> bool {
    match e {
        Error::Driver { .. } | Error::ContextPoisoned | Error::UnexpectedContext => true,
        Error::Multiple { primary, secondary } => transport(primary) || transport(secondary),
        _ => false,
    }
}
/// The GPU schedule's poison: the flag plus the retained driver API. `#[track_caller]` so the line the first poison
/// prints names the driver call that gave up, not this helper (STRA-507).
#[track_caller]
pub(super) fn poison(c: &Context<'_>) {
    c.poison();
    c.retain_driver();
}
/// `poison` with the reason the failing driver call itself gives, so the line says which call gave up and with what
/// CUDA code rather than only where the flag was written (STRA-507).
#[track_caller]
pub(super) fn poison_because(c: &Context<'_>, reason: String) {
    c.poison_because(&reason, "", "");
    c.retain_driver();
}

/// What a failed driver call says about itself: the operation and the CUDA code for a driver error, the error's own
/// name for anything else. Never any request content.
fn driver_reason(error: &Error) -> String {
    match error {
        Error::Driver { operation, code } => format!("the driver call {operation} returned {code}"),
        other => format!("the driver call failed: {other:?}"),
    }
}
pub(super) fn healthy(c: &Context<'_>) -> Result<()> {
    if c.is_poisoned() || c.handle.is_none() { Err(Error::ContextPoisoned) } else { Ok(()) }
}
/// A graph instantiate (or upload) that ran out of device memory. Recoverable: the call did not run, no state changed,
/// and the driver returns the memory-allocation error without a sticky error (upstream a8c1d4b7 / 2a9a67c1: their
/// engine died on it). Only a bare driver error counts; one wrapped in `Multiple` carries a cleanup failure too, and
/// that is fatal.
pub(crate) fn is_graph_out_of_memory(e: &Error) -> bool {
    matches!(
        e,
        Error::Driver { operation: "cuGraphInstantiateWithFlags" | "cuGraphUpload", code: CUDA_ERROR_OUT_OF_MEMORY }
    )
}
/// Whether a driver call that ended with `op` (and whose context pop gave `pop_failed`) leaves the context unusable.
pub(super) fn poisons<T>(op: &Result<T>, pop_failed: bool, recoverable: fn(&Error) -> bool) -> bool {
    pop_failed || op.as_ref().err().is_some_and(|e| !recoverable(e))
}
pub(super) fn call<T>(c: &Context<'_>, api: &abi::Api, f: impl FnOnce(&abi::Api) -> Result<T>) -> Result<T> {
    call_unless(c, api, f, |_| false)
}
/// `call`, except that an error `recoverable` accepts does not poison the context (the caller undoes what it did and
/// goes on).
pub(super) fn call_unless<T>(
    c: &Context<'_>,
    api: &abi::Api,
    f: impl FnOnce(&abi::Api) -> Result<T>,
    recoverable: fn(&Error) -> bool,
) -> Result<T> {
    healthy(c)?;
    let guard = c.enter().inspect_err(|_| poison_because(c, "the current-context push failed".to_string()))?;
    let op = f(api);
    let pop = guard.finish();
    if poisons(&op, pop.is_err(), recoverable) {
        let failed = op.as_ref().err().or_else(|| pop.as_ref().err());
        let reason = failed.map_or_else(|| "the context could not be left".to_string(), driver_reason);
        poison_because(c, reason);
    }
    combine(op, pop)
}
/// Test hook (off unless set): `LELEKA_TEST_WINDOW_INSTANTIATE_OOM_AT=N` makes the N-th (1-based) verifier-window graph
/// instantiation of the process fail once with the driver's out-of-memory code, so the fallback can be exercised on a
/// card with room.
pub(super) fn injected_window_oom(policy: OriginalCapturePolicy) -> bool {
    static SEEN: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    if policy != OriginalCapturePolicy::VerifierWindow {
        return false;
    }
    let at = crate::settings::TEST_WINDOW_INSTANTIATE_OOM_AT.get();
    at != 0 && SEEN.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1 == at
}
impl Stream<'_> {
    pub(super) fn bump(&self) -> Result<u64> {
        let next = self.sequence.get().checked_add(1).ok_or(Error::InvalidQwenShape)?;
        self.sequence.set(next);
        Ok(next)
    }
    pub(super) fn validate(&self) -> Result<usize> {
        healthy(self.context)?;
        if self.failed.get() {
            return Err(Error::ContextPoisoned);
        }
        self.handle.get().ok_or(Error::ContextPoisoned)
    }
    pub(super) fn run<T>(&self, f: impl FnOnce(&abi::Api, usize) -> Result<T>) -> Result<T> {
        let h = self.validate()?;
        let r = call(self.context, &self.api, |a| f(a, h));
        if r.is_err() {
            self.failed.set(true);
        }
        r
    }
    pub(super) fn close(&self) -> Result<()> {
        let Some(h) = self.handle.take() else {
            return Ok(());
        };
        if self.context.is_poisoned() {
            self.failed.set(true);
            std::mem::forget(self.api.clone());
            return Err(Error::ContextPoisoned);
        }
        // Ending a capture is mandatory even when its typed body failed.
        let op = call(self.context, &self.api, |a| self.end_sync_destroy(a, h));
        if op.is_err() {
            self.failed.set(true);
            std::mem::forget(self.api.clone());
        }
        op
    }
    fn end_sync_destroy(&self, a: &abi::Api, h: usize) -> Result<()> {
        let mut graph = None;
        let ended = if self.capture.replace(false) {
            a.end(h).map(|g| {
                graph = Some(g);
            })
        } else {
            Ok(())
        };
        let sync = a.stream_sync(h);
        let destroy =
            if sync.is_ok() { if h == 0 { Ok(()) } else { a.stream_destroy(h) } } else { Err(Error::ContextPoisoned) };
        let destroy_graph = if sync.is_ok() {
            graph.take().map_or(Ok(()), |g| a.graph_destroy(g))
        } else {
            Err(Error::ContextPoisoned)
        };
        combine(combine(combine(ended, sync), destroy), destroy_graph)
    }
}
impl Drop for Stream<'_> {
    fn drop(&mut self) {
        let _ = self.close();
    }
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
        let h = call(self, &api, |a| a.stream_create(kind == OriginalStreamKind::NonBlocking))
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
        let h = call(self, &api, |a| a.event_create(kind == OriginalEventKind::Timing))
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
