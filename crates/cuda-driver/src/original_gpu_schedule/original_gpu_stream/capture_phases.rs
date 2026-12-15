//! Phases of `OriginalGpuStream::capture_owned`, split out by STRA-338 size pass 2.

use super::{
    CUDA_ERROR_OUT_OF_MEMORY, Cell, Context, Error, Instant, OriginalCapture, OriginalCapturePolicy, OriginalGpuGraph,
    OriginalGpuStream, OriginalGraphResources, Result, SIDE_STREAMS_WANTED, SideStreams, abi, call, call_unless,
    capture_timing, combine, drop_side, injected_window_oom, is_graph_out_of_memory, make_side, poison,
};

impl<'ctx> OriginalGpuStream<'ctx> {
    /// Validates the stream and resources, marks the stream as capturing and builds the (still empty) graph owner.
    pub(super) fn open_graph<R: OriginalGraphResources>(
        &self,
        policy: OriginalCapturePolicy,
        resources: R,
    ) -> Result<(usize, OriginalGpuGraph<'ctx, R>)> {
        resources.validate_context(self.inner.context)?;
        let h = self.inner.validate()?;
        if h == 0 {
            return Err(Error::InvalidQwenShape);
        }
        if self.inner.capture.replace(true) {
            return Err(Error::InvalidQwenShape);
        }
        let g = OriginalGpuGraph {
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
        Ok((h, g))
    }
    /// SIDE_MIXER: the side streams and their events exist before the capture begins (stream / event creation is not a
    /// capture-time call)
    fn side_streams(&self, policy: OriginalCapturePolicy) -> Result<Option<SideStreams>> {
        if policy == OriginalCapturePolicy::VerifierWindow
            && SIDE_STREAMS_WANTED.load(std::sync::atomic::Ordering::Relaxed)
        {
            make_side(self.inner.context, &self.inner.api).map(Some)
        } else {
            Ok(None)
        }
    }
    /// Side streams, BeginCapture and the recorded body; every failure leaves the stream not capturing.
    pub(super) fn record_graph<R: OriginalGraphResources>(
        &self,
        h: usize,
        g: &mut OriginalGpuGraph<'ctx, R>,
        policy: OriginalCapturePolicy,
        body: impl FnOnce(&mut OriginalCapture<'_, 'ctx>, &mut R) -> Result<()>,
    ) -> Result<()> {
        let side = match self.side_streams(policy) {
            Ok(side) => side,
            Err(e) => {
                self.inner.capture.set(false);
                return Err(e);
            }
        };
        let begin = call(self.inner.context, &self.inner.api, |a| a.begin(h));
        if let Err(primary) = begin {
            self.inner.capture.set(false);
            let dropped = side.map_or(Ok(()), |side| drop_side(self.inner.context, &self.inner.api, side));
            return combine(Err(primary), dropped);
        }
        self.record_body(h, g, side, body)
    }
    fn record_body<R: OriginalGraphResources>(
        &self,
        h: usize,
        g: &mut OriginalGpuGraph<'ctx, R>,
        side: Option<SideStreams>,
        body: impl FnOnce(&mut OriginalCapture<'_, 'ctx>, &mut R) -> Result<()>,
    ) -> Result<()> {
        let guard = self.inner.context.enter().inspect_err(|_| poison(self.inner.context))?;
        // Body errors are primary, but EndCapture is always attempted before retirement.
        let mut token = OriginalCapture { stream: &self.inner, side, target: Cell::new(None) };
        let body_result = Self::run_body(g, &mut token, self.inner.context, body);
        let end = self.inner.api.end(h);
        self.inner.capture.set(false);
        if let Ok(graph) = end.as_ref() {
            g.graph = Some(*graph);
        }
        let side_closed = self.destroy_side(side);
        token.side = None;
        let end = combine(end, side_closed);
        let pop = guard.finish();
        if end.is_err() || pop.is_err() {
            poison(self.inner.context);
            self.inner.failed.set(true);
        }
        combine(combine(body_result, end.map(|_| ())), pop)
    }
    fn run_body<R: OriginalGraphResources>(
        g: &mut OriginalGpuGraph<'ctx, R>,
        token: &mut OriginalCapture<'_, 'ctx>,
        context: &Context<'_>,
        body: impl FnOnce(&mut OriginalCapture<'_, 'ctx>, &mut R) -> Result<()>,
    ) -> Result<()> {
        let body_result = match g.resources.as_mut() {
            Some(r) => body(token, r),
            None => Err(Error::ContextPoisoned),
        };
        let resource_result = g.resources.as_ref().map_or(Err(Error::ContextPoisoned), |r| r.validate_context(context));
        combine(body_result, resource_result)
    }
    /// the side streams ran nothing (their work is in the graph); the context is entered, so the handles are destroyed
    /// here
    fn destroy_side(&self, side: Option<SideStreams>) -> Result<()> {
        match side {
            Some(side) => {
                let mut result = Ok(());
                for ((fork, join), stream) in side.fork.into_iter().zip(side.join).zip(side.streams) {
                    result = combine(result, self.inner.api.event_destroy(fork));
                    result = combine(result, self.inner.api.event_destroy(join));
                    result = combine(result, self.inner.api.stream_destroy(stream));
                }
                result
            }
            None => Ok(()),
        }
    }
}

/// The node count of the captured graph when it is wanted; a driver failure is returned as is.
pub(super) fn node_count<R: OriginalGraphResources>(
    g: &OriginalGpuGraph<'_, R>,
    graph: usize,
    policy: OriginalCapturePolicy,
) -> Result<Option<usize>> {
    if policy == OriginalCapturePolicy::Registry || crate::host_profile::enabled() {
        Ok(Some(call(g.context, &g.api, |a| a.nodes(graph))?))
    } else {
        Ok(None)
    }
}

/// Instantiates the captured graph, then completes the policy specific steps (completion event or graph release,
/// upload).
pub(super) fn instantiate<R: OriginalGraphResources>(
    g: &mut OriginalGpuGraph<'_, R>,
    h: usize,
    graph: usize,
    policy: OriginalCapturePolicy,
    captured: Instant,
) -> Result<()> {
    instantiate_exec(g, graph, policy, captured)?;
    let instantiate = call(g.context, &g.api, |a| {
        if policy == OriginalCapturePolicy::Registry {
            g.done = Some(a.event_create(false)?);
        } else {
            a.graph_destroy(graph)?;
            g.graph = None;
        }
        if matches!(policy, OriginalCapturePolicy::Mtp | OriginalCapturePolicy::VerifierWindow) {
            warm_upload(a, g.exec.ok_or(Error::ContextPoisoned)?, h, policy)?;
        }
        Ok(())
    });
    capture_timing::add(1, captured.elapsed().as_secs_f64() * 1e3);
    instantiate
}

/// Instantiating needs device memory of its own; on a card filled to the limit it can be refused. That refusal is not
/// sticky and changes no state, so it must not poison the context: the caller (the window recorder) can fall back to
/// fewer windows.
fn instantiate_exec<R: OriginalGraphResources>(
    g: &mut OriginalGpuGraph<'_, R>,
    graph: usize,
    policy: OriginalCapturePolicy,
    captured: Instant,
) -> Result<()> {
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
            report_instantiate_failure(&primary, policy, captured);
            return Err(primary);
        }
    }
    Ok(())
}

fn report_instantiate_failure(primary: &Error, policy: OriginalCapturePolicy, captured: Instant) {
    capture_timing::add(1, captured.elapsed().as_secs_f64() * 1e3);
    if is_graph_out_of_memory(primary) {
        eprintln!(
            "leleka-serve graph instantiate out of memory ({policy:?}); the context stays usable, the graph is dropped"
        );
    }
}

fn warm_upload(a: &abi::Api, exec: usize, h: usize, policy: OriginalCapturePolicy) -> Result<()> {
    let upload = a.upload(exec, h);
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
    combine(upload, sync)
}
