//! A captured CUDA graph executable of the GPU schedule: enqueue or launch on a stream, the in-flight handle with
//! query/wait/timeout, the receipts (stream drain, event, wait) that allow its resources to be reused, and close/Drop.

use super::{
    Context, Duration, Error, Instant, OriginalCapturePolicy, OriginalGpuEvent, OriginalGpuGraph, OriginalGpuStream,
    OriginalGraphFlight, OriginalGraphResources, OriginalStreamDrained, OriginalWait, Rc, Result, abi, call, combine,
    healthy,
};

impl<'ctx, R: OriginalGraphResources> OriginalGpuGraph<'ctx, R> {
    pub(super) fn validate(&self) -> Result<usize> {
        healthy(self.context)?;
        self.resources.as_ref().ok_or(Error::ContextPoisoned)?.validate_context(self.context)?;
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
        self.check_enqueue_stream(s)?;
        let ex = self.validate()?;
        self.resources.as_ref().ok_or(Error::ContextPoisoned)?.validate_replay_context(self.context)?;
        let st = s.inner.validate()?;
        let sequence = s.inner.bump()?;
        self.last = Some(s.inner.clone());
        self.launched = true;
        self.last_sequence = sequence;
        self.launch_exec(ex, st)
    }
    fn check_enqueue_stream(&self, s: &OriginalGpuStream<'ctx>) -> Result<()> {
        s.validate_context(self.context)?;
        if s.inner.capture.get() {
            return Err(Error::InvalidQwenShape);
        }
        if self.launched && self.last.as_ref().is_some_and(|old| !Rc::ptr_eq(old, &s.inner)) {
            return Err(Error::ContextMismatch);
        }
        Ok(())
    }
    fn launch_exec(&self, ex: usize, st: usize) -> Result<()> {
        call(self.context, &self.api, |a| {
            a.launch(ex, st)?;
            if let Some(e) = self.done {
                a.event_record(e, st)?;
            }
            Ok(())
        })
    }
    pub fn launch<'g>(&'g mut self, s: &OriginalGpuStream<'ctx>) -> Result<OriginalGraphFlight<'g, 'ctx, R>> {
        self.enqueue(s)?;
        Ok(OriginalGraphFlight { graph: self, active: true })
    }
    /// Actual completion receipt from the final same-stream fence. No caller
    /// boolean or other Context/stream can authorize retirement.
    pub fn resources_after_stream_drain(&mut self, done: &OriginalStreamDrained<'ctx>) -> Result<&R> {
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
    pub(super) fn query_inner(&mut self) -> Result<bool> {
        self.validate()?;
        if !self.launched {
            return Ok(true);
        }
        let stream = self.last.as_ref().ok_or(Error::ContextPoisoned)?.validate()?;
        let q = call(self.context, &self.api, |a| {
            if let Some(e) = self.done { a.event_query(e) } else { a.stream_query(stream) }
        })?;
        if q {
            self.launched = false;
        }
        Ok(q)
    }
    pub(super) fn wait_inner(&mut self) -> Result<()> {
        self.validate()?;
        if !self.launched {
            return Ok(());
        }
        let s = self.last.as_ref().ok_or(Error::ContextPoisoned)?.validate()?;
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
    pub(super) fn close_inner(&mut self) -> Result<()> {
        // Failed completion retains actual R (including host DMA sources), not just an
        // accounting receipt. A poisoned Context's finalizer likewise retains VRAM.
        if self.context.is_poisoned() {
            self.retain_after_failure();
            return Err(Error::ContextPoisoned);
        }
        if self.exec.is_none() && self.graph.is_none() && self.done.is_none() {
            return Ok(());
        }
        let stream = self.last.as_ref().and_then(|s| s.handle.get());
        let api = Rc::clone(&self.api);
        let r = call(self.context, &api, |a| self.drain_and_destroy(a, stream));
        if r.is_err() {
            self.retain_after_failure();
        } else {
            self.launched = false;
            self.resources.take();
        }
        r
    }
    fn retain_after_failure(&mut self) {
        if let Some(resources) = self.resources.take() {
            std::mem::forget(resources);
        }
        std::mem::forget(self.api.clone());
        self.exec.take();
        self.graph.take();
        self.done.take();
    }
    fn drain_and_destroy(&mut self, a: &abi::Api, stream: Option<usize>) -> Result<()> {
        let drained =
            if self.launched { stream.map_or(Err(Error::ContextPoisoned), |s| a.stream_sync(s)) } else { Ok(()) };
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
    }
}
impl<R: OriginalGraphResources> Drop for OriginalGpuGraph<'_, R> {
    fn drop(&mut self) {
        let _ = self.close_inner();
    }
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
        // Measurement timer, not decision logic (instant-now exception in architecture.json).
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
