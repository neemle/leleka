//! Moved out of the parent module by STRA-338: fn set_side_streams_wanted, fn make_side, fn drop_side, impl OriginalCapture, impl Drop_for_OriginalCapture, impl OriginalGpuEvent ....

#[allow(unused_imports)]
use super::*;

/// The next `VerifierWindow` capture creates the two side streams (SIDE_MIXER). Set by the window recorder around one recording.
pub(crate) fn set_side_streams_wanted(on: bool) {
    SIDE_STREAMS_WANTED.store(on, std::sync::atomic::Ordering::Relaxed);
}
pub(super) fn make_side(c: &Context<'_>, api: &abi::Api) -> Result<SideStreams> {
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
pub(super) fn drop_side(c: &Context<'_>, api: &abi::Api, side: SideStreams) -> Result<()> {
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
impl<'ctx> OriginalGpuEvent<'ctx> {
    pub(super) fn handle(&self) -> Result<usize> {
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
    pub(super) fn close_inner(&mut self) -> Result<()> {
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
