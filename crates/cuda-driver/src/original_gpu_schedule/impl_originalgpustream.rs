//! Moved out of the parent module by STRA-338: impl OriginalGpuStream.

#[allow(unused_imports)]
use super::*;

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
