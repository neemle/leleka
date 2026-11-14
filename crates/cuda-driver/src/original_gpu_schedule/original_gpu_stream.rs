//! The GPU schedule's stream handle: context and failure checks, observational priority, query and synchronize,
//! enqueue of host-to-device copies and flag raises, graph capture on the stream, and the drain receipt.

use super::{
    CUDA_ERROR_OUT_OF_MEMORY, Cell, Context, Error, Instant, OriginalCapture, OriginalCapturePolicy, OriginalGpuGraph,
    OriginalGpuStream, OriginalGraphResources, OriginalStreamDrained, Rc, Result, SIDE_STREAMS_WANTED, SideStreams,
    abi, call, call_unless, capture_timing, combine, drop_side, injected_window_oom, is_graph_out_of_memory, make_side,
    poison, transport,
};

mod capture_phases;

impl<'ctx> OriginalGpuStream<'ctx> {
    pub fn validate_context(&self, c: &Context<'_>) -> Result<()> {
        if !std::ptr::eq(c, self.inner.context) {
            return Err(Error::ContextMismatch);
        }
        self.inner.validate().map(|_| ())
    }
    pub fn is_failed(&self) -> bool {
        self.inner.failed.get() || self.inner.context.is_poisoned() || self.inner.handle.get().is_none()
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
    /// driver takes it (no callback thread), else the host callback of `enqueue_raise_u32`. The word's owner must
    /// outlive this stream's next fence.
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
        let guard = self.inner.context.enter().inspect_err(|_| poison(self.inner.context))?;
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
        // Measurement timer, not decision logic (instant-now exception in architecture.json).
        let started = std::time::Instant::now();
        let (h, mut g) = self.open_graph(policy, resources)?;
        if let Err(primary) = self.record_graph(h, &mut g, policy, body) {
            return combine(Err(primary), g.close_inner());
        }
        let graph = g.graph.ok_or(Error::ContextPoisoned)?;
        let captured = std::time::Instant::now();
        capture_timing::add(0, (captured - started).as_secs_f64() * 1e3);
        if let Some(n) = capture_phases::node_count(&g, graph, policy)? {
            g.nodes = Some(n);
            if n == 0 {
                return combine(Err(Error::InvalidDriverValue("Original capture ZERO nodes")), g.close_inner());
            }
        }
        if let Err(primary) = capture_phases::instantiate(&mut g, h, graph, policy, captured) {
            return combine(Err(primary), g.close_inner());
        }
        Ok(g)
    }
    pub fn synchronize_with_receipt(&self) -> Result<OriginalStreamDrained<'ctx>> {
        self.synchronize()?;
        Ok(OriginalStreamDrained { stream: self.inner.clone(), sequence: self.inner.sequence.get() })
    }
    pub fn close(self) -> Result<()> {
        if Rc::strong_count(&self.inner) != 1 {
            return Err(Error::InvalidQwenShape);
        }
        self.inner.close()
    }
}
