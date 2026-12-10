//! Construction and execution of OriginalNativeHeadRows (the per-T head of the verifier): buffer allocation, finite-
//! logit verdict word, projection and greedy command build, graph capture, stream submit and selection read-back.

use super::{
    Arg, Cell, Command, Context, DeviceBuffer, Error, HeadOwned, MappedAllocation, NativeHeadFlight,
    NativeHeadSampling, NativeHeadSelection, OriginalCapture, OriginalGpuStream, OriginalNativeHead,
    OriginalNativeHeadRows, Rc, RefCell, Result, SamplerParams, address, admission, admit_history_prefix, combine,
    disjoint, greedy_entry, projection_commands, transport,
};

impl<'ctx> OriginalNativeHeadRows<'ctx> {
    pub(in super::super) fn new(head: Rc<HeadOwned<'ctx>>, t: usize) -> Result<Self> {
        if !(1..=8).contains(&t) {
            return Err(Error::InvalidQwenShape);
        }
        head.validate(head.context)?;
        let charge = t.checked_mul(head.n * 4 + head.n / 32 * 36 + head.vocab * 4).ok_or(Error::InvalidSize)?;
        admission(head.context, charge)?;
        let mut owner = Self {
            head,
            mixed: None,
            q8: None,
            logits: None,
            mapped: None,
            commands: RefCell::new(Vec::new()),
            t,
            failed: Cell::new(false),
            verdict_in_graph: Cell::new(false),
        };
        if let Err(primary) = owner.allocate_buffers() {
            return combine(Err(primary), owner.close_inner());
        }
        Ok(owner)
    }
    fn allocate_buffers(&mut self) -> Result<()> {
        let (t, context) = (self.t, self.head.context);
        self.mixed = Some(context.allocate(t * self.head.n * 4)?);
        self.q8 = Some(context.allocate(t * self.head.n / 32 * 36)?);
        self.logits = Some(context.allocate(t * self.head.vocab * 4)?);
        let guard = context.enter()?;
        // the ids, then the finite verdict word (read only when the graph carries the scan)
        let mapped = MappedAllocation::new(t * 4 + 4);
        let pop = guard.finish();
        if pop.is_err() {
            context.poison();
            context.retain_driver();
        }
        self.mapped = Some(combine(mapped, pop)?);
        self.rearm_finite_verdict()
    }
    /// The verify graph of these rows ends with the finite scan and its store to the verdict word (set before capture).
    pub(crate) fn set_finite_verdict_in_graph(&self, on: bool) {
        self.verdict_in_graph.set(on);
    }
    pub(crate) fn finite_verdict_in_graph(&self) -> bool {
        self.verdict_in_graph.get()
    }
    /// Device address of the verdict word, the destination of the graph's store.
    pub(crate) fn finite_verdict_address(&self) -> Result<u64> {
        self.mapped.as_ref().ok_or(Error::ContextPoisoned)?.address(self.t * 4, 4)
    }
    /// The word the graph stored, after a genuine drain: `Ok` when every logit was finite.
    pub(crate) fn read_finite_verdict(&self) -> Result<()> {
        let words = self.mapped.as_ref().ok_or(Error::ContextPoisoned)?.read_i32(self.t + 1)?;
        crate::original_verify::finite_verdict::decode_verdict(words[self.t])
    }
    /// Back to "not written": a window whose graph did not store its verdict reads as an error, not as finite.
    fn rearm_finite_verdict(&mut self) -> Result<()> {
        let pending = crate::original_verify::finite_verdict::VERDICT_PENDING.to_le_bytes();
        self.mapped.as_mut().ok_or(Error::ContextPoisoned)?.write(self.t * 4, &pending)
    }
    pub fn rows(&self) -> usize {
        self.t
    }
    pub(crate) fn belongs_to(&self, head: &OriginalNativeHead<'ctx>) -> bool {
        Rc::ptr_eq(&self.head, &head.inner)
    }
    pub fn validate_context(&self, c: &Context<'_>) -> Result<()> {
        self.head.validate(c)?;
        if self.failed.get()
            || self.mixed.is_none()
            || self.q8.is_none()
            || self.logits.is_none()
            || self.mapped.is_none()
        {
            Err(Error::ContextPoisoned)
        } else {
            Ok(())
        }
    }
    /// The actual producer fills this whole destination; no host readiness is minted.
    pub fn mixed_mut(&mut self) -> Result<&mut DeviceBuffer<'ctx>> {
        self.validate_context(self.head.context)?;
        self.mixed.as_mut().ok_or(Error::ContextPoisoned)
    }
    pub(in super::super) fn buffer<'a>(&'a self, b: &'a Option<DeviceBuffer<'ctx>>) -> Result<&'a DeviceBuffer<'ctx>> {
        b.as_ref().ok_or(Error::ContextPoisoned)
    }
    pub(in super::super) fn output_address(&self) -> Result<u64> {
        self.mapped.as_ref().ok_or(Error::ContextPoisoned)?.address(0, self.t * 4)
    }
    pub(in super::super) fn projection(&self) -> Result<Vec<Command>> {
        self.validate_context(self.head.context)?;
        projection_commands(
            &self.head,
            self.buffer(&self.mixed)?,
            self.buffer(&self.q8)?,
            self.buffer(&self.logits)?,
            self.t,
        )
    }
    pub(in super::super) fn greedy(&self) -> Result<Command> {
        let mut p = SamplerParams::default();
        p.greedy = true;
        p.temperature = 0.0;
        Command::new(
            greedy_entry(),
            [self.t as u32, 1, 1],
            [1024, 1, 1],
            0,
            vec![
                Arg::Address(address(self.buffer(&self.logits)?)?),
                Arg::I32(self.head.vocab as i32),
                Arg::Address(0),
                Arg::I32(0),
                Arg::Params(p),
                Arg::I32(0),
                Arg::I32(0),
                Arg::Address(self.output_address()?),
            ],
        )
    }
    pub(in super::super) fn prepare_commands(&self, commands: &[Command]) -> Result<()> {
        self.commands.borrow_mut().try_reserve_exact(commands.len()).map_err(|_| Error::HostAllocation)?;
        let k = self.head.kernels.as_ref().ok_or(Error::ContextPoisoned)?;
        for c in commands {
            k.module(c.name)?.admit(c)?;
        }
        Ok(())
    }
    pub(in super::super) fn submit(&self, stream: usize, mut commands: Vec<Command>) -> Result<()> {
        if stream == 0 {
            return Err(Error::InvalidQwenShape);
        }
        let k = self.head.kernels.as_ref().ok_or(Error::ContextPoisoned)?;
        let mut op = Ok(());
        for c in &mut commands {
            if op.is_ok() {
                op = k.module(c.name)?.launch(stream, c);
            }
        }
        self.commands.borrow_mut().extend(commands);
        if op.as_ref().err().is_some_and(transport) {
            self.failed.set(true);
            self.head.failed.set(true);
            self.head.context.poison();
        }
        op
    }
    /// Exact captured Verifier tail: one quantize ALL T, native MMVQ ALL T, greedy.
    pub fn capture_head_greedy(&mut self, capture: &mut OriginalCapture<'_, 'ctx>) -> Result<()> {
        capture.validate_context(self.head.context)?;
        let mut c = self.projection()?;
        c.push(self.greedy()?);
        self.prepare_commands(&c)?;
        self.submit(capture.stream_handle(self.head.context)?, c)
    }
    pub fn enqueue_head_greedy<'a>(
        &'a mut self,
        stream: &'a mut OriginalGpuStream<'ctx>,
    ) -> Result<NativeHeadFlight<'a, 'ctx>> {
        stream.validate_context(self.head.context)?;
        let mut c = self.projection()?;
        c.push(self.greedy()?);
        self.prepare_commands(&c)?;
        let op = stream.with_enqueue(|h| self.submit(h, c));
        if let Err(primary) = op {
            return combine(Err(primary), stream.synchronize());
        }
        Ok(NativeHeadFlight { rows: self, stream, active: true })
    }
    // Called ONLY by the genuine graph bridge after an actual launched graph drain,
    // or by NativeHeadFlight after its same-stream wait. No caller completion flag.
    pub(crate) fn finish_same_stream(
        &mut self,
        stream: &mut OriginalGpuStream<'ctx>,
        sampling: NativeHeadSampling<'_, 'ctx>,
    ) -> Result<NativeHeadSelection> {
        let NativeHeadSampling { position: pos0, params, history, history_len, enabled: head_sampling, .. } = sampling;
        self.check_sampling_request(stream, &params, history_len, pos0)?;
        if self.finite_verdict_in_graph() {
            self.rearm_finite_verdict()?;
        }
        self.commands.borrow_mut().clear();
        self.probe_completed_logits(pos0)?;
        if head_sampling && sampling_needed(&params, history.is_some()) {
            self.sample_on_stream(stream, sampling)?;
        }
        self.read_selection(pos0)
    }
    fn check_sampling_request(
        &self,
        stream: &OriginalGpuStream<'ctx>,
        params: &SamplerParams,
        history_len: usize,
        pos0: u64,
    ) -> Result<()> {
        self.validate_context(self.head.context)?;
        stream.validate_context(self.head.context)?;
        params.validate()?;
        if history_len > i32::MAX as usize {
            return Err(Error::InvalidSize);
        }
        if pos0.checked_add(self.t as u64 - 1).is_none() {
            return Err(Error::InvalidSize);
        }
        Ok(())
    }
    fn sample_on_stream(
        &mut self,
        stream: &mut OriginalGpuStream<'ctx>,
        sampling: NativeHeadSampling<'_, 'ctx>,
    ) -> Result<()> {
        let NativeHeadSampling { position: pos0, params, history, history_len, path, .. } = sampling;
        let mut p = params;
        p.counter = pos0;
        let (history, history_len) = self.penalty_history(&p, history, history_len)?;
        let sampling = NativeHeadSampling { params: p, history, history_len, path, ..sampling };
        let mut commands = self.sample_commands(sampling, stream.native_head_stream_key()?)?;
        self.prepare_commands(&commands)?;
        let span_sample = crate::host_profile::span("head.sample_sync");
        let operation = stream.with_enqueue(|h| self.submit(h, std::mem::take(&mut commands)));
        let sync = stream.synchronize();
        drop(span_sample);
        combine(operation, sync)?;
        self.commands.borrow_mut().clear();
        Ok(())
    }
    fn penalty_history<'a>(
        &self,
        p: &SamplerParams,
        history: Option<&'a DeviceBuffer<'ctx>>,
        history_len: usize,
    ) -> Result<(Option<&'a DeviceBuffer<'ctx>>, usize)> {
        // Original sampler ignores the history pointer entirely with penalties off.
        // An empty optional history must not create a zero-byte admission failure.
        if p.penalty_last_n <= 0 {
            return Ok((None, 0));
        }
        let h = history.ok_or(Error::InvalidQwenShape)?;
        if history_len == 0 {
            return Err(Error::InvalidQwenShape);
        }
        self.admit_penalty_history(h, history_len)?;
        Ok((Some(h), history_len))
    }
    fn admit_penalty_history(&self, h: &DeviceBuffer<'ctx>, history_len: usize) -> Result<()> {
        admit_history_prefix(
            self.head.context,
            h,
            self.t.checked_mul(history_len).and_then(|n| n.checked_mul(4)).ok_or(Error::InvalidSize)?,
        )?;
        disjoint(h, self.buffer(&self.mixed)?)?;
        disjoint(h, self.buffer(&self.q8)?)?;
        disjoint(h, self.buffer(&self.logits)?)
    }
    fn read_selection(&self, pos0: u64) -> Result<NativeHeadSelection> {
        let _span_ids = crate::host_profile::span("head.read_ids");
        let ids = self.mapped.as_ref().ok_or(Error::ContextPoisoned)?.read_i32(self.t)?;
        if ids.iter().any(|&id| id < 0 || id as usize >= self.head.vocab) {
            return Err(Error::InvalidDriverValue("Original NativeHead sampled id"));
        }
        Ok(NativeHeadSelection { ids, position: pos0, vocabulary: self.head.vocab })
    }
}
/// The sampler kernels run only for a stochastic request or one that carries a penalty history.
fn sampling_needed(params: &SamplerParams, has_history: bool) -> bool {
    (!params.greedy && params.temperature > 0.0) || has_history
}
