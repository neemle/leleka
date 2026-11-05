//! Moved out of the parent module by STRA-338: impl OriginalNativeHeadRows.

#[allow(unused_imports)]
use super::*;

impl<'ctx> OriginalNativeHeadRows<'ctx> {
    pub(super) fn new(head: Rc<HeadOwned<'ctx>>, t: usize) -> Result<Self> {
        if !(1..=8).contains(&t) {
            return Err(Error::InvalidQwenShape);
        }
        head.validate(head.context)?;
        let charge = t
            .checked_mul(head.n * 4 + head.n / 32 * 36 + head.vocab * 4)
            .ok_or(Error::InvalidSize)?;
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
        };
        let op = (|| {
            owner.mixed = Some(owner.head.context.allocate(t * owner.head.n * 4)?);
            owner.q8 = Some(owner.head.context.allocate(t * owner.head.n / 32 * 36)?);
            owner.logits = Some(owner.head.context.allocate(t * owner.head.vocab * 4)?);
            let guard = owner.head.context.enter()?;
            let mapped = MappedAllocation::new(t * 4);
            let pop = guard.finish();
            if pop.is_err() {
                owner.head.context.poison();
                owner.head.context.retain_driver();
            }
            owner.mapped = Some(combine(mapped, pop)?);
            Ok(())
        })();
        if let Err(primary) = op {
            return combine(Err(primary), owner.close_inner());
        }
        Ok(owner)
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
    pub(super) fn buffer<'a>(&'a self, b: &'a Option<DeviceBuffer<'ctx>>) -> Result<&'a DeviceBuffer<'ctx>> {
        b.as_ref().ok_or(Error::ContextPoisoned)
    }
    pub(super) fn output_address(&self) -> Result<u64> {
        self.mapped
            .as_ref()
            .ok_or(Error::ContextPoisoned)?
            .address(0, self.t * 4)
    }
    pub(super) fn projection(&self) -> Result<Vec<Command>> {
        self.validate_context(self.head.context)?;
        projection_commands(
            &self.head,
            self.buffer(&self.mixed)?,
            self.buffer(&self.q8)?,
            self.buffer(&self.logits)?,
            self.t,
        )
    }
    pub(super) fn greedy(&self) -> Result<Command> {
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
    pub(super) fn prepare_commands(&self, commands: &[Command]) -> Result<()> {
        self.commands
            .borrow_mut()
            .try_reserve_exact(commands.len())
            .map_err(|_| Error::HostAllocation)?;
        let k = self.head.kernels.as_ref().ok_or(Error::ContextPoisoned)?;
        for c in commands {
            k.module(c.name)?.admit(c)?;
        }
        Ok(())
    }
    pub(super) fn submit(&self, stream: usize, mut commands: Vec<Command>) -> Result<()> {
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
        Ok(NativeHeadFlight {
            rows: self,
            stream,
            active: true,
        })
    }
    // Called ONLY by the genuine graph bridge after an actual launched graph drain,
    // or by NativeHeadFlight after its same-stream wait. No caller completion flag.
    pub(crate) fn finish_same_stream(
        &mut self,
        stream: &mut OriginalGpuStream<'ctx>,
        sampling: NativeHeadSampling<'_, 'ctx>,
    ) -> Result<NativeHeadSelection> {
        let NativeHeadSampling {
            position: pos0,
            params,
            history,
            history_len,
            path,
            enabled: head_sampling,
        } = sampling;
        self.validate_context(self.head.context)?;
        stream.validate_context(self.head.context)?;
        params.validate()?;
        if history_len > i32::MAX as usize {
            return Err(Error::InvalidSize);
        }
        if pos0.checked_add(self.t as u64 - 1).is_none() {
            return Err(Error::InvalidSize);
        }
        self.commands.borrow_mut().clear();
        if head_sampling && ((!params.greedy && params.temperature > 0.0) || history.is_some()) {
            let mut p = params;
            p.counter = pos0;
            // Original sampler ignores the history pointer entirely with penalties off.
            // An empty optional history must not create a zero-byte admission failure.
            let (history, history_len) = if p.penalty_last_n > 0 {
                let h = history.ok_or(Error::InvalidQwenShape)?;
                if history_len == 0 {
                    return Err(Error::InvalidQwenShape);
                }
                admit_history_prefix(
                    self.head.context,
                    h,
                    self.t
                        .checked_mul(history_len)
                        .and_then(|n| n.checked_mul(4))
                        .ok_or(Error::InvalidSize)?,
                )?;
                disjoint(h, self.buffer(&self.mixed)?)?;
                disjoint(h, self.buffer(&self.q8)?)?;
                disjoint(h, self.buffer(&self.logits)?)?;
                (Some(h), history_len)
            } else {
                (None, 0)
            };
            let mut commands = self.sample_commands(
                p,
                history,
                history_len,
                path,
                stream.native_head_stream_key()?,
            )?;
            self.prepare_commands(&commands)?;
            let span_sample = crate::host_profile::span("head.sample_sync");
            let operation = stream.with_enqueue(|h| self.submit(h, std::mem::take(&mut commands)));
            let sync = stream.synchronize();
            drop(span_sample);
            combine(operation, sync)?;
            self.commands.borrow_mut().clear();
        }
        let _span_ids = crate::host_profile::span("head.read_ids");
        let ids = self
            .mapped
            .as_ref()
            .ok_or(Error::ContextPoisoned)?
            .read_i32(self.t)?;
        if ids
            .iter()
            .any(|&id| id < 0 || id as usize >= self.head.vocab)
        {
            return Err(Error::InvalidDriverValue("Original NativeHead sampled id"));
        }
        Ok(NativeHeadSelection {
            ids,
            position: pos0,
            vocabulary: self.head.vocab,
        })
    }
    pub(super) fn sample_commands(
        &self,
        p: SamplerParams,
        history: Option<&DeviceBuffer<'ctx>>,
        history_len: usize,
        path: SamplerPath,
        stream_key: usize,
    ) -> Result<Vec<Command>> {
        let history = history.map(address).transpose()?.unwrap_or(0);
        let logits = address(self.buffer(&self.logits)?)?;
        let output = self.output_address()?;
        let v = self.head.vocab as i32;
        let t = self.t as i32;
        let shared = if history != 0 && history_len > 0 && p.penalty_last_n > 0 {
            self.head.vocab.div_ceil(32) * 4
        } else {
            0
        };
        let mut c = Vec::new();
        c.try_reserve_exact(2).map_err(|_| Error::HostAllocation)?;
        if p.greedy || p.temperature <= 0.0 {
            c.push(Command::new(
                greedy_entry(),
                [self.t as u32, 1, 1],
                [1024, 1, 1],
                shared.try_into().map_err(|_| Error::InvalidSize)?,
                vec![
                    Arg::Address(logits),
                    Arg::I32(v),
                    Arg::Address(history),
                    Arg::I32(history_len.try_into().map_err(|_| Error::InvalidSize)?),
                    Arg::Params(p),
                    Arg::I32(p.penalty_last_n),
                    Arg::I32(p.penalty_last_n),
                    Arg::Address(output),
                ],
            )?);
        } else if path == SamplerPath::Old {
            c.push(Command::new(
                "sampler_kernel",
                [self.t as u32, 1, 1],
                [1024, 1, 1],
                shared as u32,
                vec![
                    Arg::Address(logits),
                    Arg::I32(v),
                    Arg::I32(t),
                    Arg::Address(history),
                    Arg::I32(history_len as i32),
                    Arg::Params(p),
                    Arg::Address(output),
                ],
            )?);
        } else {
            let blocks = self.head.vocab.div_ceil(4096);
            let scratch = if path == SamplerPath::Split && blocks <= 64 {
                self.split_scratch(stream_key, 16 * blocks * 64)?
            } else {
                None
            };
            if let Some(scratch) = scratch {
                let k = if p.top_k > 0 && p.top_k < 64 {
                    p.top_k
                } else {
                    64
                }
                .min(v);
                c.push(cmd(
                    "sampler_split_part_kernel",
                    [blocks as u32, self.t as u32, 1],
                    [128, 1, 1],
                    vec![
                        Arg::Address(logits),
                        Arg::I32(v),
                        Arg::Address(history),
                        Arg::I32(history_len as i32),
                        Arg::Params(p),
                        Arg::I32(k),
                        Arg::I32(blocks as i32),
                        Arg::Address(scratch),
                    ],
                )?);
                c.push(cmd(
                    "sampler_split_merge_kernel",
                    [self.t as u32, 1, 1],
                    [32, 1, 1],
                    vec![
                        Arg::Address(scratch),
                        Arg::I32(blocks as i32),
                        Arg::I32(v),
                        Arg::Params(p),
                        Arg::I32(k),
                        Arg::Address(output),
                    ],
                )?);
            } else {
                c.push(Command::new(
                    "sampler_one_block_kernel",
                    [self.t as u32, 1, 1],
                    [1024, 1, 1],
                    shared as u32,
                    vec![
                        Arg::Address(logits),
                        Arg::I32(v),
                        Arg::Address(history),
                        Arg::I32(history_len as i32),
                        Arg::Params(p),
                        Arg::Address(output),
                    ],
                )?);
            }
        }
        Ok(c)
    }
    pub(super) fn split_scratch(&self, stream_key: usize, entries: usize) -> Result<Option<u64>> {
        const CAP: usize = 64 * 64 * 64;
        if entries == 0 || entries > CAP {
            return Ok(None);
        }
        // Same per-(device, actual stream) lifetime as Original. All fixed-T banks
        // share this model owner; streams never share a scratch buffer.
        let mut slots = self
            .head
            .sampling
            .try_borrow_mut()
            .map_err(|_| Error::InvalidQwenShape)?;
        let at = match slots.iter().position(|slot| slot.stream == stream_key) {
            Some(at) => at,
            None => {
                slots
                    .try_reserve_exact(1)
                    .map_err(|_| Error::HostAllocation)?;
                slots.push(SamplingScratch {
                    stream: stream_key,
                    buffer: None,
                    entries: 0,
                    failed: 0,
                    retired: Vec::new(),
                });
                slots.len() - 1
            }
        };
        let slot = &mut slots[at];
        if slot.entries >= entries {
            return slot.buffer.as_ref().map(address).transpose();
        }
        if slot.failed != 0 && entries >= slot.failed {
            return Ok(None);
        }
        slot.retired
            .try_reserve_exact(1)
            .map_err(|_| Error::HostAllocation)?;
        let want = (2 * slot.entries).min(CAP).max(entries);
        for n in [want, entries] {
            // Admission refusal is the original allocation-failure fallback; do not
            // swallow a physical-query/Context failure as an allocation shortage.
            if let Err(e) = admission(self.head.context, n * 8) {
                if matches!(e, Error::BudgetExceeded) {
                    continue;
                }
                return Err(e);
            }
            match self.head.context.allocate(n * 8) {
                Ok(b) => {
                    if let Some(old) = slot.buffer.replace(b) {
                        slot.retired.push(old);
                    }
                    slot.entries = n;
                    return slot.buffer.as_ref().map(address).transpose();
                }
                Err(Error::BudgetExceeded)
                | Err(Error::Driver {
                    operation: "cuMemAlloc_v2",
                    code: 2,
                }) => {}
                Err(e) => return Err(e),
            }
        }
        slot.failed = entries;
        Ok(None)
    }
    /// Actual ALL-row logits, only after caller's genuine graph/flight completion.
    pub(crate) fn completed_logits(&self) -> Result<&DeviceBuffer<'ctx>> {
        self.validate_context(self.head.context)?;
        self.buffer(&self.logits)
    }
    pub fn close(mut self) -> Result<()> {
        self.close_inner()
    }
    pub(super) fn close_inner(&mut self) -> Result<()> {
        if self.mixed.is_none()
            && self.q8.is_none()
            && self.logits.is_none()
            && self.mapped.is_none()
        {
            return Ok(());
        }
        self.failed.set(true);
        let context = self.head.context;
        let sync = context.synchronize();
        if sync.is_err() || context.is_poisoned() {
            context.poison();
            context.retain_driver();
            for b in [self.mixed.take(), self.q8.take(), self.logits.take()]
                .into_iter()
                .flatten()
            {
                std::mem::forget(b);
            }
            if let Some(m) = self.mapped.take() {
                std::mem::forget(m);
            }
            std::mem::forget(std::mem::take(self.commands.get_mut()));
            return combine(sync, Err(Error::ContextPoisoned));
        }
        self.commands.get_mut().clear();
        let mut result = Ok(());
        for b in [self.mixed.take(), self.q8.take(), self.logits.take()]
            .into_iter()
            .flatten()
        {
            result = combine(result, b.release());
        }
        let guard = context.enter()?;
        let mapped = self.mapped.take().map_or(Ok(()), |mut m| m.close());
        let pop = guard.finish();
        if mapped.is_err() || pop.is_err() {
            context.poison();
        }
        combine(combine(result, mapped), pop)
    }
}
