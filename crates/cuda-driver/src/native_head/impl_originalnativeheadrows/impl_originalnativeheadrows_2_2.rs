//! Moved out of the parent module by STRA-338: impl OriginalNativeHeadRows (2).

#[allow(unused_imports)]
use super::*;


impl<'ctx> OriginalNativeHeadRows<'ctx> {
    pub(in super::super) fn sample_commands(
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
    pub(in super::super) fn split_scratch(&self, stream_key: usize, entries: usize) -> Result<Option<u64>> {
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
    pub(in super::super) fn close_inner(&mut self) -> Result<()> {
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
