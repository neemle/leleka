//! Sampler launches of OriginalNativeHeadRows (greedy, one-block, split and merge kernels) with per-stream scratch
//! and penalty-history shared memory, plus completed-logits access and the ordered close or leak of the rows.

use super::{
    Arg, Command, DeviceBuffer, Error, NativeHeadSampling, OriginalNativeHeadRows, Result, SamplerParams, SamplerPath,
    SamplingScratch, address, admission, cmd, combine, greedy_entry,
};

impl<'ctx> OriginalNativeHeadRows<'ctx> {
    pub(in super::super) fn sample_commands(
        &self,
        sampling: NativeHeadSampling<'_, 'ctx>,
        stream_key: usize,
    ) -> Result<Vec<Command>> {
        let NativeHeadSampling { params: p, history, history_len, path, .. } = sampling;
        let a = self.sample_args(p, history, history_len)?;
        let mut c = Vec::new();
        c.try_reserve_exact(2).map_err(|_| Error::HostAllocation)?;
        if p.greedy || p.temperature <= 0.0 {
            c.push(self.greedy_sample(&a)?);
        } else if path == SamplerPath::Old {
            c.push(self.old_sample(&a)?);
        } else {
            self.split_or_one_block(&mut c, &a, path, stream_key)?;
        }
        Ok(c)
    }
    fn sample_args(
        &self,
        p: SamplerParams,
        history: Option<&DeviceBuffer<'ctx>>,
        history_len: usize,
    ) -> Result<SampleArgs> {
        let history = history.map(address).transpose()?.unwrap_or(0);
        let logits = address(self.buffer(&self.logits)?)?;
        let output = self.output_address()?;
        let v = self.head.vocab as i32;
        let t = self.t as i32;
        let shared = self.history_shared_bytes(&p, history, history_len);
        Ok(SampleArgs { p, logits, output, history, history_len, shared, v, t })
    }
    /// Dynamic shared memory the penalty history needs; zero when no history is passed.
    fn history_shared_bytes(&self, p: &SamplerParams, history: u64, history_len: usize) -> usize {
        if history != 0 && history_len > 0 && p.penalty_last_n > 0 { self.head.vocab.div_ceil(32) * 4 } else { 0 }
    }
    fn greedy_sample(&self, a: &SampleArgs) -> Result<Command> {
        Command::new(
            greedy_entry(),
            [self.t as u32, 1, 1],
            [1024, 1, 1],
            a.shared.try_into().map_err(|_| Error::InvalidSize)?,
            vec![
                Arg::Address(a.logits),
                Arg::I32(a.v),
                Arg::Address(a.history),
                Arg::I32(a.history_len.try_into().map_err(|_| Error::InvalidSize)?),
                Arg::Params(a.p),
                Arg::I32(a.p.penalty_last_n),
                Arg::I32(a.p.penalty_last_n),
                Arg::Address(a.output),
            ],
        )
    }
    fn old_sample(&self, a: &SampleArgs) -> Result<Command> {
        Command::new(
            "sampler_kernel",
            [self.t as u32, 1, 1],
            [1024, 1, 1],
            a.shared as u32,
            vec![
                Arg::Address(a.logits),
                Arg::I32(a.v),
                Arg::I32(a.t),
                Arg::Address(a.history),
                Arg::I32(a.history_len as i32),
                Arg::Params(a.p),
                Arg::Address(a.output),
            ],
        )
    }
    fn split_or_one_block(
        &self,
        c: &mut Vec<Command>,
        a: &SampleArgs,
        path: SamplerPath,
        stream_key: usize,
    ) -> Result<()> {
        let blocks = self.head.vocab.div_ceil(4096);
        let scratch = if path == SamplerPath::Split && blocks <= 64 {
            self.split_scratch(stream_key, 16 * blocks * 64)?
        } else {
            None
        };
        if let Some(scratch) = scratch {
            self.split_sample(c, a, scratch, blocks)
        } else {
            c.push(self.one_block_sample(a)?);
            Ok(())
        }
    }
    fn split_sample(&self, c: &mut Vec<Command>, a: &SampleArgs, scratch: u64, blocks: usize) -> Result<()> {
        let p = a.p;
        let k = if p.top_k > 0 && p.top_k < 64 { p.top_k } else { 64 }.min(a.v);
        c.push(cmd(
            "sampler_split_part_kernel",
            [blocks as u32, self.t as u32, 1],
            [128, 1, 1],
            vec![
                Arg::Address(a.logits),
                Arg::I32(a.v),
                Arg::Address(a.history),
                Arg::I32(a.history_len as i32),
                Arg::Params(p),
                Arg::I32(k),
                Arg::I32(blocks as i32),
                Arg::Address(scratch),
            ],
        )?);
        c.push(self.split_merge(a, scratch, blocks, k)?);
        Ok(())
    }
    fn split_merge(&self, a: &SampleArgs, scratch: u64, blocks: usize, k: i32) -> Result<Command> {
        cmd(
            "sampler_split_merge_kernel",
            [self.t as u32, 1, 1],
            [32, 1, 1],
            vec![
                Arg::Address(scratch),
                Arg::I32(blocks as i32),
                Arg::I32(a.v),
                Arg::Params(a.p),
                Arg::I32(k),
                Arg::Address(a.output),
            ],
        )
    }
    fn one_block_sample(&self, a: &SampleArgs) -> Result<Command> {
        Command::new(
            "sampler_one_block_kernel",
            [self.t as u32, 1, 1],
            [1024, 1, 1],
            a.shared as u32,
            vec![
                Arg::Address(a.logits),
                Arg::I32(a.v),
                Arg::Address(a.history),
                Arg::I32(a.history_len as i32),
                Arg::Params(a.p),
                Arg::Address(a.output),
            ],
        )
    }
    pub(in super::super) fn split_scratch(&self, stream_key: usize, entries: usize) -> Result<Option<u64>> {
        if entries == 0 || entries > SPLIT_SCRATCH_CAP {
            return Ok(None);
        }
        // Same per-(device, actual stream) lifetime as Original. All fixed-T banks
        // share this model owner; streams never share a scratch buffer.
        let mut slots = self.head.sampling.try_borrow_mut().map_err(|_| Error::InvalidQwenShape)?;
        let at = Self::sampling_slot(&mut slots, stream_key)?;
        self.grow_scratch(&mut slots[at], entries)
    }
    fn sampling_slot(slots: &mut Vec<SamplingScratch<'ctx>>, stream_key: usize) -> Result<usize> {
        if let Some(at) = slots.iter().position(|slot| slot.stream == stream_key) {
            return Ok(at);
        }
        slots.try_reserve_exact(1).map_err(|_| Error::HostAllocation)?;
        slots.push(SamplingScratch { stream: stream_key, buffer: None, entries: 0, failed: 0, retired: Vec::new() });
        Ok(slots.len() - 1)
    }
    fn grow_scratch(&self, slot: &mut SamplingScratch<'ctx>, entries: usize) -> Result<Option<u64>> {
        if slot.entries >= entries {
            return slot.buffer.as_ref().map(address).transpose();
        }
        if slot.failed != 0 && entries >= slot.failed {
            return Ok(None);
        }
        slot.retired.try_reserve_exact(1).map_err(|_| Error::HostAllocation)?;
        let want = (2 * slot.entries).min(SPLIT_SCRATCH_CAP).max(entries);
        for n in [want, entries] {
            if self.grow_to(slot, n)? {
                return slot.buffer.as_ref().map(address).transpose();
            }
        }
        slot.failed = entries;
        Ok(None)
    }
    /// True once the scratch holds `n` entries; false when the budget or the allocator refused.
    fn grow_to(&self, slot: &mut SamplingScratch<'ctx>, n: usize) -> Result<bool> {
        // Admission refusal is the original allocation-failure fallback; do not
        // swallow a physical-query/Context failure as an allocation shortage.
        if let Err(e) = admission(self.head.context, n * 8) {
            return if matches!(e, Error::BudgetExceeded) { Ok(false) } else { Err(e) };
        }
        match self.head.context.allocate(n * 8) {
            Ok(b) => {
                if let Some(old) = slot.buffer.replace(b) {
                    slot.retired.push(old);
                }
                slot.entries = n;
                Ok(true)
            }
            Err(Error::BudgetExceeded) | Err(Error::Driver { operation: "cuMemAlloc_v2", code: 2 }) => Ok(false),
            Err(e) => Err(e),
        }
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
        if self.is_released() {
            return Ok(());
        }
        self.failed.set(true);
        let context = self.head.context;
        let sync = context.synchronize();
        if sync.is_err() || context.is_poisoned() {
            context.poison();
            context.retain_driver();
            self.leak_all();
            return combine(sync, Err(Error::ContextPoisoned));
        }
        self.commands.get_mut().clear();
        let mut result = Ok(());
        for b in [self.mixed.take(), self.q8.take(), self.logits.take()].into_iter().flatten() {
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
    fn is_released(&self) -> bool {
        self.mixed.is_none() && self.q8.is_none() && self.logits.is_none() && self.mapped.is_none()
    }
    /// An uncertain Context never frees: every owner and queued command is leaked.
    fn leak_all(&mut self) {
        for b in [self.mixed.take(), self.q8.take(), self.logits.take()].into_iter().flatten() {
            std::mem::forget(b);
        }
        if let Some(m) = self.mapped.take() {
            std::mem::forget(m);
        }
        std::mem::forget(std::mem::take(self.commands.get_mut()));
    }
}
/// Largest per-stream scratch (entries of 8 bytes) the split sampler may keep.
const SPLIT_SCRATCH_CAP: usize = 64 * 64 * 64;
/// The resolved addresses and scalars one sampler launch is built from.
struct SampleArgs {
    p: SamplerParams,
    logits: u64,
    output: u64,
    history: u64,
    history_len: usize,
    shared: usize,
    v: i32,
    t: i32,
}
