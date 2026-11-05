//! Moved out of the parent module by STRA-338: impl OriginalSampler.

#[allow(unused_imports)]
use super::*;


impl<'ctx> OriginalSampler<'ctx> {
    pub(in super::super) fn new(
        context: &'ctx Context<'ctx>,
        rows: usize,
        vocab: usize,
        history: usize,
    ) -> Result<Self> {
        if !(1..=64).contains(&rows) || !(1..=262144).contains(&vocab) || history > HIST {
            return Err(Error::InvalidQwenShape);
        }
        let ptx = asset().ok_or(Error::UnsupportedQwenOperation)?;
        let sizes = [
            0,
            rows * history.max(1) * 4,
            rows * 4,
            64,
            (HIST + DRAFTS) * 4,
            4,
            4,
            vocab * 4,
            vocab * 4,
        ];
        let charge = sizes
            .iter()
            .try_fold(0usize, |a, b| a.checked_add(*b))
            .ok_or(Error::InvalidSize)?;
        let required = charge.checked_add(RESERVE).ok_or(Error::InvalidSize)?;
        if context
            .allocated_bytes()
            .checked_add(required)
            .is_none_or(|n| n > context.budget)
            || context.memory_info()?.0 < required
        {
            return Err(Error::BudgetExceeded);
        }
        let mut owner = Self {
            context,
            module: None,
            mapped: None,
            buffers: std::array::from_fn(|_| None),
            rows,
            vocab,
            history,
            subset: None,
            next_draft: None,
            failed: false,
            scratch_entries: 0,
            scratch_failed: 0,
            retired: Vec::new(),
        };
        let operation = (|| {
            for (slot, bytes) in owner.buffers.iter_mut().zip(sizes) {
                if bytes > 0 {
                    *slot = Some(context.allocate(bytes)?);
                }
            }
            let guard = context.enter()?;
            let load: Result<()> = (|| {
                owner.module = Some(KernelModule::load(ptx, ENTRIES)?);
                owner.mapped = Some(MappedAllocation::new()?);
                Ok(())
            })();
            let pop = guard.finish();
            if load.is_err() || pop.is_err() {
                context.poisoned.set(true);
            }
            combine(load, pop)?;
            if context.memory_info()?.0 < RESERVE {
                return Err(Error::BudgetExceeded);
            }
            Ok(())
        })();
        if let Err(primary) = operation {
            return combine(Err(primary), owner.close());
        }
        Ok(owner)
    }
    pub fn allocated_bytes(&self) -> usize {
        self.buffers
            .iter()
            .flatten()
            .chain(self.retired.iter())
            .map(DeviceBuffer::len)
            .sum()
    }
    pub fn host_bytes(&self) -> usize {
        self.mapped.as_ref().map_or(0, MappedAllocation::bytes)
    }
    pub fn is_failed(&self) -> bool {
        self.failed || self.context.is_poisoned()
    }
    pub fn validate_context(&self, context: &Context<'_>) -> Result<()> {
        if !std::ptr::eq(context, self.context) {
            return Err(Error::ContextMismatch);
        }
        if self.is_failed() || self.module.is_none() || self.mapped.is_none() {
            return Err(Error::ContextPoisoned);
        }
        Ok(())
    }
    pub(in super::super) fn buffer(&self, i: usize) -> Result<&DeviceBuffer<'ctx>> {
        self.buffers
            .get(i)
            .and_then(Option::as_ref)
            .ok_or(Error::ContextPoisoned)
    }
    pub(in super::super) fn address(&self, i: usize) -> Result<u64> {
        Ok(self
            .buffer(i)?
            .handle
            .ok_or(Error::ContextPoisoned)?
            .qwen_address())
    }
    pub(in super::super) fn admit(&self, buffer: &DeviceBuffer<'_>, bytes: usize) -> Result<()> {
        self.validate_context(self.context)?;
        if !std::ptr::eq(buffer.context, self.context) {
            return Err(Error::ContextMismatch);
        }
        if buffer.bytes != bytes {
            return Err(Error::ShapeMismatch {
                expected: bytes,
                actual: buffer.bytes,
            });
        }
        let h = buffer.handle.ok_or(Error::ContextPoisoned)?;
        h.validate_projection_extent(bytes, 4)?;
        for b in self.buffers.iter().flatten().chain(self.retired.iter()) {
            let o = b.handle.ok_or(Error::ContextPoisoned)?;
            if h.overlaps(bytes, o, b.bytes) {
                return Err(Error::OutputAliasesInput);
            }
        }
        Ok(())
    }
    // Original per-stream scratch growth, doubling/retirement/failure memory.
    // This exclusive actor owner is the stream slot; previously handed addresses
    // remain owned until teardown, even though each public call already drains.
    pub(in super::super) fn split_scratch(&mut self, entries: usize) -> Result<bool> {
        const CAP: usize = 64 * 64 * 64;
        if entries == 0 || entries > CAP {
            return Err(Error::InvalidQwenShape);
        }
        if self.scratch_entries >= entries {
            return Ok(true);
        }
        if self.scratch_failed != 0 && entries >= self.scratch_failed {
            return Ok(false);
        }
        self.retired
            .try_reserve(1)
            .map_err(|_| Error::HostAllocation)?;
        let want = (self.scratch_entries * 2).min(CAP).max(entries);
        for n in [want, entries] {
            let bytes = n * 8;
            let required = bytes + RESERVE;
            if self
                .context
                .allocated_bytes()
                .checked_add(required)
                .is_none_or(|v| v > self.context.budget)
                || self.context.memory_info()?.0 < required
            {
                continue;
            }
            match self.context.allocate(bytes) {
                Ok(buffer) => {
                    if let Some(old) = self.buffers[0].replace(buffer) {
                        self.retired.push(old);
                    }
                    self.scratch_entries = n;
                    return Ok(true);
                }
                Err(Error::BudgetExceeded)
                | Err(Error::Driver {
                    operation: "cuMemAlloc_v2",
                    code: 2,
                }) => {}
                Err(error) => {
                    self.failed = true;
                    return Err(error);
                }
            }
        }
        self.scratch_failed = entries;
        Ok(false)
    }
    pub(in super::super) fn upload(&mut self, i: usize, bytes: &[u8]) -> Result<()> {
        let r = self.buffers[i]
            .as_mut()
            .ok_or(Error::ContextPoisoned)?
            .copy_from(bytes);
        if r.is_err() {
            self.failed = true;
        }
        r
    }
}
