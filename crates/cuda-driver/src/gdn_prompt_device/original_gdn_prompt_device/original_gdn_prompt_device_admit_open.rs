//! Methods of `OriginalGdnPromptDevice`: `device_bytes`, `new`, `admit_budget`, `open` and 2 more.
//! Split out of `original_gdn_prompt_device` to keep its files under the line limit.

use super::{
    Context, DeviceBuffer, Error, GdnPrefillBatch, GdnPromptOptions, HISTORY, OriginalGdnPromptDevice, RESERVE, Result,
    SCRATCH, STATUS_BYTES, TensorCoreState,
};

impl<'ctx> OriginalGdnPromptDevice<'ctx> {
    pub fn device_bytes(capacity: usize) -> Result<usize> {
        if !(1..=8192).contains(&capacity) {
            return Err(Error::InvalidQwenShape);
        }
        Ok(SCRATCH + 2 * HISTORY + STATUS_BYTES)
    }
    pub(in super::super) fn new(
        context: &'ctx Context<'ctx>,
        (capacity, profile): (usize, crate::GrNativeProfile),
        options: GdnPromptOptions,
    ) -> Result<Self> {
        Self::admit_budget(context, capacity)?;
        let mut owner = Self {
            context,
            capacity,
            profile,
            batch: None,
            scratch: None,
            history: [None, None],
            stage: None,
            options,
            tensor_core: TensorCoreState::new(options.tensor_core_scan),
            failed: false,
        };
        let operation = owner.open();
        if let Err(e) = operation {
            let _ = owner.close();
            return Err(e);
        }
        Ok(owner)
    }
    /// The device budget and the free memory must cover the owner plus its reserve.
    fn admit_budget(context: &'ctx Context<'ctx>, capacity: usize) -> Result<()> {
        let required = Self::device_bytes(capacity)?.checked_add(RESERVE).ok_or(Error::BudgetExceeded)?;
        if context.is_poisoned() {
            return Err(Error::ContextPoisoned);
        }
        if context.allocated_bytes().checked_add(required).is_none_or(|x| x > context.budget_bytes())
            || context.memory_info()?.0 < required
        {
            return Err(Error::BudgetExceeded);
        }
        Ok(())
    }
    /// Creates the batch owner, the scratch and the two history buffers.
    fn open(&mut self) -> Result<()> {
        let context = self.context;
        self.batch = Some(context.gdn_prefill_batch_for_prompt(self.capacity)?);
        self.scratch = Some(context.allocate(SCRATCH)?);
        for slot in &mut self.history {
            *slot = Some(context.allocate(HISTORY)?)
        }
        if context.memory_info()?.0 < RESERVE {
            return Err(Error::BudgetExceeded);
        }
        Ok(())
    }
    pub fn is_failed(&self) -> bool {
        self.failed || self.context.is_poisoned() || self.batch.as_ref().is_none_or(GdnPrefillBatch::is_failed)
    }
    pub fn allocated_bytes(&self) -> usize {
        self.batch.as_ref().map_or(0, GdnPrefillBatch::allocated_bytes)
            + self.scratch.as_ref().map_or(0, DeviceBuffer::len)
            + self.history.iter().flatten().map(DeviceBuffer::len).sum::<usize>()
    }
}
