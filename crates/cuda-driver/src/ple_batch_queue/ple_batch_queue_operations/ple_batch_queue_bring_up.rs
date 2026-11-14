//! Bring-up and invariants of the PLE batch queue: sizes its 15 device buffers for a row capacity, checks the memory
//! budget, loads the pack and batch kernel modules, and validates that buffers and weights belong to the context, have
//! the right size and do not overlap.

use super::{
    BufferHandle, Context, DeviceBuffer, ENTRIES, Error, KernelModule, PACK_ENTRIES, PLE_BATCH_QUEUE_BYTES,
    PleBatchQueue, PleBf16Mode, RESERVE, Result, SIZES, assets, combine,
};

impl<'ctx> PleBatchQueue<'ctx> {
    pub(in super::super) fn new(context: &'ctx Context<'ctx>, mode: PleBf16Mode) -> Result<Self> {
        Self::new_capacity(context, mode, 64)
    }
    pub(in super::super) fn new_capacity(
        context: &'ctx Context<'ctx>,
        mode: PleBf16Mode,
        capacity: usize,
    ) -> Result<Self> {
        if !(1..=8192).contains(&capacity) {
            return Err(Error::InvalidQwenShape);
        }
        let sizes = batch_sizes(capacity)?;
        let ptx = assets()?; // explicit pending refusal before any allocation/module.
        if context.is_poisoned() || context.handle.is_none() {
            return Err(Error::ContextPoisoned);
        }
        check_required(context, &sizes)?;
        let buffers = std::array::from_fn(|_| None);
        let mut owner =
            Self { capacity, sizes, context, buffers, pack_module: None, module: None, mode, failed: false };
        if let Err(error) = owner.init_resources(ptx) {
            return combine(Err(error), owner.close());
        }
        Ok(owner)
    }
    /// Allocates every buffer, loads both kernel modules under the context guard and re-checks the free memory.
    fn init_resources(&mut self, ptx: [&'static [u8]; 2]) -> Result<()> {
        let context = self.context;
        for (i, bytes) in self.sizes.into_iter().enumerate() {
            self.buffers[i] = Some(context.allocate(bytes)?);
        }
        let guard = context.enter()?;
        let load = self.load_modules(ptx);
        let pop = guard.finish();
        if pop.is_err() {
            context.poisoned.set(true);
        }
        combine(load, pop)?;
        self.handles()?;
        if context.memory_info()?.0 < RESERVE {
            return Err(Error::BudgetExceeded);
        }
        Ok(())
    }
    fn load_modules(&mut self, ptx: [&'static [u8]; 2]) -> Result<()> {
        self.pack_module = Some(KernelModule::load(ptx[0], &PACK_ENTRIES)?);
        self.module = Some(KernelModule::load(ptx[1], &ENTRIES)?);
        Ok(())
    }
    pub fn prompt_device_bytes(capacity: usize) -> Result<usize> {
        if !(1..=8192).contains(&capacity) {
            return Err(Error::InvalidQwenShape);
        }
        Ok(368640 + (PLE_BATCH_QUEUE_BYTES - 368640) / 64 * capacity)
    }
    pub fn capacity(&self) -> usize {
        self.capacity
    }
    pub fn allocated_bytes(&self) -> usize {
        self.buffers.iter().flatten().map(DeviceBuffer::len).sum()
    }
    pub fn is_failed(&self) -> bool {
        self.failed || self.context.is_poisoned() || self.context.handle.is_none()
    }
    pub fn validate_context(&self, context: &Context<'_>) -> Result<()> {
        if !std::ptr::eq(context, self.context) {
            return Err(Error::ContextMismatch);
        }
        self.handles().map(|_| ())
    }
    pub(in super::super) fn buffer(&self, i: usize) -> Result<&DeviceBuffer<'ctx>> {
        self.buffers[i].as_ref().ok_or(Error::ContextPoisoned)
    }
    pub(in super::super) fn handles(&self) -> Result<[BufferHandle; 15]> {
        if self.is_failed() || self.module.is_none() || self.pack_module.is_none() {
            return Err(Error::ContextPoisoned);
        }
        let first = self.buffer(0)?.handle.ok_or(Error::ContextPoisoned)?;
        let mut handles = [first; 15];
        for (i, bytes) in self.sizes.into_iter().enumerate() {
            handles[i] = self.checked_buffer(i, bytes, &handles)?;
        }
        if self.context.allocated_bytes() > self.context.budget {
            return Err(Error::BudgetExceeded);
        }
        Ok(handles)
    }
    /// Buffer `i` must belong to this context, have exactly `bytes` and overlap no earlier buffer.
    fn checked_buffer(&self, i: usize, bytes: usize, handles: &[BufferHandle; 15]) -> Result<BufferHandle> {
        let b = self.buffer(i)?;
        if !std::ptr::eq(b.context, self.context) {
            return Err(Error::ContextMismatch);
        }
        if b.bytes != bytes {
            return Err(Error::InvalidQwenShape);
        }
        let h = b.handle.ok_or(Error::ContextPoisoned)?;
        h.validate_projection_extent(bytes, 4)?;
        for (j, other) in handles.iter().take(i).enumerate() {
            if h.overlaps(bytes, *other, self.sizes[j]) {
                return Err(Error::OutputAliasesInput);
            }
        }
        Ok(h)
    }
    pub(in super::super) fn weight(&self, w: &DeviceBuffer<'_>, bytes: usize, alignment: u64) -> Result<BufferHandle> {
        if !std::ptr::eq(w.context, self.context) {
            return Err(Error::ContextMismatch);
        }
        if w.bytes != bytes {
            return Err(Error::InvalidQwenShape);
        }
        let h = w.handle.ok_or(Error::ContextPoisoned)?;
        h.validate_projection_extent(bytes, alignment)?;
        for (owned, count) in self.handles()?.into_iter().zip(self.sizes) {
            if h.overlaps(bytes, owned, count) {
                return Err(Error::OutputAliasesInput);
            }
        }
        Ok(h)
    }
}

/// Buffer sizes for a queue of `capacity` rows (the history is fixed).
fn batch_sizes(capacity: usize) -> Result<[usize; 15]> {
    let mut sizes = SIZES;
    for (i, size) in sizes.iter_mut().enumerate() {
        if i != 2 {
            *size = (*size / 64).checked_mul(capacity).ok_or(Error::BudgetExceeded)?;
        }
    }
    Ok(sizes)
}

/// The buffers plus the reserve must fit the context budget and the free device memory.
fn check_required(context: &Context<'_>, sizes: &[usize; 15]) -> Result<()> {
    let required = sizes
        .iter()
        .try_fold(0usize, |sum, n| sum.checked_add(*n).ok_or(Error::BudgetExceeded))?
        .checked_add(RESERVE)
        .ok_or(Error::BudgetExceeded)?;
    if context.allocated_bytes().checked_add(required).is_none_or(|n| n > context.budget)
        || context.memory_info()?.0 < required
    {
        return Err(Error::BudgetExceeded);
    }
    Ok(())
}
