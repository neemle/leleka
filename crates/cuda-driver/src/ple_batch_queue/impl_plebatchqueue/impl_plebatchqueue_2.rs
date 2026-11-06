//! Moved out of the parent module by STRA-338: impl PleBatchQueue.

#[allow(unused_imports)]
use super::*;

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
        let mut sizes = SIZES;
        for (i, size) in sizes.iter_mut().enumerate() {
            if i != 2 {
                *size = (*size / 64).checked_mul(capacity).ok_or(Error::BudgetExceeded)?;
            }
        }
        let ptx = assets()?; // explicit pending refusal before any allocation/module.
        if context.is_poisoned() || context.handle.is_none() {
            return Err(Error::ContextPoisoned);
        }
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
        let mut owner = Self {
            capacity,
            sizes,
            context,
            buffers: std::array::from_fn(|_| None),
            pack_module: None,
            module: None,
            mode,
            failed: false,
        };
        let operation = (|| {
            for (i, bytes) in sizes.into_iter().enumerate() {
                owner.buffers[i] = Some(context.allocate(bytes)?);
            }
            let guard = context.enter()?;
            let load = (|| {
                owner.pack_module = Some(KernelModule::load(ptx[0], &PACK_ENTRIES)?);
                owner.module = Some(KernelModule::load(ptx[1], &ENTRIES)?);
                Ok(())
            })();
            let pop = guard.finish();
            if pop.is_err() {
                context.poisoned.set(true);
            }
            combine(load, pop)?;
            owner.handles()?;
            if context.memory_info()?.0 < RESERVE {
                return Err(Error::BudgetExceeded);
            }
            Ok(())
        })();
        if let Err(error) = operation {
            return combine(Err(error), owner.close());
        }
        Ok(owner)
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
            handles[i] = h;
        }
        if self.context.allocated_bytes() > self.context.budget {
            return Err(Error::BudgetExceeded);
        }
        Ok(handles)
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
