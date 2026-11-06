//! Moved out of the parent module by STRA-338: impl Drop_for_EphemeralRoutedOwner, impl MappedStageShape, impl EphemeralRoutedOwner, impl MappedStage, impl Drop_for_MappedStage.

#[allow(unused_imports)]
use super::*;

impl Drop for EphemeralRoutedOwner<'_> {
    fn drop(&mut self) {
        let _ = self.release_all();
    }
}
impl MappedStageShape {
    pub(super) fn slots(self) -> usize {
        match self {
            Self::Single16 => 16,
            Self::Split8 => 8,
        }
    }
}
impl<'ctx> EphemeralRoutedOwner<'ctx> {
    pub(in crate::qwen_forward) fn new_mapped(
        binding: &ModelBinding,
        context: &'ctx Context<'ctx>,
        maximum: [usize; 3],
        shape: MappedStageShape,
    ) -> Result<Self> {
        let mapped = MappedStage::new(binding, context, maximum, shape)?;
        Ok(Self {
            binding: binding.identity(),
            context,
            maximum,
            slots: std::array::from_fn(|_| empty_slot()),
            failed: false,
            mapped: Some(mapped),
            #[cfg(test)]
            completed_loans: 0,
        })
    }
    pub(in crate::qwen_forward) fn slot_count(&self) -> usize {
        self.mapped.as_ref().map_or(SLOTS, |owner| owner.slots.len())
    }
    pub(in crate::qwen_forward) fn uses_mapped(&self) -> bool {
        self.mapped.is_some()
    }
    pub(in crate::qwen_forward) fn mapped_eligible(
        &self,
        binding: &ModelBinding,
        source: &MoeRoutedSourceScope<'_, '_>,
        member: usize,
    ) -> Result<bool> {
        self.validate(binding, self.context)?;
        let Some(mapped) = &self.mapped else {
            return Ok(false);
        };
        Self::keys(binding, source, member)?;
        let spans = [
            source.bank_span(member, ROLES[0]).map_err(binding_error)?,
            source.bank_span(member, ROLES[1]).map_err(binding_error)?,
            source.bank_span(member, ROLES[2]).map_err(binding_error)?,
        ];
        Ok(mapped.bank.as_ref().is_some_and(|bank| bank.eligible(&spans)))
    }
}
impl<'ctx> MappedStage<'ctx> {
    pub(super) fn new(
        binding: &ModelBinding,
        context: &'ctx Context<'ctx>,
        maximum: [usize; 3],
        shape: MappedStageShape,
    ) -> Result<Self> {
        for (bytes, ceiling) in maximum.into_iter().zip(CLOSED_MAXIMUM) {
            if bytes == 0 || bytes > ceiling || !bytes.is_multiple_of(256) {
                return Err(Error::InvalidDimension);
            }
        }
        let count = shape.slots();
        let extra = maximum
            .into_iter()
            .try_fold(36usize, |n, b| n.checked_add(b).ok_or(Error::Overflow))?
            .checked_mul(count)
            .ok_or(Error::Overflow)?;
        EphemeralRoutedOwner::room(context, extra)?;
        let (lease, members) = binding.retained_expert_bank_members().map_err(binding_error)?;
        let bank = Rc::new(context.mapped_expert_bank(lease, members).map_err(driver_error)?);
        let mut owner = Self { binding: binding.identity(), context, maximum, bank: Some(bank), slots: Vec::new() };
        owner.slots.try_reserve_exact(count).map_err(|_| Error::InputAllocation)?;
        let operation = (|| {
            for _ in 0..count {
                let mut buffers = std::array::from_fn(|_| None);
                for (buffer, bytes) in buffers.iter_mut().zip(maximum) {
                    *buffer = Some(context.allocate(bytes).map_err(driver_error)?);
                }
                let scratch = context.mapped_expert_copy_scratch().map_err(driver_error)?;
                owner.slots.push(MappedSlot::Idle { buffers, scratch: Some(scratch) });
            }
            EphemeralRoutedOwner::room(context, 0)?;
            if owner.metadata_bytes() > HOST_LIMIT {
                return Err(Error::InputAllocation);
            }
            Ok(())
        })();
        if let Err(primary) = operation {
            let _ = owner.release_all();
            return Err(primary);
        }
        Ok(owner)
    }
    pub(super) fn metadata_bytes(&self) -> usize {
        std::mem::size_of::<Self>()
            + self.slots.capacity() * std::mem::size_of::<MappedSlot<'ctx>>()
            + self.bank.as_ref().map_or(0, |bank| bank.metadata_bytes() + bank.page_overhead_bytes())
            + self
                .slots
                .iter()
                .map(|slot| match slot {
                    MappedSlot::Idle { scratch, .. } | MappedSlot::Completed { scratch, .. } => {
                        scratch.as_ref().map_or(0, MappedExpertCopyScratch::metadata_bytes)
                    }
                    _ => 0,
                })
                .sum::<usize>()
    }
    pub(super) fn allocated_bytes(&self) -> usize {
        if self.context.is_poisoned() {
            return self.context.allocated_bytes();
        }
        self.slots
            .iter()
            .map(|slot| match slot {
                MappedSlot::Idle { buffers, scratch } | MappedSlot::Completed { buffers, scratch, .. } => {
                    buffers.iter().flatten().map(DeviceBuffer::len).sum::<usize>()
                        + scratch.as_ref().map_or(0, MappedExpertCopyScratch::allocated_bytes)
                }
                MappedSlot::Pending { keys, .. } => keys.iter().map(|key| key.bytes).sum::<usize>() + 36,
                MappedSlot::InUse => 0,
            })
            .sum()
    }
    pub(super) fn validate(&self, binding: &ModelBinding, slot: usize) -> Result<()> {
        if self.context.is_poisoned() {
            return Err(Error::CudaExecution);
        }
        if slot >= self.slots.len() || !self.binding.matches(&binding.identity()) || self.bank.is_none() {
            return Err(Error::IdentityMismatch);
        }
        Ok(())
    }
    pub(super) fn stage(
        &mut self,
        slot: usize,
        binding: &ModelBinding,
        source: &mut MoeRoutedSourceScope<'_, '_>,
        member: usize,
    ) -> Result<()> {
        self.validate(binding, slot)?;
        let keys = EphemeralRoutedOwner::keys(binding, source, member)?;
        if !matches!(self.slots[slot], MappedSlot::Idle { .. }) {
            return Err(Error::IdentityMismatch);
        }
        if keys.iter().zip(self.maximum).any(|(key, max)| key.bytes > max) {
            return Err(Error::InputAllocation);
        }
        // Same exact Gate then Up then Down full encoded finite precedence.
        let spans = [
            source.mapped_span(member, ROLES[0]).map_err(binding_error)?,
            source.mapped_span(member, ROLES[1]).map_err(binding_error)?,
            source.mapped_span(member, ROLES[2]).map_err(binding_error)?,
        ];
        let bank = self.bank.as_ref().ok_or(Error::IdentityMismatch)?;
        if !bank.eligible(&spans) {
            return Err(Error::IdentityMismatch);
        }
        source.finish().map_err(binding_error)?;
        let prior = std::mem::replace(&mut self.slots[slot], MappedSlot::InUse);
        let MappedSlot::Idle { mut buffers, mut scratch } = prior else {
            return Err(Error::IdentityMismatch);
        };
        for (buffer, key) in buffers.iter_mut().zip(&keys) {
            if buffer.as_ref().is_some_and(|b| b.len() != key.bytes) {
                buffer.take().ok_or(Error::IdentityMismatch)?.release().map_err(driver_error)?;
            }
        }
        let extra = buffers
            .iter()
            .zip(&keys)
            .filter(|(b, _)| b.is_none())
            .try_fold(0usize, |n, (_, key)| n.checked_add(key.bytes).ok_or(Error::Overflow))?;
        EphemeralRoutedOwner::room(self.context, extra)?;
        for (buffer, key) in buffers.iter_mut().zip(&keys) {
            if buffer.is_none() {
                *buffer = Some(self.context.allocate(key.bytes).map_err(driver_error)?);
            }
        }
        let whole = [
            buffers[0].take().ok_or(Error::IdentityMismatch)?,
            buffers[1].take().ok_or(Error::IdentityMismatch)?,
            buffers[2].take().ok_or(Error::IdentityMismatch)?,
        ];
        let copy =
            bank.copy_triplet(spans, whole, scratch.take().ok_or(Error::IdentityMismatch)?).map_err(driver_error)?;
        self.slots[slot] = MappedSlot::Pending { keys, copy };
        Ok(())
    }
    pub(super) fn wait(&mut self, slot: usize, binding: &ModelBinding) -> Result<()> {
        self.validate(binding, slot)?;
        if matches!(self.slots[slot], MappedSlot::Completed { .. }) {
            return Ok(());
        }
        let prior = std::mem::replace(&mut self.slots[slot], MappedSlot::InUse);
        let MappedSlot::Pending { keys, copy } = prior else {
            return Err(Error::IdentityMismatch);
        };
        let (whole, scratch) = copy.wait().map_err(driver_error)?.into_parts();
        if whole.iter().zip(&keys).any(|(b, key)| b.len() != key.bytes) {
            return Err(Error::IdentityMismatch);
        }
        self.slots[slot] = MappedSlot::Completed { keys, buffers: whole.map(Some), scratch: Some(scratch) };
        Ok(())
    }
    pub(super) fn with_triplet<'source, 'group, T>(
        &mut self,
        slot: usize,
        binding: &ModelBinding,
        source: &mut MoeRoutedSourceScope<'source, 'group>,
        member: usize,
        consume: impl FnOnce(
            [&DeviceBuffer<'ctx>; 3],
            [MoeWeightDescriptor; 3],
            &mut MoeRoutedSourceScope<'source, 'group>,
        ) -> Result<T>,
    ) -> Result<T> {
        self.validate(binding, slot)?;
        let fresh = EphemeralRoutedOwner::keys(binding, source, member)?;
        let MappedSlot::Completed { keys, .. } = &self.slots[slot] else {
            return Err(Error::IdentityMismatch);
        };
        if *keys != fresh {
            return Err(Error::IdentityMismatch);
        }
        let prior = std::mem::replace(&mut self.slots[slot], MappedSlot::InUse);
        let MappedSlot::Completed { keys, buffers, scratch } = prior else {
            return Err(Error::IdentityMismatch);
        };
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            consume(
                [
                    buffers[0].as_ref().ok_or(Error::IdentityMismatch)?,
                    buffers[1].as_ref().ok_or(Error::IdentityMismatch)?,
                    buffers[2].as_ref().ok_or(Error::IdentityMismatch)?,
                ],
                keys,
                source,
            )
        }));
        self.slots[slot] = MappedSlot::Idle { buffers, scratch };
        match result {
            Ok(value) => {
                let value = value?;
                if self.context.is_poisoned() {
                    return Err(Error::CudaExecution);
                }
                Ok(value)
            }
            Err(primary) => {
                let _ = self.release_all();
                std::panic::resume_unwind(primary)
            }
        }
    }
    pub(super) fn drain(&mut self) -> Result<()> {
        for n in 0..self.slots.len() {
            if matches!(self.slots[n], MappedSlot::Pending { .. }) {
                let prior = std::mem::replace(&mut self.slots[n], MappedSlot::InUse);
                let MappedSlot::Pending { keys, copy } = prior else {
                    return Err(Error::IdentityMismatch);
                };
                let (whole, scratch) = copy.wait().map_err(driver_error)?.into_parts();
                if whole.iter().zip(&keys).any(|(b, key)| b.len() != key.bytes) {
                    return Err(Error::IdentityMismatch);
                }
                self.slots[n] = MappedSlot::Idle { buffers: whole.map(Some), scratch: Some(scratch) };
            } else if matches!(self.slots[n], MappedSlot::Completed { .. }) {
                let prior = std::mem::replace(&mut self.slots[n], MappedSlot::InUse);
                let MappedSlot::Completed { buffers, scratch, .. } = prior else {
                    return Err(Error::IdentityMismatch);
                };
                self.slots[n] = MappedSlot::Idle { buffers, scratch };
            } else if matches!(self.slots[n], MappedSlot::InUse) {
                return Err(Error::IdentityMismatch);
            }
        }
        Ok(())
    }
    pub(super) fn release_all(&mut self) -> Result<()> {
        let mut result = Ok(());
        for slot in &mut self.slots {
            let prior = std::mem::replace(slot, MappedSlot::InUse);
            match prior {
                MappedSlot::Idle { mut buffers, scratch } | MappedSlot::Completed { mut buffers, scratch, .. } => {
                    result = combine(result, close_buffers(&mut buffers));
                    if let Some(scratch) = scratch {
                        result = combine(result, scratch.close().map_err(driver_error));
                    }
                }
                MappedSlot::Pending { copy, .. } => result = combine(result, copy.close().map_err(driver_error)),
                MappedSlot::InUse => {}
            }
        }
        if let Some(bank) = self.bank.take() {
            match Rc::try_unwrap(bank) {
                Ok(bank) => result = combine(result, bank.close().map_err(driver_error)),
                Err(bank) => {
                    drop(bank);
                    result = combine(result, Err(Error::CudaExecution));
                }
            }
        }
        result
    }
}
impl Drop for MappedStage<'_> {
    fn drop(&mut self) {
        let _ = self.release_all();
    }
}
