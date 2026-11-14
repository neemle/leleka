//! Construction and admission of the ephemeral routed owner: the two idle whole-triplet slots, the room check against
//! the context budget and free device memory, and the key checks that tie a staged triplet to its binding and layer.
//! Every allocation is made up front so a later stage can never fail on device memory.

use super::{
    CLOSED_MAXIMUM, Context, DeviceBuffer, EphemeralRoutedOwner, Error, MappedStage, ModelBinding,
    MoeRoutedSourceScope, MoeWeightDescriptor, RESERVE, ROLES, Result, SLOTS, Slot, binding_error, driver_error,
    empty_slot,
};

impl<'ctx> EphemeralRoutedOwner<'ctx> {
    /// Maximum is a sizing prediction from Root's actual 48 descriptor triplets,
    /// never a source capability. All six WHOLE allocations exist before return.
    /// PrefixPlan must observe their actual Context charge; no prediction credit.
    pub(in crate::qwen_forward) fn new(
        binding: &ModelBinding,
        context: &'ctx Context<'ctx>,
        maximum: [usize; 3],
    ) -> Result<Self> {
        Self::validate_maximum(maximum)?;
        let total = maximum
            .into_iter()
            .try_fold(0usize, |n, b| n.checked_add(b).ok_or(Error::Overflow))?
            .checked_mul(SLOTS)
            .ok_or(Error::Overflow)?;
        Self::room(context, total)?;
        let mut owner = Self {
            binding: binding.identity(),
            context,
            maximum,
            slots: std::array::from_fn(|_| empty_slot()),
            failed: false,
            mapped: None,
            #[cfg(test)]
            completed_loans: 0,
        };
        match owner.allocate_idle() {
            Ok(()) => Ok(owner),
            Err(primary) => owner.fail(primary),
        }
    }
    pub(in super::super) fn validate_maximum(maximum: [usize; 3]) -> Result<()> {
        for (bytes, ceiling) in maximum.into_iter().zip(CLOSED_MAXIMUM) {
            if bytes == 0 || bytes > ceiling || !bytes.is_multiple_of(256) {
                return Err(Error::InvalidDimension);
            }
        }
        Ok(())
    }
    fn allocate_idle(&mut self) -> Result<()> {
        let (context, maximum) = (self.context, self.maximum);
        for slot in &mut self.slots {
            let Slot::Idle { buffers, .. } = slot else {
                return Err(Error::IdentityMismatch);
            };
            for (destination, &bytes) in buffers.iter_mut().zip(&maximum) {
                *destination = Some(context.allocate(bytes).map_err(driver_error)?);
            }
        }
        Self::room(context, 0)
    }

    pub(in super::super) fn room(context: &Context<'_>, extra: usize) -> Result<()> {
        let needed = extra.checked_add(RESERVE).ok_or(Error::Overflow)?;
        if context.allocated_bytes().checked_add(needed).ok_or(Error::Overflow)? > context.budget_bytes() {
            return Err(Error::InputAllocation);
        }
        if context.memory_info().map_err(driver_error)?.0 < needed {
            return Err(Error::InputAllocation);
        }
        Ok(())
    }
    pub(in super::super) fn validate_slot(&self, binding: &ModelBinding, slot: usize) -> Result<()> {
        if self.failed || self.context.is_poisoned() {
            return Err(Error::CudaExecution);
        }
        if slot >= self.slot_count() || !self.binding.matches(&binding.identity()) {
            return Err(Error::IdentityMismatch);
        }
        Ok(())
    }
    pub(in crate::qwen_forward) fn validate(&self, binding: &ModelBinding, context: &Context<'_>) -> Result<()> {
        self.validate_slot(binding, 0)?;
        if !std::ptr::eq(self.context, context) {
            return Err(Error::IdentityMismatch);
        }
        Ok(())
    }
    pub(in crate::qwen_forward) fn is_failed(&self) -> bool {
        self.failed || self.context.is_poisoned()
    }
    #[cfg(test)]
    pub(in crate::qwen_forward) fn completed_loans(&self) -> u64 {
        self.completed_loans
    }
    pub(in super::super) fn keys(
        binding: &ModelBinding,
        source: &MoeRoutedSourceScope<'_, '_>,
        member: usize,
    ) -> Result<[MoeWeightDescriptor; 3]> {
        source.validate_binding(binding).map_err(binding_error)?;
        let keys = [
            source.descriptor(member, ROLES[0]).map_err(binding_error)?,
            source.descriptor(member, ROLES[1]).map_err(binding_error)?,
            source.descriptor(member, ROLES[2]).map_err(binding_error)?,
        ];
        for (role, key) in keys.iter().enumerate() {
            if !key_identity_ok(key, &keys[0]) || !key_shape_ok(key, role) {
                return Err(Error::IdentityMismatch);
            }
        }
        Ok(keys)
    }
    pub(in super::super) fn host_bytes(&self) -> Result<usize> {
        self.slots.iter().try_fold(std::mem::size_of::<Self>(), |n, slot| {
            n.checked_add(match slot {
                Slot::Pending { host_bytes, .. } => *host_bytes,
                _ => 0,
            })
            .ok_or(Error::Overflow)
        })
    }
    pub(in crate::qwen_forward) fn metadata_bytes(&self) -> usize {
        std::mem::size_of::<Self>() + self.mapped.as_ref().map_or(0, MappedStage::metadata_bytes)
    }
    pub(in crate::qwen_forward) fn allocated_bytes(&self) -> usize {
        if let Some(mapped) = &self.mapped {
            return mapped.allocated_bytes();
        }
        // Under poison, private driver retention may no longer expose buffers.
        // Preserve the actual whole Context charge as a conservative bound;
        // never claim zero cleanup from an empty opaque pending state.
        if self.context.is_poisoned() {
            return self.context.allocated_bytes();
        }
        // Pending destinations are opaque. Their exact key extents stay charged.
        self.slots
            .iter()
            .map(|slot| match slot {
                Slot::Pending { keys, .. } => keys.iter().map(|key| key.bytes).sum(),
                Slot::Idle { buffers, .. } | Slot::Completed { buffers, .. } => {
                    buffers.iter().flatten().map(DeviceBuffer::len).sum()
                }
                Slot::InUse => 0,
            })
            .sum()
    }

    /// Call inside exactly ONE genuine source callback. It finishes that source
    /// before Box->Vec detach/enqueue; caller must return, releasing artifact
    /// RefMut, BEFORE starting CPU preparation for another group.
    pub(in crate::qwen_forward) fn stage(
        &mut self,
        slot: usize,
        binding: &ModelBinding,
        source: &mut MoeRoutedSourceScope<'_, '_>,
        member: usize,
    ) -> Result<()> {
        let result = if let Some(mapped) = &mut self.mapped {
            mapped.stage(slot, binding, source, member)
        } else {
            self.stage_inner(slot, binding, source, member)
        };
        match result {
            Ok(()) => Ok(()),
            Err(primary) => self.fail(primary),
        }
    }
}
fn key_identity_ok(key: &MoeWeightDescriptor, first: &MoeWeightDescriptor) -> bool {
    key.layer < 48
        && key.layer == first.layer
        && key.expert.is_some()
        && key.expert == first.expert
        && !key.expert.is_some_and(|x| x >= 512)
}
fn key_shape_ok(key: &MoeWeightDescriptor, role: usize) -> bool {
    let shape = if role == 2 { (2560, 640) } else { (640, 2560) };
    let kind_ok = if role == 2 { matches!(key.raw_kind, 20 | 42) } else { matches!(key.raw_kind, 18 | 21 | 22 | 23) };
    key.role as usize == role
        && (key.rows, key.columns) == shape
        && key.bytes != 0
        && key.bytes.is_multiple_of(256)
        && kind_ok
}
