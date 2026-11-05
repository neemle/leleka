//! Moved out of the parent module by STRA-338: impl MoeWeightCache.

#[allow(unused_imports)]
use super::*;


#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
impl<'ctx> MoeWeightCache<'ctx> {
    pub(in super::super) fn routed_output_owner(
        &self,
        binding: &ModelBinding,
        context: &Context<'_>,
    ) -> Result<Rc<cache_routed_outputs::RoutedOutputBank<'ctx>>> {
        self.validate(binding, context)?;
        self.routed_outputs
            .as_ref()
            .map(Rc::clone)
            .ok_or(Error::IdentityMismatch)
    }
    pub(in super::super) fn uses_mapped_expert_source(&self) -> Result<bool> {
        let Some(owner) = &self.ephemeral_routed else {
            return Ok(false);
        };
        Ok(owner
            .try_borrow()
            .map_err(|_| Error::IdentityMismatch)?
            .uses_mapped())
    }
    pub(in super::super) fn ephemeral_routed_owner(
        &self,
        binding: &ModelBinding,
        context: &Context<'_>,
    ) -> Result<Rc<RefCell<cache_ephemeral_routed::EphemeralRoutedOwner<'ctx>>>> {
        self.validate(binding, context)?;
        self.ephemeral_routed
            .as_ref()
            .map(Rc::clone)
            .ok_or(Error::IdentityMismatch)
    }
    pub(in super::super) fn routed_resident_owner(
        &self,
        binding: &ModelBinding,
        context: &Context<'_>,
    ) -> Result<Rc<RoutedResidentOwner<'ctx>>> {
        self.validate(binding, context)?;
        if !self.uses_strata_adaptive_experts() {
            return Err(Error::IdentityMismatch);
        }
        let owner = self
            .routed_resident
            .as_ref()
            .ok_or(Error::IdentityMismatch)?;
        if !owner.matches_context(context) {
            return Err(Error::IdentityMismatch);
        }
        Ok(Rc::clone(owner))
    }
    /// Loan the three actual immutable whole buffers from one completed slot.
    /// No fill, polling or mutable cache access occurs while this callback runs.
    #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    pub(in super::super) fn with_adaptive_triplet_routed_source<'source, 'group, T>(
        &self,
        binding: &ModelBinding,
        source: &mut crate::model_binding::qwen4exp_input::MoeRoutedSourceScope<'source, 'group>,
        member: usize,
        consume: impl FnOnce(
            [&DeviceBuffer<'ctx>; 3],
            &RoutedSourceHealth<'_, 'ctx>,
            &mut crate::model_binding::qwen4exp_input::MoeRoutedSourceScope<'source, 'group>,
        ) -> Result<T>,
    ) -> Result<T> {
        self.validate(binding, self.context)?;
        source.validate_binding(binding).map_err(binding_error)?;
        let adaptive = self.adaptive.as_ref().ok_or(Error::IdentityMismatch)?;
        let keys = [
            source
                .descriptor(member, MoeMatrixRole::Gate)
                .map_err(binding_error)?,
            source
                .descriptor(member, MoeMatrixRole::Up)
                .map_err(binding_error)?,
            source
                .descriptor(member, MoeMatrixRole::Down)
                .map_err(binding_error)?,
        ];
        if keys
            .iter()
            .any(|key| key.layer != keys[0].layer || key.expert != keys[0].expert)
            || keys[0].expert.is_none()
        {
            return Err(Error::IdentityMismatch);
        }
        let raw = |key| match adaptive.matrix(binding, key)? {
            Some(CachedMoeMatrix::Raw(raw)) => Ok(raw),
            _ => Err(Error::IdentityMismatch),
        };
        let buffers = [raw(keys[0])?, raw(keys[1])?, raw(keys[2])?];
        let health = RoutedSourceHealth {
            binding: &self.binding,
            context: self.context,
            failed: &self.failed,
        };
        consume(buffers, &health, source)
    }
    pub(in super::super) fn with_ephemeral_triplet_routed_source<'source, 'group, T>(
        &self,
        binding: &ModelBinding,
        source: &mut crate::model_binding::qwen4exp_input::MoeRoutedSourceScope<'source, 'group>,
        member: usize,
        slot: usize,
        cancel_observed: &std::cell::Cell<bool>,
        consume: impl FnOnce(
            [&DeviceBuffer<'ctx>; 3],
            &RoutedSourceHealth<'_, 'ctx>,
            &mut crate::model_binding::qwen4exp_input::MoeRoutedSourceScope<'source, 'group>,
        ) -> Result<T>,
    ) -> Result<T> {
        self.validate(binding, self.context)?;
        source.validate_binding(binding).map_err(binding_error)?;
        let keys = [
            source
                .descriptor(member, MoeMatrixRole::Gate)
                .map_err(binding_error)?,
            source
                .descriptor(member, MoeMatrixRole::Up)
                .map_err(binding_error)?,
            source
                .descriptor(member, MoeMatrixRole::Down)
                .map_err(binding_error)?,
        ];
        let health = RoutedSourceHealth {
            binding: &self.binding,
            context: self.context,
            failed: &self.failed,
        };
        let owner = self
            .ephemeral_routed
            .as_ref()
            .ok_or(Error::IdentityMismatch)?;
        let mut owner = owner
            .try_borrow_mut()
            .map_err(|_| Error::IdentityMismatch)?;
        owner.with_triplet(
            slot,
            binding,
            source,
            member,
            cancel_observed,
            |raw, actual_keys, source| {
                if actual_keys != keys {
                    return Err(Error::IdentityMismatch);
                }
                consume(raw, &health, source)
            },
        )
    }
    #[cfg(test)]
    pub(crate) fn test_routed_resident_queue_completions(&self) -> u64 {
        self.routed_resident
            .as_ref()
            .map_or(0, |owner| owner.completions.get())
    }
    #[cfg(test)]
    pub(crate) fn test_routed_output_reuse_completions(&self) -> u64 {
        self.routed_outputs
            .as_ref()
            .map_or(0, |owner| owner.completed_callbacks())
    }
    #[cfg(test)]
    pub(crate) fn test_ephemeral_routed_completions(&self) -> Result<u64> {
        let owner = self
            .ephemeral_routed
            .as_ref()
            .ok_or(Error::IdentityMismatch)?;
        Ok(owner
            .try_borrow()
            .map_err(|_| Error::IdentityMismatch)?
            .completed_loans())
    }
    pub(crate) fn uses_strata_adaptive_experts(&self) -> bool {
        self.adaptive.is_some()
    }
    pub(in crate::qwen_forward) fn cpu_miss_owner(
        &self,
        binding: &ModelBinding,
    ) -> Result<Rc<RefCell<super::super::cpu_expert_miss::CpuMissWorkspace>>> {
        self.validate(binding, self.context)?;
        if self.adaptive.is_none() {
            return Err(Error::IdentityMismatch);
        }
        self.cpu_miss
            .as_ref()
            .map(Rc::clone)
            .ok_or(Error::IdentityMismatch)
    }

    pub(crate) fn strata_adaptive_witness(
        &self,
        binding: &ModelBinding,
    ) -> Result<cache_strata_adaptive::AdaptiveWitness> {
        self.validate(binding, self.context)?;
        self.adaptive
            .as_ref()
            .ok_or(Error::IdentityMismatch)?
            .witness(binding)
    }
    pub(crate) fn observe_strata_adaptive_row(
        &mut self,
        binding: &ModelBinding,
        weights: &MoeExpertWeights,
    ) -> Result<()> {
        self.validate(binding, self.context)?;
        self.adaptive
            .as_mut()
            .ok_or(Error::IdentityMismatch)?
            .observe_row(binding, weights)
    }
    pub(crate) fn strata_adaptive_completed_window(
        &mut self,
        binding: &ModelBinding,
    ) -> Result<()> {
        self.validate(binding, self.context)?;
        let result = self
            .adaptive
            .as_mut()
            .ok_or(Error::IdentityMismatch)?
            .completed_window(binding);
        if self.context.is_poisoned() {
            self.failed.set(true);
        }
        result
    }
    pub(crate) fn poll_strata_adaptive(
        &mut self,
        binding: &ModelBinding,
        wait: bool,
    ) -> Result<()> {
        self.validate(binding, self.context)?;
        let result = self
            .adaptive
            .as_mut()
            .ok_or(Error::IdentityMismatch)?
            .poll(binding, wait);
        if result.is_err() {
            self.failed.set(true);
        }
        result
    }
    /// Genuine producer-owned selection lookup; false means CPU, never fill.
    pub(crate) fn strata_adaptive_resident(
        &self,
        binding: &ModelBinding,
        weights: &MoeExpertWeights,
        selection: MoeExpertSelection,
    ) -> Result<bool> {
        self.validate(binding, self.context)?;
        let key = binding
            .moe_weight_descriptor(weights, selection, MoeMatrixRole::Gate)
            .map_err(binding_error)?;
        Ok(self
            .adaptive
            .as_ref()
            .ok_or(Error::IdentityMismatch)?
            .matrix(binding, key)?
            .is_some())
    }
}
