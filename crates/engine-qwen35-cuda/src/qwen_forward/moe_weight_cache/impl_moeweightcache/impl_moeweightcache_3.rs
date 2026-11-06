//! Moved out of the parent module by STRA-338: impl MoeWeightCache (3).

#[allow(unused_imports)]
use super::*;


impl<'ctx> MoeWeightCache<'ctx> {
    pub(in super::super) fn prepare_lru_updates(
        &self,
        updates: &[(MoeWeightDescriptor, u64)],
    ) -> Result<Option<PreparedUpdates>> {
        let Some(index) = &self.lru else {
            return Ok(None);
        };
        if index.len() != self.spill_len()? {
            return Err(Error::IdentityMismatch);
        }
        if !(1..=3).contains(&updates.len()) {
            return Err(Error::InvalidDimension);
        }
        let mut spill = [(updates[0].0, 0u64); 3];
        let mut count = 0;
        for &(key, age) in updates {
            if self.is_pinned(key) {
                if !self.main.contains_key(&key) {
                    return Err(Error::IdentityMismatch);
                }
                continue;
            }
            spill[count] = (key, age);
            count += 1;
            if index.entry_age(key)? != self.main.get(&key).map(|entry| entry.age) {
                return Err(Error::IdentityMismatch);
            }
        }
        if count == 0 {
            return Ok(None);
        }
        index.prepare_updates(&spill[..count]).map(Some)
    }
    pub(in super::super) fn pinned_updates_allowed(&self) -> bool {
        #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
        return self.pinned.is_some() || self.adaptive_shared.is_some();
        #[cfg(not(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64")))]
        false
    }
    pub(in super::super) fn commit_lru_updates(&mut self, updates: Option<PreparedUpdates>, count: u64) -> Result<()> {
        let pinned_updates_allowed = self.pinned_updates_allowed();
        match (self.lru.as_mut(), updates) {
            (None, None) => Ok(()),
            (Some(_), None) if pinned_updates_allowed => Ok(()),
            (Some(index), Some(updates)) => {
                index.commit_updates(updates)?;
                #[cfg(test)]
                {
                    let (lookups, updates, removals) = self.lru_witness.get();
                    self.lru_witness
                        .set((lookups, updates.saturating_add(count), removals));
                }
                #[cfg(not(test))]
                let _ = count;
                Ok(())
            }
            _ => Err(Error::IdentityMismatch),
        }
    }
    pub(in super::super) fn eviction_key(&self, protected: &[MoeWeightDescriptor]) -> Result<MoeWeightDescriptor> {
        let key = if let Some(index) = &self.lru {
            if index.len() != self.spill_len()? {
                return Err(Error::IdentityMismatch);
            }
            let key = index.oldest(protected)?.ok_or(Error::InputAllocation)?;
            if self.is_pinned(key)
                || index.entry_age(key)? != self.main.get(&key).map(|entry| entry.age)
            {
                return Err(Error::IdentityMismatch);
            }
            #[cfg(test)]
            {
                let (lookups, updates, removals) = self.lru_witness.get();
                self.lru_witness
                    .set((lookups.saturating_add(1), updates, removals));
            }
            key
        } else {
            oldest_weight(
                self.main
                    .iter()
                    .filter(|(key, _)| !protected.contains(key) && !self.is_pinned(**key))
                    .map(|(key, entry)| (*key, entry.age)),
            )
            .ok_or(Error::InputAllocation)?
        };
        Ok(key)
    }
    pub(in super::super) fn remove_lru_entry(&mut self, key: MoeWeightDescriptor) -> Result<()> {
        if self.is_pinned(key) {
            return Err(Error::IdentityMismatch);
        }
        let spill_len = self.spill_len()?;
        if let Some(index) = &mut self.lru {
            if index.len() != spill_len
                || index.entry_age(key)? != self.main.get(&key).map(|entry| entry.age)
            {
                return Err(Error::IdentityMismatch);
            }
            index.remove(key)?;
            #[cfg(test)]
            {
                let (lookups, updates, removals) = self.lru_witness.get();
                self.lru_witness
                    .set((lookups, updates, removals.saturating_add(1)));
            }
        }
        Ok(())
    }
    #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    pub(in super::super::super) fn native_prefill_resources(
        &self,
        binding: &ModelBinding,
        context: &Context<'_>,
    ) -> Result<std::cell::RefMut<'_, super::super::super::moe_prefill_batch::MoePrefillResources<'ctx>>> {
        self.validate(binding, context)?;
        let owner = self
            .native_prefill
            .as_ref()
            .ok_or(Error::IdentityMismatch)?
            .try_borrow_mut()
            .map_err(|_| Error::IdentityMismatch)?;
        owner.validate_context(context)?;
        Ok(owner)
    }
    /// Genuine binding-resolved whole immutable shared weights, held through
    /// the closed native producer. Descriptors never authenticate arbitrary bytes.
    #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    pub(in super::super::super) fn with_native_shared_weights<T>(
        &mut self,
        binding: &ModelBinding,
        context: &Context<'_>,
        layer: super::super::super::contract::LayerId,
        transient: usize,
        execute: impl FnOnce(
            &'ctx Context<'ctx>,
            super::super::super::moe_prefill_batch::SharedWeights<'_, 'ctx>,
            &mut super::super::super::moe_prefill_batch::MoePrefillResources<'ctx>,
        ) -> Result<T>,
    ) -> Result<T> {
        self.validate(binding, context)?;
        let weights = binding
            .moe_expert_weights(layer.get(), std::array::from_fn(|slot| slot as u32))
            .map_err(binding_error)?;
        if !weights.matches(&binding.identity(), layer.get()) {
            return Err(Error::IdentityMismatch);
        }
        let roles = [MoeMatrixRole::Gate, MoeMatrixRole::Up, MoeMatrixRole::Down];
        let keys = [
            binding
                .moe_weight_descriptor(&weights, MoeExpertSelection::Shared, roles[0])
                .map_err(binding_error)?,
            binding
                .moe_weight_descriptor(&weights, MoeExpertSelection::Shared, roles[1])
                .map_err(binding_error)?,
            binding
                .moe_weight_descriptor(&weights, MoeExpertSelection::Shared, roles[2])
                .map_err(binding_error)?,
            binding
                .moe_shared_scalar_descriptor(&weights)
                .map_err(binding_error)?,
        ];
        super::super::super::shared_expert_workspace::validate_descriptors(&keys)?;
        if keys.iter().any(|key| key.layer != layer.get()) {
            return Err(Error::IdentityMismatch);
        }
        for (index, key) in keys.iter().enumerate() {
            let _ = self.main_entry_protected(*key, &keys, || {
                if index == 3 {
                    binding.moe_shared_scalar(&weights).map_err(binding_error)
                } else {
                    Ok(binding
                        .moe_expert_block(
                            &weights,
                            MoeExpertSelection::Shared,
                            roles[index],
                            0,
                            key.rows,
                        )
                        .map_err(binding_error)?
                        .into_bytes())
                }
            })?;
        }
        // Filling these four weights may consume an earlier physical snapshot.
        // Re-admit the real transient peak while protecting every lent owner.
        self.room_protected(transient, &keys)?;
        self.validate(binding, context)?;
        let raw = |index: usize| -> Result<&DeviceBuffer<'ctx>> {
            let entry = self.main.get(&keys[index]).ok_or(Error::IdentityMismatch)?;
            if entry.charged_bytes != keys[index].bytes {
                return Err(Error::IdentityMismatch);
            }
            match &entry.weight {
                EncodedWeight::Raw(buffer) => Ok(buffer),
                EncodedWeight::Dual(_, _) => Err(Error::IdentityMismatch),
            }
        };
        let buffers = [raw(0)?, raw(1)?, raw(2)?, raw(3)?];
        let mut owner = self.native_prefill_resources(binding, context)?;
        let result = execute(
            self.context,
            super::super::super::moe_prefill_batch::SharedWeights {
                keys: &keys,
                buffers,
            },
            &mut owner,
        );
        if self.context.is_poisoned() || matches!(result, Err(Error::CudaExecution)) {
            self.failed.set(true);
        }
        result
    }
    pub(in super::super::super) fn has_target_shared_tail(&self) -> bool {
        self.target_shared.is_some()
    }
    #[cfg(test)]
    pub(crate) fn test_shared_tail_witness(&self) -> u64 {
        self.shared_tail_witness.get()
    }
}
