//! LRU bookkeeping of the main tier (prepare, commit, eviction key, removal) and the lending of whole shared weights:
//! the native prefill resources and `with_native_shared_weights`. Shared weights are filled without evicting one
//! another and stay protected while lent.

use super::{
    Context, DeviceBuffer, EncodedWeight, Entry, Error, HashMap, LruIndex, ModelBinding, MoeExpertSelection,
    MoeExpertWeights, MoeMatrixRole, MoeWeightCache, MoeWeightDescriptor, PreparedUpdates, Result,
    SharedWeightsRequest, binding_error, oldest_weight,
};

pub(super) mod shared_keys;
use shared_keys::{raw_shared_buffers, shared_descriptors};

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
        let (spill, count) = self.spill_updates(index, updates)?;
        if count == 0 {
            return Ok(None);
        }
        index.prepare_updates(&spill[..count]).map(Some)
    }
    fn spill_updates(
        &self,
        index: &LruIndex,
        updates: &[(MoeWeightDescriptor, u64)],
    ) -> Result<([(MoeWeightDescriptor, u64); 3], usize)> {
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
        Ok((spill, count))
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
                    self.lru_witness.set((lookups, updates.saturating_add(count), removals));
                }
                #[cfg(not(test))]
                let _ = count;
                Ok(())
            }
            _ => Err(Error::IdentityMismatch),
        }
    }
    fn lru_eviction_key(&self, index: &LruIndex, protected: &[MoeWeightDescriptor]) -> Result<MoeWeightDescriptor> {
        if index.len() != self.spill_len()? {
            return Err(Error::IdentityMismatch);
        }
        let key = index.oldest(protected)?.ok_or(Error::InputAllocation)?;
        if self.is_pinned(key) || index.entry_age(key)? != self.main.get(&key).map(|entry| entry.age) {
            return Err(Error::IdentityMismatch);
        }
        #[cfg(test)]
        {
            let (lookups, updates, removals) = self.lru_witness.get();
            self.lru_witness.set((lookups.saturating_add(1), updates, removals));
        }
        Ok(key)
    }
    pub(in super::super) fn eviction_key(&self, protected: &[MoeWeightDescriptor]) -> Result<MoeWeightDescriptor> {
        if let Some(index) = &self.lru {
            return self.lru_eviction_key(index, protected);
        }
        oldest_weight(
            self.main
                .iter()
                .filter(|(key, _)| !protected.contains(key) && !self.is_pinned(**key))
                .map(|(key, entry)| (*key, entry.age)),
        )
        .ok_or(Error::InputAllocation)
    }
    pub(in super::super) fn remove_lru_entry(&mut self, key: MoeWeightDescriptor) -> Result<()> {
        if self.is_pinned(key) {
            return Err(Error::IdentityMismatch);
        }
        let spill_len = self.spill_len()?;
        if let Some(index) = &mut self.lru {
            if index.len() != spill_len || index.entry_age(key)? != self.main.get(&key).map(|entry| entry.age) {
                return Err(Error::IdentityMismatch);
            }
            index.remove(key)?;
            #[cfg(test)]
            {
                let (lookups, updates, removals) = self.lru_witness.get();
                self.lru_witness.set((lookups, updates, removals.saturating_add(1)));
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
    /// Resolves the shared descriptors of `layer`, fills them without evicting one another and re-admits the real
    /// transient peak while every lent owner stays protected.
    #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    fn admit_native_shared(
        &mut self,
        binding: &ModelBinding,
        context: &Context<'_>,
        layer: super::super::super::contract::LayerId,
        transient: usize,
    ) -> Result<[MoeWeightDescriptor; 4]> {
        self.validate(binding, context)?;
        let weights =
            binding.moe_expert_weights(layer.get(), std::array::from_fn(|slot| slot as u32)).map_err(binding_error)?;
        if !weights.matches(&binding.identity(), layer.get()) {
            return Err(Error::IdentityMismatch);
        }
        let keys = shared_descriptors(binding, &weights)?;
        if keys.iter().any(|key| key.layer != layer.get()) {
            return Err(Error::IdentityMismatch);
        }
        self.fill_shared_weights(binding, &weights, &keys)?;
        // Filling these four weights may consume an earlier physical snapshot.
        // Re-admit the real transient peak while protecting every lent owner.
        self.room_protected(transient, &keys)?;
        self.validate(binding, context)?;
        Ok(keys)
    }
    /// Genuine binding-resolved whole immutable shared weights, held through
    /// the closed native producer. Descriptors never authenticate arbitrary bytes.
    #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    pub(in super::super::super) fn with_native_shared_weights<T>(
        &mut self,
        binding: &ModelBinding,
        context: &Context<'_>,
        request: SharedWeightsRequest,
        execute: impl FnOnce(
            &'ctx Context<'ctx>,
            super::super::super::moe_prefill_batch::SharedWeights<'_, 'ctx>,
            &mut super::super::super::moe_prefill_batch::MoePrefillResources<'ctx>,
        ) -> Result<T>,
    ) -> Result<T> {
        let keys = self.admit_native_shared(binding, context, request.layer, request.transient_bytes)?;
        let buffers = raw_shared_buffers(&self.main, &keys)?;
        let mut owner = self.native_prefill_resources(binding, context)?;
        let result = execute(
            self.context,
            super::super::super::moe_prefill_batch::SharedWeights { keys: &keys, buffers },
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
