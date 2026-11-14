//! Constructors that add the target shared tail and the bounded LRU index to the MoE cache, plus the small
//! accessors the profile and adaptive builders use (pinned test, spill length, main reservation, request note).

use super::{
    Context, Error, LruIndex, ModelBinding, MoeWeightCache, MoeWeightDescriptor, Rc, RefCell, Result,
    RoutedFiniteOwner, RoutedWorkspaceOwner,
};

impl<'ctx> MoeWeightCache<'ctx> {
    /// Explicit candidate-only target tail. The fixed owner is admitted while
    /// main LRU is still empty; all default/Native/draft factories stay exact.
    #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    pub(crate) fn new_native_integer_iq3_mmq_retained_mtp_kv_shared_tail(
        binding: &ModelBinding,
        context: &'ctx Context<'ctx>,
    ) -> Result<Self> {
        Self::new_native_integer_iq3_mmq_retained_mtp_kv_shared_tail_with_prompt(binding, context, false)
    }
    #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    pub(in super::super) fn new_native_integer_iq3_mmq_retained_mtp_kv_shared_tail_with_prompt(
        binding: &ModelBinding,
        context: &'ctx Context<'ctx>,
        original_prompt: bool,
    ) -> Result<Self> {
        let mut cache =
            Self::new_native_integer_iq3_mmq_retained_mtp_kv_with_prompt(binding, context, original_prompt)?;
        let operation = cache.admit_shared_tail(binding, context);
        if let Err(primary) = operation {
            let _ = cache.close();
            return Err(primary);
        }
        Ok(cache)
    }
    #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    fn admit_shared_tail(&mut self, binding: &ModelBinding, context: &'ctx Context<'ctx>) -> Result<()> {
        self.reserve_mmq_transient(binding, context, super::super::super::shared_expert_workspace::ALLOCATED_BYTES)?;
        self.reserve_mmq_transient(
            binding,
            context,
            super::super::super::moe_prefill_batch::MOE_PREFILL_PERSISTENT_BYTES,
        )?;
        let native = super::super::super::moe_prefill_batch::MoePrefillResources::new(
            context,
            super::super::super::moe_prefill_batch::MoeBf16Profile::HighOnly,
        )?;
        if native.allocated_bytes() != super::super::super::moe_prefill_batch::MOE_PREFILL_PERSISTENT_BYTES {
            let _ = native.close();
            return Err(Error::InvalidDimension);
        }
        self.native_prefill = Some(RefCell::new(native));
        self.target_shared = Some(super::super::super::shared_expert_workspace::TargetSharedWorkspace::new(
            binding.identity(),
            Rc::clone(&self.mmq_owner),
            context,
        )?);
        self.validate(binding, context)
    }
    /// Only this private changed-model candidate creates bounded host index
    /// metadata. Every prior constructor retains its original unindexed policy.
    #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    pub(crate) fn new_native_integer_iq3_mmq_retained_mtp_kv_shared_tail_lru(
        binding: &ModelBinding,
        context: &'ctx Context<'ctx>,
    ) -> Result<Self> {
        Self::new_native_integer_iq3_mmq_retained_mtp_kv_shared_tail_lru_with_prompt(binding, context, false)
    }
    #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    pub(in super::super) fn new_native_integer_iq3_mmq_retained_mtp_kv_shared_tail_lru_with_prompt(
        binding: &ModelBinding,
        context: &'ctx Context<'ctx>,
        original_prompt: bool,
    ) -> Result<Self> {
        let index = LruIndex::new()?;
        let mut cache = Self::new_native_integer_iq3_mmq_retained_mtp_kv_shared_tail_with_prompt(
            binding,
            context,
            original_prompt,
        )?;
        if !cache.main.is_empty() || cache.main_bytes != 0 {
            let _ = cache.close();
            return Err(Error::IdentityMismatch);
        }
        let operation = cache.admit_lru_owners(binding, context);
        if let Err(primary) = operation {
            let _ = cache.close();
            return Err(primary);
        }
        cache.lru = Some(index);
        Ok(cache)
    }
    #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    fn admit_lru_owners(&mut self, binding: &ModelBinding, context: &'ctx Context<'ctx>) -> Result<()> {
        // Fixed status and helper module precede indexed/pinned lazy weights.
        // The existing physical and typed 128 MiB reserve remains separate.
        self.reserve_mmq_transient(binding, context, 4)?;
        self.routed_finite = Some(Rc::new(RoutedFiniteOwner::new(context)?));
        // Actual table/DownQ8/status capacity is separate from the reserve.
        // Construct and observe module residency while main weights are empty.
        self.reserve_mmq_transient(binding, context, 46_596)?;
        self.routed_workspace = Some(Rc::new(RoutedWorkspaceOwner::new(context)?));
        self.room(0)?;
        self.validate(binding, context)
    }
    #[cfg(test)]
    pub(crate) fn test_lru_witness(&self) -> (u64, u64, u64) {
        self.lru_witness.get()
    }
    #[cfg(test)]
    pub(crate) fn test_lru_metadata_bytes(&self) -> Result<usize> {
        self.lru.as_ref().ok_or(Error::IdentityMismatch)?.metadata_bytes()
    }
    #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    pub(crate) fn profile_preload_upload_bytes(&self) -> u64 {
        self.pinned.as_ref().map_or(0, |pool| pool.preload_upload_bytes)
    }
    pub(in super::super::super) fn uses_direct_native_down_packets(&self) -> bool {
        #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
        return (self.pinned.is_some() || self.adaptive.is_some()) && self.requires_iq3_mmq_admission();
        #[cfg(not(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64")))]
        false
    }
    pub(in super::super::super) fn routed_finite_owner(
        &self,
        binding: &ModelBinding,
        context: &Context<'_>,
    ) -> Result<Rc<RoutedFiniteOwner<'ctx>>> {
        self.validate(binding, context)?;
        if !self.uses_direct_native_down_packets() {
            return Err(Error::IdentityMismatch);
        }
        self.routed_finite.as_ref().map(Rc::clone).ok_or(Error::IdentityMismatch)
    }
    pub(in super::super::super) fn routed_workspace_owner(
        &self,
        binding: &ModelBinding,
        context: &Context<'_>,
    ) -> Result<Rc<RoutedWorkspaceOwner<'ctx>>> {
        self.validate(binding, context)?;
        if !self.uses_direct_native_down_packets() {
            return Err(Error::IdentityMismatch);
        }
        self.routed_workspace.as_ref().map(Rc::clone).ok_or(Error::IdentityMismatch)
    }
    pub(in super::super) fn is_pinned(&self, key: MoeWeightDescriptor) -> bool {
        if self.window_pinned(&key) {
            return true;
        }
        #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
        if self.adaptive_shared.as_ref().is_some_and(|pool| pool.contains(key)) {
            return true;
        }
        #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
        return self.pinned.as_ref().is_some_and(|pool| {
            pool.shared.as_ref().is_some_and(|shared| shared.contains(key))
                || (!self.learned_main && pool.plan.contains(key.layer, key.expert, key.role))
        });
        #[cfg(not(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64")))]
        {
            let _ = key;
            false
        }
    }
    pub(in super::super) fn spill_len(&self) -> Result<usize> {
        #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
        if let Some(pool) = &self.pinned {
            return self
                .main
                .len()
                .checked_sub(if self.learned_main { 0 } else { pool.loaded_matrices })
                .and_then(|n| n.checked_sub(pool.shared.as_ref().map_or(0, |shared| shared.descriptor_count())))
                .ok_or(Error::IdentityMismatch);
        }
        #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
        if let Some(shared) = &self.adaptive_shared {
            return self.main.len().checked_sub(shared.descriptor_count()).ok_or(Error::IdentityMismatch);
        }
        Ok(self.main.len())
    }
    pub(in super::super) fn note_profile_request(&mut self, key: MoeWeightDescriptor, hit: bool) {
        #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
        if let Some(pool) = &mut self.pinned {
            let counter = if (!self.learned_main && pool.plan.contains(key.layer, key.expert, key.role))
                || pool.shared.as_ref().is_some_and(|shared| shared.contains(key))
            {
                &mut pool.pinned_hits
            } else if hit {
                &mut pool.spill_hits
            } else {
                &mut pool.spill_misses
            };
            *counter = counter.saturating_add(1);
        }
        #[cfg(not(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64")))]
        {
            let _ = (key, hit);
        }
    }
    pub(in super::super) fn reserve_main(&mut self, additional: usize) -> Result<()> {
        #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
        if let Some(pool) = &self.pinned {
            if self
                .main
                .len()
                .checked_add(additional)
                .is_none_or(|n| n > pool.main_slot_limit || n > self.main.capacity())
            {
                return Err(Error::InputAllocation);
            }
            // Current growth-left already covers this batch: do not reserve or
            // rehash pinned-policy metadata after deletion/tombstone churn.
            return Ok(());
        }
        self.main.try_reserve(additional).map_err(|_| Error::InputAllocation)
    }
}
