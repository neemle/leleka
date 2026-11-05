//! Moved out of the parent module by STRA-338: impl MoeWeightCache.

#[allow(unused_imports)]
use super::*;

impl<'ctx> MoeWeightCache<'ctx> {
    /// Source-only experimental candidate: preserve a reusable 1 GiB spill floor.
    /// Root must bind this policy in fixture/serving identity before selection.
    #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    pub(crate) fn new_native_integer_iq3_mmq_retained_mtp_kv_shared_tail_profile_mtp_input_spill_floor(
        binding: &ModelBinding,
        context: &'ctx Context<'ctx>,
        bytes: &[u8],
    ) -> Result<Self> {
        Self::profile_with_mtp_input_and_spill_floor(binding, context, bytes, true, 1usize << 30)
    }
    pub(in super::super) fn note_transport_failure(&self) {
        self.failed.set(true);
    }
    pub(crate) fn new(binding: &ModelBinding, context: &'ctx Context<'ctx>) -> Result<Self> {
        Self::new_with_mtp_experts(binding, context, true)
    }
    /// Bytes `new` charges against the budget for the pinned MTP pack: the dense roles always, the 675 MiB expert bank only when it is uploaded.
    pub(in crate::qwen_forward) const fn mtp_pack_charge(mtp_experts: bool) -> usize {
        (if mtp_experts { MTP_PACK_EXPERT_BANK_BYTES } else { 0 }) + MTP_DENSE_LIMIT
    }
    /// `mtp_experts == false` leaves the pinned pack's EXPERT BANK (707,788,800 bytes, the draft layer's routed experts) out of VRAM. The serve stack
    /// passes false when it loads the draft layer from an RT directory (`--mtp-rt-dir`, the product path): that path streams its own copy of the
    /// experts (`original_mtp_rt_bank`) and never reads this one, so keeping both held 675 MiB of VRAM (and the host copy during the upload) for nothing.
    /// The pack's dense roles are still uploaded: the draft-KV recording of the prompt path reads them through `mtp_matrix`.
    pub(crate) fn new_with_mtp_experts(binding: &ModelBinding, context: &'ctx Context<'ctx>, mtp_experts: bool) -> Result<Self> {
        let mut cache = Self {
            context,
            binding: binding.identity(),
            main: HashMap::new(),
            main_bytes: 0,
            lru: None,
            #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
            pinned: None,
            #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
            learned_main: false,
            #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
            learned_metadata_bytes: 0,
            #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
            adaptive: None,
            #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
            cpu_miss: None,
            #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
            routed_outputs: None,
            #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
            ephemeral_routed: None,
            #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
            adaptive_shared: None,
            age: 0,
            failed: Cell::new(false),
            bank: None,
            dense: Vec::new(),
            counters: WeightCacheCounters::default(),
            mtp_hits: Cell::new(0),
            mmq_workspace: None,
            mmq_policy: MmqRoutingPolicy::Existing,
            original_prompt_mmq: false,
            mmq_owner: Rc::new(()),
            mtp_kv: RefCell::new(None),
            mtp_experts: RefCell::new(None),
            target_shared: None,
            #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
            native_prefill: None,
            #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
            original_prompt_device: None,
            #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
            original_expert_bank: None,
            #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
            original_copy_schedule: None,
            #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
            original_prompt_metadata_bytes: 0,
            #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
            original_finite_experts: [0; 48 * 512 / 64],
            #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
            original_span_cache: (0, Vec::new()),
            #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
            prompt_routing: None,
            routed_finite: None,
            routed_workspace: None,
            routed_resident: None,
            mtp_input_workspace: None,
            #[cfg(test)]
            mtp_input_completions: Cell::new(0),
            #[cfg(test)]
            shared_tail_witness: Cell::new(0),
            #[cfg(test)]
            lru_witness: Cell::new((0, 0, 0)),
            #[cfg(test)]
            mmq_dispatch_witness: Cell::new((0, 0, 0)),
            #[cfg(test)]
            mmq_triplet_witness: Cell::new((0, 0, 0)),
        };
        cache.room(0)?;
        if binding.has_mtp() {
            let pack = binding.mtp_weights().map_err(binding_error)?;
            cache.room(Self::mtp_pack_charge(mtp_experts))?;
            if mtp_experts {
                let data = pack.expert_bank(binding).map_err(binding_error)?;
                let bank = cache.upload(&data)?;
                cache.bank = Some(Rc::new(bank));
                drop(data);
                cache.counters.misses = cache.counters.misses.saturating_add(1);
            }
            let mut total = 0usize;
            for role in pack.dense_roles(binding).map_err(binding_error)? {
                let rows = pack.dense_complete(binding, role).map_err(binding_error)?;
                total = total
                    .checked_add(rows.bytes().len())
                    .ok_or(Error::Overflow)?;
                if total > MTP_DENSE_LIMIT {
                    return Err(Error::InvalidDimension);
                }
                let f32 = if rows.kind() == MtpKind::F32 {
                    let mut values = Vec::new();
                    values
                        .try_reserve_exact(rows.bytes().len() / 4)
                        .map_err(|_| Error::InputAllocation)?;
                    for word in rows.bytes().as_chunks::<4>().0 {
                        values.push(f32::from_le_bytes(*word));
                    }
                    Some(values.into_boxed_slice())
                } else {
                    None
                };
                let buffer = cache.upload(rows.bytes())?;
                cache
                    .dense
                    .try_reserve(1)
                    .map_err(|_| Error::InputAllocation)?;
                cache.counters.misses = cache.counters.misses.saturating_add(1);
                cache.dense.push(Dense {
                    role,
                    kind: rows.kind(),
                    rows: rows.rows(),
                    columns: rows.columns(),
                    buffer:Rc::new(buffer),
                    f32,
                });
            }
        }
        Ok(cache)
    }
    /// Explicit private experiment only. Allocate/charge the persistent
    /// workspace before MTP-bank upload or any lazy main-LRU fill. Normal new()
    /// creates no workspace and keeps the unchanged native T1 path.
    pub(crate) fn new_mmq(binding: &ModelBinding, context: &'ctx Context<'ctx>) -> Result<Self> {
        let workspace = context.mmq_workspace().map_err(driver_error)?;
        Self::assemble_mmq(binding, context, workspace)
    }
    /// Explicit private native-certified activation experiment. The immutable
    /// workspace policy applies to GU and Down; normal new()/new_mmq() retain
    /// their existing native/original-D4 policy, respectively.
    pub(crate) fn new_native_mmq(
        binding: &ModelBinding,
        context: &'ctx Context<'ctx>,
    ) -> Result<Self> {
        let workspace = context.native_mmq_workspace().map_err(driver_error)?;
        Self::assemble_mmq(binding, context, workspace)
    }
    /// Private source-only candidate: raw integer MMA is admitted only for
    /// legal routed GU18. All persistent scratch (including 13,107,200 bytes
    /// of integer dots) is charged before MTP upload and main-cache growth.
    pub(crate) fn new_native_integer_iq3_mmq(
        binding: &ModelBinding,
        context: &'ctx Context<'ctx>,
    ) -> Result<Self> {
        Self::new_native_integer_iq3_mmq_with_prompt(binding, context, false)
    }
    pub(super) fn new_native_integer_iq3_mmq_with_prompt(
        binding: &ModelBinding,
        context: &'ctx Context<'ctx>,
        original_prompt: bool,
    ) -> Result<Self> {
        let workspace = if original_prompt {
            context.native_integer_iq3_mmq_original_formats_workspace()
        } else {
            context.native_integer_iq3_mmq_workspace()
        }.map_err(driver_error)?;
        let mut cache = Self::assemble_mmq(binding, context, workspace)?;
        cache.mmq_policy = MmqRoutingPolicy::NativeIntegerIq3;
        cache.original_prompt_mmq = original_prompt;
        if binding.has_mtp() {
            let result = (|| {
                let charge = super::super::mtp_experts::fixed_workspace::ALLOCATED_BYTES;
                cache.reserve_mmq_transient(
                    binding,
                    context,
                    charge.checked_add(512 * 1024).ok_or(Error::Overflow)?,
                )?;
                let fixed = super::super::mtp_experts::fixed_workspace::MtpExpertWorkspace::new(
                    binding.identity(),
                    Rc::clone(&cache.mmq_owner),
                    context,
                )?;
                *cache.mtp_experts.get_mut() = Some(fixed);
                Ok(())
            })();
            if let Err(primary) = result {
                let _ = cache.close();
                return Err(primary);
            }
        }
        Ok(cache)
    }
    /// Existing explicit NativeDown outer256 retained-GR mode only. All old
    /// constructors keep the original full-window MTP transport.
    pub(crate) fn new_native_integer_iq3_mmq_retained_mtp_kv(
        binding: &ModelBinding,
        context: &'ctx Context<'ctx>,
    ) -> Result<Self> {
        Self::new_native_integer_iq3_mmq_retained_mtp_kv_with_prompt(binding, context, false)
    }
    pub(super) fn new_native_integer_iq3_mmq_retained_mtp_kv_with_prompt(
        binding: &ModelBinding,
        context: &'ctx Context<'ctx>,
        original_prompt: bool,
    ) -> Result<Self> {
        if !binding.has_mtp() {
            return Err(Error::IdentityMismatch);
        }
        if !room_fits(
            context.allocated_bytes(),
            context.budget_bytes(),
            0,
            128 * 1024 * 1024,
        ) {
            return Err(Error::InputAllocation);
        }
        let ring = context.mtp_dense_kv_ring().map_err(driver_error)?;
        let cache = match Self::new_native_integer_iq3_mmq_with_prompt(binding, context, original_prompt) {
            Ok(cache) => cache,
            Err(primary) => {
                let _ = ring.close();
                return Err(primary);
            }
        };
        let resident = MtpKvResident::new(
            binding.identity(),
            context,
            Rc::clone(&cache.mmq_owner),
            ring,
        )?;
        *cache.mtp_kv.borrow_mut() = Some(resident);
        Ok(cache)
    }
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
    pub(super) fn new_native_integer_iq3_mmq_retained_mtp_kv_shared_tail_with_prompt(
        binding: &ModelBinding,
        context: &'ctx Context<'ctx>,
        original_prompt: bool,
    ) -> Result<Self> {
        let mut cache = Self::new_native_integer_iq3_mmq_retained_mtp_kv_with_prompt(binding, context, original_prompt)?;
        let operation = (|| {
            cache.reserve_mmq_transient(
                binding,
                context,
                super::super::shared_expert_workspace::ALLOCATED_BYTES,
            )?;
            cache.reserve_mmq_transient(
                binding,
                context,
                super::super::moe_prefill_batch::MOE_PREFILL_PERSISTENT_BYTES,
            )?;
            let native = super::super::moe_prefill_batch::MoePrefillResources::new(
                context,
                super::super::moe_prefill_batch::MoeBf16Profile::HighOnly,
            )?;
            if native.allocated_bytes() != super::super::moe_prefill_batch::MOE_PREFILL_PERSISTENT_BYTES {
                let _ = native.close();
                return Err(Error::InvalidDimension);
            }
            cache.native_prefill = Some(RefCell::new(native));
            cache.target_shared = Some(super::super::shared_expert_workspace::TargetSharedWorkspace::new(
                binding.identity(),
                Rc::clone(&cache.mmq_owner),
                context,
            )?);
            cache.validate(binding, context)
        })();
        if let Err(primary) = operation {
            let _ = cache.close();
            return Err(primary);
        }
        Ok(cache)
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
    pub(super) fn new_native_integer_iq3_mmq_retained_mtp_kv_shared_tail_lru_with_prompt(
        binding: &ModelBinding,
        context: &'ctx Context<'ctx>,
        original_prompt: bool,
    ) -> Result<Self> {
        let index = LruIndex::new()?;
        let mut cache =
            Self::new_native_integer_iq3_mmq_retained_mtp_kv_shared_tail_with_prompt(binding, context, original_prompt)?;
        if !cache.main.is_empty() || cache.main_bytes != 0 {
            let _ = cache.close();
            return Err(Error::IdentityMismatch);
        }
        let operation = (|| {
            // Fixed status and helper module precede indexed/pinned lazy weights.
            // The existing physical and typed 128 MiB reserve remains separate.
            cache.reserve_mmq_transient(binding, context, 4)?;
            cache.routed_finite = Some(Rc::new(RoutedFiniteOwner::new(context)?));
            // Actual table/DownQ8/status capacity is separate from the reserve.
            // Construct and observe module residency while main weights are empty.
            cache.reserve_mmq_transient(binding, context, 46_596)?;
            cache.routed_workspace = Some(Rc::new(RoutedWorkspaceOwner::new(context)?));
            cache.room(0)?;
            cache.validate(binding, context)
        })();
        if let Err(primary) = operation {
            let _ = cache.close();
            return Err(primary);
        }
        cache.lru = Some(index);
        Ok(cache)
    }
    #[cfg(test)]
    pub(crate) fn test_lru_witness(&self) -> (u64, u64, u64) {
        self.lru_witness.get()
    }
    #[cfg(test)]
    pub(crate) fn test_lru_metadata_bytes(&self) -> Result<usize> {
        self.lru
            .as_ref()
            .ok_or(Error::IdentityMismatch)?
            .metadata_bytes()
    }
    #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    pub(crate) fn profile_preload_upload_bytes(&self) -> u64 {
        self.pinned
            .as_ref()
            .map_or(0, |pool| pool.preload_upload_bytes)
    }
    pub(in super::super) fn uses_direct_native_down_packets(&self) -> bool {
        #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
        return (self.pinned.is_some() || self.adaptive.is_some())
            && self.requires_iq3_mmq_admission();
        #[cfg(not(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64")))]
        false
    }
    pub(in super::super) fn routed_finite_owner(
        &self,
        binding: &ModelBinding,
        context: &Context<'_>,
    ) -> Result<Rc<RoutedFiniteOwner<'ctx>>> {
        self.validate(binding, context)?;
        if !self.uses_direct_native_down_packets() {
            return Err(Error::IdentityMismatch);
        }
        self.routed_finite
            .as_ref()
            .map(Rc::clone)
            .ok_or(Error::IdentityMismatch)
    }
    pub(in super::super) fn routed_workspace_owner(
        &self,
        binding: &ModelBinding,
        context: &Context<'_>,
    ) -> Result<Rc<RoutedWorkspaceOwner<'ctx>>> {
        self.validate(binding, context)?;
        if !self.uses_direct_native_down_packets() {
            return Err(Error::IdentityMismatch);
        }
        self.routed_workspace
            .as_ref()
            .map(Rc::clone)
            .ok_or(Error::IdentityMismatch)
    }
    pub(super) fn is_pinned(&self, key: MoeWeightDescriptor) -> bool {
        #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
        if self
            .adaptive_shared
            .as_ref()
            .is_some_and(|pool| pool.contains(key))
        {
            return true;
        }
        #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
        return self.pinned.as_ref().is_some_and(|pool| {
            pool.shared
                .as_ref()
                .is_some_and(|shared| shared.contains(key))
                || (!self.learned_main && pool.plan.contains(key.layer, key.expert, key.role))
        });
        #[cfg(not(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64")))]
        {
            let _ = key;
            false
        }
    }
    pub(super) fn spill_len(&self) -> Result<usize> {
        #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
        if let Some(pool) = &self.pinned {
            return self
                .main
                .len()
                .checked_sub(if self.learned_main {
                    0
                } else {
                    pool.loaded_matrices
                })
                .and_then(|n| {
                    n.checked_sub(
                        pool.shared
                            .as_ref()
                            .map_or(0, |shared| shared.descriptor_count()),
                    )
                })
                .ok_or(Error::IdentityMismatch);
        }
        #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
        if let Some(shared) = &self.adaptive_shared {
            return self
                .main
                .len()
                .checked_sub(shared.descriptor_count())
                .ok_or(Error::IdentityMismatch);
        }
        Ok(self.main.len())
    }
    pub(super) fn note_profile_request(&mut self, key: MoeWeightDescriptor, hit: bool) {
        #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
        if let Some(pool) = &mut self.pinned {
            let counter = if (!self.learned_main
                && pool.plan.contains(key.layer, key.expert, key.role))
                || pool
                    .shared
                    .as_ref()
                    .is_some_and(|shared| shared.contains(key))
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
    pub(super) fn reserve_main(&mut self, additional: usize) -> Result<()> {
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
        self.main
            .try_reserve(additional)
            .map_err(|_| Error::InputAllocation)
    }
    pub(super) fn prepare_lru_updates(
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
    pub(super) fn pinned_updates_allowed(&self) -> bool {
        #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
        return self.pinned.is_some() || self.adaptive_shared.is_some();
        #[cfg(not(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64")))]
        false
    }
    pub(super) fn commit_lru_updates(&mut self, updates: Option<PreparedUpdates>, count: u64) -> Result<()> {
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
    pub(super) fn eviction_key(&self, protected: &[MoeWeightDescriptor]) -> Result<MoeWeightDescriptor> {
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
    pub(super) fn remove_lru_entry(&mut self, key: MoeWeightDescriptor) -> Result<()> {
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
    pub(in super::super) fn native_prefill_resources(
        &self,
        binding: &ModelBinding,
        context: &Context<'_>,
    ) -> Result<std::cell::RefMut<'_, super::super::moe_prefill_batch::MoePrefillResources<'ctx>>> {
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
    pub(in super::super) fn with_native_shared_weights<T>(
        &mut self,
        binding: &ModelBinding,
        context: &Context<'_>,
        layer: super::super::contract::LayerId,
        transient: usize,
        execute: impl FnOnce(
            &'ctx Context<'ctx>,
            super::super::moe_prefill_batch::SharedWeights<'_, 'ctx>,
            &mut super::super::moe_prefill_batch::MoePrefillResources<'ctx>,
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
        super::super::shared_expert_workspace::validate_descriptors(&keys)?;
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
            super::super::moe_prefill_batch::SharedWeights {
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
    pub(in super::super) fn has_target_shared_tail(&self) -> bool {
        self.target_shared.is_some()
    }
    #[cfg(test)]
    pub(crate) fn test_shared_tail_witness(&self) -> u64 {
        self.shared_tail_witness.get()
    }
    /// Source-descriptor admission precedes all fills. Requested entries cannot
    /// evict one another; every actual weight remains immutably borrowed until
    /// the closed driver's completion/readback has consumed the result.
    #[allow(clippy::too_many_arguments)]
    pub(in super::super) fn compose_target_shared_tail(
        &mut self,
        binding: &ModelBinding,
        context: &Context<'_>,
        weights: &MoeExpertWeights,
        identity: super::super::contract::TokenLayer,
        activation: &DeviceBuffer<'_>,
        packed: &DeviceBuffer<'_>,
        route: &[f32; 10],
    ) -> Result<Box<[f32]>> {
        self.validate(binding, context)?;
        if !weights.matches(&binding.identity(), identity.layer().get()) {
            return Err(Error::IdentityMismatch);
        }
        let roles = [MoeMatrixRole::Gate, MoeMatrixRole::Up, MoeMatrixRole::Down];
        let keys = [
            binding
                .moe_weight_descriptor(weights, MoeExpertSelection::Shared, roles[0])
                .map_err(binding_error)?,
            binding
                .moe_weight_descriptor(weights, MoeExpertSelection::Shared, roles[1])
                .map_err(binding_error)?,
            binding
                .moe_weight_descriptor(weights, MoeExpertSelection::Shared, roles[2])
                .map_err(binding_error)?,
            binding
                .moe_shared_scalar_descriptor(weights)
                .map_err(binding_error)?,
        ];
        super::super::shared_expert_workspace::validate_descriptors(&keys)?;
        for (index, key) in keys.iter().enumerate() {
            let _ = self.main_entry_protected(*key, &keys, || {
                if index == 3 {
                    binding.moe_shared_scalar(weights).map_err(binding_error)
                } else {
                    Ok(binding
                        .moe_expert_block(
                            weights,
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
        self.validate(binding, context)?;
        let entries = &self.main;
        let raw = |index: usize| -> Result<&DeviceBuffer<'ctx>> {
            let entry = entries.get(&keys[index]).ok_or(Error::IdentityMismatch)?;
            if entry.charged_bytes != keys[index].bytes {
                return Err(Error::IdentityMismatch);
            }
            match &entry.weight {
                EncodedWeight::Raw(buffer) => Ok(buffer),
                EncodedWeight::Dual(_, _) => Err(Error::IdentityMismatch),
            }
        };
        let buffers = [raw(0)?, raw(1)?, raw(2)?, raw(3)?];
        let result = self
            .target_shared
            .as_mut()
            .ok_or(Error::IdentityMismatch)?
            .compose(
                binding,
                &self.mmq_owner,
                context,
                identity,
                &keys,
                buffers,
                activation,
                packed,
                route,
            );
        if context.is_poisoned() || matches!(result, Err(Error::CudaExecution)) {
            self.failed.set(true);
        }
        if result.is_ok() {
            #[cfg(test)]
            self.shared_tail_witness
                .set(self.shared_tail_witness.get().saturating_add(1));
        }
        result
    }
    #[allow(clippy::too_many_arguments)]
    pub(in super::super) fn compose_fixed_mtp_experts(
        &self,
        binding: &ModelBinding,
        context: &Context<'_>,
        frame: &super::super::mtp::MtpFrame,
        session: &super::super::session::QwenSession<'_>,
        bank: &DeviceBuffer<'_>,
        shared: [&DeviceBuffer<'_>; 4],
        mixed: &[f32],
        ids: [u32; 10],
        weights: [f32; 10],
        failed: Rc<Cell<bool>>,
    ) -> Result<Box<[f32]>> {
        self.validate(binding, context)?;
        frame.validate(binding, session)?;
        if !self.requires_iq3_mmq_admission() {
            return Err(Error::IdentityMismatch);
        }
        // Admit only these actual cache-owned immutable draft weight owners.
        // No second descriptor/source read or hit-counter mutation is needed.
        if self
            .bank
            .as_ref()
            .is_none_or(|actual| !std::ptr::eq(&**actual, bank))
        {
            return Err(Error::IdentityMismatch);
        }
        for (role, buffer) in [
            MtpRole::SharedGate,
            MtpRole::SharedUp,
            MtpRole::SharedDown,
            MtpRole::SharedScalar,
        ]
        .into_iter()
        .zip(shared)
        {
            let actual = self
                .dense
                .iter()
                .find(|entry| entry.role == role)
                .ok_or(Error::IdentityMismatch)?;
            if !std::ptr::eq(&*actual.buffer, buffer) {
                return Err(Error::IdentityMismatch);
            }
        }
        let mut slot = self
            .mtp_experts
            .try_borrow_mut()
            .map_err(|_| Error::IdentityMismatch)?;
        let result = slot.as_mut().ok_or(Error::IdentityMismatch)?.compose(
            binding,
            &self.mmq_owner,
            context,
            frame,
            session,
            bank,
            shared,
            mixed,
            ids,
            weights,
            Rc::clone(&failed),
        );
        if failed.get() || context.is_poisoned() || matches!(result, Err(Error::CudaExecution)) {
            self.failed.set(true);
        }
        result
    }
    pub(in super::super) fn has_mtp_kv_ring(&self) -> Result<bool> {
        let slot = self
            .mtp_kv
            .try_borrow()
            .map_err(|_| Error::IdentityMismatch)?;
        Ok(slot.is_some())
    }
    pub(in super::super) fn prepare_mtp_kv(
        &self,
        binding: &ModelBinding,
        context: &Context<'_>,
        next: &super::super::mtp::DenseKv,
        frame: &super::super::mtp::MtpFrame,
    ) -> Result<()> {
        self.validate(binding, context)?;
        let mut slot = self
            .mtp_kv
            .try_borrow_mut()
            .map_err(|_| Error::IdentityMismatch)?;
        let result = slot.as_mut().ok_or(Error::IdentityMismatch)?.prepare(
            binding,
            context,
            &self.mmq_owner,
            next,
            frame,
        );
        if context.is_poisoned() || matches!(result, Err(Error::CudaExecution)) {
            self.failed.set(true);
        }
        result
    }
    pub(in super::super) fn attend_mtp_kv(
        &self,
        binding: &ModelBinding,
        context: &Context<'_>,
        next: &super::super::mtp::DenseKv,
        frame: &super::super::mtp::MtpFrame,
        query: &DeviceBuffer<'_>,
        output: &mut DeviceBuffer<'_>,
    ) -> Result<()> {
        self.prepare_mtp_kv(binding, context, next, frame)?;
        let mut slot = self
            .mtp_kv
            .try_borrow_mut()
            .map_err(|_| Error::IdentityMismatch)?;
        let result = slot.as_mut().ok_or(Error::IdentityMismatch)?.attend(
            query,
            output,
            u32::try_from(frame.position().get()).map_err(|_| Error::Overflow)?,
        );
        if context.is_poisoned() || matches!(result, Err(Error::CudaExecution)) {
            self.failed.set(true);
        }
        result
    }
    pub(super) fn assemble_mmq(
        binding: &ModelBinding,
        context: &'ctx Context<'ctx>,
        workspace: MmqWorkspace<'ctx>,
    ) -> Result<Self> {
        Self::assemble_mmq_with_mtp_experts(binding, context, workspace, true)
    }
    pub(super) fn assemble_mmq_with_mtp_experts(
        binding: &ModelBinding,
        context: &'ctx Context<'ctx>,
        workspace: MmqWorkspace<'ctx>,
        mtp_experts: bool,
    ) -> Result<Self> {
        if !room_fits(context.allocated_bytes(), context.budget_bytes(), 0, 0) {
            let _ = workspace.close();
            return Err(Error::InputAllocation);
        }
        match Self::new_with_mtp_experts(binding, context, mtp_experts) {
            Ok(mut cache) => {
                cache.mmq_workspace = Some(workspace);
                Ok(cache)
            }
            Err(primary) => {
                let _ = workspace.close();
                Err(primary)
            }
        }
    }
    /// Cache-local observation of completed producers, never dispatch intent.
    #[cfg(test)]
    pub(in crate::qwen_forward) fn test_mmq_dispatch_witness(&self) -> (u64, u64, u64) {
        self.mmq_dispatch_witness.get()
    }
    #[cfg(test)]
    pub(in crate::qwen_forward) fn note_test_mmq_dispatch(&self, resident: bool, rows: usize) {
        let (layers, columns, fallback) = self.mmq_dispatch_witness.get();
        self.mmq_dispatch_witness.set(if resident {
            (layers + 1, columns + rows as u64 * 10, fallback)
        } else {
            (layers, columns, fallback + 1)
        });
    }
    /// Stable actor-owned context, admitted against the actual transaction's
    /// context pointer. Never extend a short session/closure reference.
    pub(in super::super) fn mmq_context(
        &self,
        binding: &ModelBinding,
        observed: &Context<'_>,
    ) -> Result<&'ctx Context<'ctx>> {
        self.validate(binding, observed)?;
        Ok(self.context)
    }
    pub(super) fn weight_layout(&self, key: MoeWeightDescriptor) -> Result<Option<(MmqFormat, usize)>> {
        if self.original_prompt_mmq { original_dual_layout(key) } else { dual_layout(key) }
    }
    pub(in super::super) fn has_original_prompt_mmq(&self) -> bool { self.original_prompt_mmq }
    /// Root's selected adaptive capacity factory calls this before any routed
    /// prefix/adaptive publication. Same actual workspace, no second experiment.
    #[cfg(all(any(target_os="linux",target_os="windows"),target_arch="x86_64"))]
    pub(crate) fn admit_original_expert_groups(&mut self,binding:&ModelBinding,
        context:&Context<'_>,capacity:u32)->Result<()> {
        self.validate(binding,context)?;
        if !self.original_prompt_mmq || !self.main.is_empty() || self.main_bytes!=0
            || self.adaptive.is_some() {return Err(Error::IdentityMismatch);}
        let workspace=self.mmq_workspace.as_mut().ok_or(Error::IdentityMismatch)?;
        workspace.enable_original_expert_groups(capacity).map_err(driver_error)?;
        self.room(0)?;
        self.validate(binding,context)
    }

    pub(in super::super) fn requires_iq3_mmq_admission(&self) -> bool {
        self.mmq_policy == MmqRoutingPolicy::NativeIntegerIq3
    }
    /// Called only after every phase row and existing kind admission has been
    /// checked. The new policy additionally verifies every actual descriptor
    /// before activation quantization, cache fill, or a GU kernel can run.
    pub(in super::super) fn admit_mmq_chunk(
        &self,
        binding: &ModelBinding,
        context: &Context<'_>,
        rows: usize,
        triplets: &[[MoeWeightDescriptor; 3]],
        original_prompt: bool,
    ) -> Result<Option<MmqChunkAdmission>> {
        self.validate(binding, context)?;
        if !(if original_prompt { 1..=64 } else { 2..=64 }).contains(&rows)
            || self.mmq_workspace.is_none() || (original_prompt && !self.original_prompt_mmq) {
            return Err(Error::IdentityMismatch);
        }
        #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
        if self.adaptive.is_some() && !original_prompt {
            return Ok(None);
        }
        if original_prompt || self.requires_iq3_mmq_admission() {
            if triplets.len() != rows.checked_mul(10).ok_or(Error::Overflow)? {
                return Err(Error::InvalidDimension);
            }
            for keys in triplets {
                if !(if original_prompt { original_mmq_triplet(keys)? } else { integer_iq3_triplet(keys)? }) {
                    return Ok(None);
                }
            }
        }
        Ok(Some(MmqChunkAdmission {
            owner: Rc::clone(&self.mmq_owner),
            policy: self.mmq_policy,
            original_prompt,
        }))
    }
    pub(in super::super) fn with_mmq_workspace<T>(
        &mut self,
        binding: &ModelBinding,
        context: &Context<'_>,
        admission: &MmqChunkAdmission,
        execute: impl FnOnce(&mut Self, &mut MmqWorkspace<'ctx>) -> Result<T>,
    ) -> Result<T> {
        self.validate(binding, context)?;
        if !Rc::ptr_eq(&self.mmq_owner, &admission.owner) || admission.policy != self.mmq_policy
            || (admission.original_prompt && !self.original_prompt_mmq) {
            return Err(Error::IdentityMismatch);
        }
        let mut workspace = self.mmq_workspace.take().ok_or(Error::IdentityMismatch)?;
        let result = execute(self, &mut workspace);
        self.mmq_workspace = Some(workspace);
        if context.is_poisoned() || matches!(&result, Err(Error::CudaExecution)) {
            self.failed.set(true);
        }
        result
    }
    /// Hold all three real immutable cache entries simultaneously. Staging
    /// uses their original binding descriptors and padded charge once; a
    /// missing/evicted descriptor refuses, never manufactures a weight view.
    pub(in super::super) fn with_mmq_triplet<T>(
        &mut self,
        binding: &ModelBinding,
        weights: &MoeExpertWeights,
        selection: MoeExpertSelection,
        original_prompt: bool,
        execute: impl FnOnce(&MmqWeights<'ctx>, &MmqWeights<'ctx>, &MmqWeights<'ctx>) -> Result<T>,
    ) -> Result<T> {
        if original_prompt && !self.original_prompt_mmq { return Err(Error::IdentityMismatch); }
        if original_prompt || self.requires_iq3_mmq_admission() {
            return self.with_integer_mmq_triplet(binding, weights, selection, original_prompt, execute);
        }
        self.validate(binding, self.context)?;
        let roles = [MoeMatrixRole::Gate, MoeMatrixRole::Up, MoeMatrixRole::Down];
        let mut keys = Vec::new();
        keys.try_reserve_exact(3)
            .map_err(|_| Error::InputAllocation)?;
        for role in roles {
            let _ = self.matrix(binding, weights, selection, role)?;
            keys.push(
                binding
                    .moe_weight_descriptor(weights, selection, role)
                    .map_err(binding_error)?,
            );
        }
        execute(
            self.mmq_owner(&keys[0])?,
            self.mmq_owner(&keys[1])?,
            self.mmq_owner(&keys[2])?,
        )
    }

    // Only the explicit integer candidate uses the closed three-weight fill.
    // Every requested owner stays resident while missing roles are admitted.
    pub(super) fn with_integer_mmq_triplet<T>(
        &mut self,
        binding: &ModelBinding,
        weights: &MoeExpertWeights,
        selection: MoeExpertSelection,
        original_prompt: bool,
        execute: impl FnOnce(&MmqWeights<'ctx>, &MmqWeights<'ctx>, &MmqWeights<'ctx>) -> Result<T>,
    ) -> Result<T> {
        self.validate(binding, self.context)?;
        let roles = [MoeMatrixRole::Gate, MoeMatrixRole::Up, MoeMatrixRole::Down];
        let keys = [
            binding
                .moe_weight_descriptor(weights, selection, roles[0])
                .map_err(binding_error)?,
            binding
                .moe_weight_descriptor(weights, selection, roles[1])
                .map_err(binding_error)?,
            binding
                .moe_weight_descriptor(weights, selection, roles[2])
                .map_err(binding_error)?,
        ];
        let layouts = [
            self.weight_layout(keys[0])?.ok_or(Error::InvalidDimension)?,
            self.weight_layout(keys[1])?.ok_or(Error::InvalidDimension)?,
            self.weight_layout(keys[2])?.ok_or(Error::InvalidDimension)?,
        ];
        let formats = layouts.map(|(format, _)| format);
        let charges = layouts.map(|(_, charge)| charge);
        let mut missing = 0usize;
        let mut extra = 0usize;
        for (key, charged) in keys.iter().zip(charges) {
            if !self.main.contains_key(key) {
                missing += 1;
                extra = extra.checked_add(charged).ok_or(Error::Overflow)?;
            } else {
                let owner = self.mmq_owner(key)?;
                if owner.allocated_bytes() != charged {
                    return Err(Error::IdentityMismatch);
                }
            }
        }
        if !(if original_prompt { original_mmq_triplet(&keys)? } else { integer_iq3_triplet(&keys)? }) {
            return Err(Error::InvalidDimension);
        }
        if keys
            .iter()
            .any(|key| self.is_pinned(*key) && !self.main.contains_key(key))
        {
            return Err(Error::IdentityMismatch);
        }
        if missing == 0 || missing == 3 {
            for key in keys {
                self.note_profile_request(key, missing == 0);
            }
        }
        let next_age = self.age.checked_add(3).ok_or(Error::Overflow)?;
        if missing != 0 {
            self.room_protected(extra, &keys)?;
            self.reserve_main(missing)?;
        }
        if missing == 3 {
            let update = self.prepare_lru_updates(&[
                (keys[0], self.age + 1),
                (keys[1], self.age + 2),
                (keys[2], next_age),
            ])?;
            // Read actual bound spans before any upload. The driver owns its
            // padded staging until all attempted copies have completed.
            let mut raw: [Box<[u8]>; 3] = std::array::from_fn(|_| Box::default());
            let mut read_bytes = 0usize;
            for (index, (role, key)) in roles.into_iter().zip(&keys).enumerate() {
                let block = binding
                    .moe_expert_block(weights, selection, role, 0, key.rows)
                    .map_err(binding_error)?;
                if block.bytes().len() != key.bytes {
                    return Err(Error::InvalidDimension);
                }
                raw[index] = block.into_bytes();
                read_bytes = read_bytes.checked_add(key.bytes).ok_or(Error::Overflow)?;
            }
            let main_bytes = self.main_bytes.checked_add(extra).ok_or(Error::Overflow)?;
            let context = self.context;
            let uploaded = if original_prompt {
                context.mmq_original_weight_triplet(formats, [&raw[0], &raw[1], &raw[2]])
            } else {
                context.mmq_weight_triplet(formats, [&raw[0], &raw[1], &raw[2]])
            };
            let owners = match uploaded {
                Ok(owners) => owners,
                Err(error) => {
                    if context.is_poisoned() {
                        self.failed.set(true);
                    }
                    return Err(driver_error(error));
                }
            };
            if owners
                .iter()
                .zip(&charges)
                .any(|(owner, &charge)| owner.allocated_bytes() != charge)
            {
                for owner in owners.into_iter().rev() {
                    if owner.close().is_err() {
                        self.failed.set(true);
                    }
                }
                return Err(Error::IdentityMismatch);
            }
            if let Err(primary) = self.commit_lru_updates(update, 3) {
                for owner in owners.into_iter().rev() {
                    if owner.close().is_err() {
                        self.failed.set(true);
                    }
                }
                return Err(primary);
            }
            // No fallible allocation/validation follows the first insertion.
            // Publish the complete triplet only after driver completion.
            for (index, owner) in owners.into_iter().enumerate() {
                self.main.insert(
                    keys[index],
                    Entry {
                        weight: EncodedWeight::Dual(formats[index], owner),
                        charged_bytes: charges[index],
                        age: self.age + index as u64 + 1,
                    },
                );
            }
            self.main_bytes = main_bytes;
            self.age = next_age;
            self.counters.misses = self.counters.misses.saturating_add(3);
            self.counters.read_bytes = self.counters.read_bytes.saturating_add(read_bytes as u64);
            self.counters.upload_bytes = self.counters.upload_bytes.saturating_add(extra as u64);
            for (key, charge) in keys.into_iter().zip(charges) {
                self.note_permanent_fill(key, key.bytes, charge);
            }
        } else if missing != 0 {
            // Admission is not a reservation against other GPU actors. Every
            // later physical-room query protects all requested roles again.
            for (role, key) in roles.into_iter().zip(&keys) {
                let _ = self.main_entry_protected(*key, &keys, || {
                    let block = binding
                        .moe_expert_block(weights, selection, role, 0, key.rows)
                        .map_err(binding_error)?;
                    Ok(block.into_bytes())
                })?;
            }
        } else {
            // A complete resident hit allocates/uploads nothing, so it needs
            // no physical-memory query or new admission reservation.
            let update = self.prepare_lru_updates(&[
                (keys[0], self.age + 1),
                (keys[1], self.age + 2),
                (keys[2], next_age),
            ])?;
            self.commit_lru_updates(update, 3)?;
            for (index, key) in keys.iter().enumerate() {
                let entry = self.main.get_mut(key).ok_or(Error::IdentityMismatch)?;
                entry.age = self.age + index as u64 + 1;
            }
            self.age = next_age;
            self.counters.hits = self.counters.hits.saturating_add(3);
        }
        if missing == 0 {
            for key in keys {
                self.note_permanent_hit(key);
            }
        }
        #[cfg(test)]
        {
            let (full, mixed, hit) = self.mmq_triplet_witness.get();
            self.mmq_triplet_witness.set(match missing {
                3 => (full.saturating_add(1), mixed, hit),
                0 => (full, mixed, hit.saturating_add(1)),
                _ => (full, mixed.saturating_add(1), hit),
            });
        }
        self.validate(binding, self.context)?;
        execute(
            self.mmq_owner(&keys[0])?,
            self.mmq_owner(&keys[1])?,
            self.mmq_owner(&keys[2])?,
        )
    }

    #[cfg(test)]
    pub(in super::super) fn test_mmq_triplet_witness(&self) -> (u64, u64, u64) {
        self.mmq_triplet_witness.get()
    }

    pub(super) fn room_protected(&mut self, extra: usize, protected: &[MoeWeightDescriptor]) -> Result<()> {
        loop {
            let (free, _) = self.context.memory_info().map_err(driver_error)?;
            let physical_room = extra
                .checked_add(WORKING_RESERVE)
                .is_some_and(|n| n <= free);
            if physical_room
                && room_fits(
                    self.context.allocated_bytes(),
                    self.context.budget_bytes(),
                    self.main_bytes,
                    extra,
                )
            {
                return Ok(());
            }
            let key = self.eviction_key(protected)?;
            self.remove_lru_entry(key)?;
            let entry = self.main.remove(&key).ok_or(Error::IdentityMismatch)?;
            if entry.weight.close().is_err() {
                self.failed.set(true);
                return Err(Error::CudaExecution);
            }
            self.main_bytes = self
                .main_bytes
                .checked_sub(entry.charged_bytes)
                .ok_or(Error::Overflow)?;
            self.counters.eviction_bytes = self
                .counters
                .eviction_bytes
                .saturating_add(entry.charged_bytes as u64);
            self.note_permanent_eviction(key, entry.charged_bytes);
        }
    }
    pub(super) fn mmq_owner(&self, key: &MoeWeightDescriptor) -> Result<&MmqWeights<'ctx>> {
        match &self.main.get(key).ok_or(Error::IdentityMismatch)?.weight {
            EncodedWeight::Dual(_, owner) => Ok(owner),
            EncodedWeight::Raw(_) => Err(Error::IdentityMismatch),
        }
    }
    pub(crate) fn validate(&self, binding: &ModelBinding, context: &Context<'_>) -> Result<()> {
        if self.failed.get()
            || self.context.is_poisoned()
            || self
                .routed_finite
                .as_ref()
                .is_some_and(|owner| owner.is_failed())
            || self
                .routed_workspace
                .as_ref()
                .is_some_and(|owner| owner.is_failed())
            || self
                .routed_resident
                .as_ref()
                .is_some_and(|owner| owner.is_failed())
            || self
                .mtp_input_workspace
                .as_ref()
                .is_some_and(|owner| owner.is_failed())
        {
            return Err(Error::CudaExecution);
        }
        #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
        if let Some(adaptive) = &self.adaptive {
            adaptive.validate(binding)?;
        }
        #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
        if let Some(outputs) = &self.routed_outputs {
            outputs.validate(&binding.identity(), context)?;
        }
        #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
        if let Some(owner) = &self.ephemeral_routed {
            owner
                .try_borrow()
                .map_err(|_| Error::IdentityMismatch)?
                .validate(binding, context)?;
        }
        if !self.binding.matches(&binding.identity()) || !std::ptr::eq(self.context, context) {
            return Err(Error::IdentityMismatch);
        }
        Ok(())
    }
    pub(crate) fn prepare_step(
        &mut self,
        binding: &ModelBinding,
        context: &Context<'_>,
    ) -> Result<()> {
        self.validate(binding, context)?;
        self.room(0)
    }
    /// Reserve the genuine caller's live transient peak by evicting immutable
    /// main-cache entries before packet allocations. The normal working reserve
    /// and original padded weight accounting remain separate and unchanged.
    pub(in super::super) fn reserve_mmq_transient(
        &mut self,
        binding: &ModelBinding,
        context: &Context<'_>,
        extra: usize,
    ) -> Result<()> {
        self.validate(binding, context)?;
        self.room(extra)?;
        self.validate(binding, context)
    }
    pub(super) fn room(&mut self, extra: usize) -> Result<()> {
        loop {
            // The typed cap excludes driver modules and other GPU actors.
            // Query actual current-context availability before own-cache
            // admission; a snapshot is not a reservation against other actors.
            let (free, _) = self.context.memory_info().map_err(driver_error)?;
            let physical_room = extra
                .checked_add(WORKING_RESERVE)
                .is_some_and(|needed| needed <= free);
            if physical_room
                && room_fits(
                    self.context.allocated_bytes(),
                    self.context.budget_bytes(),
                    self.main_bytes,
                    extra,
                )
            {
                return Ok(());
            }
            let key = self.eviction_key(&[])?;
            self.remove_lru_entry(key)?;
            let entry = self.main.remove(&key).ok_or(Error::IdentityMismatch)?;
            if entry.weight.close().is_err() {
                self.failed.set(true);
                return Err(Error::CudaExecution);
            }
            self.main_bytes = self
                .main_bytes
                .checked_sub(entry.charged_bytes)
                .ok_or(Error::Overflow)?;
            self.counters.eviction_bytes = self
                .counters
                .eviction_bytes
                .saturating_add(entry.charged_bytes as u64);
            self.note_permanent_eviction(key, entry.charged_bytes);
        }
    }
    pub(super) fn upload(&mut self, bytes: &[u8]) -> Result<DeviceBuffer<'ctx>> {
        let mut buffer = match self.context.allocate(bytes.len()) {
            Ok(buffer) => buffer,
            Err(error) => {
                self.failed.set(true);
                return Err(driver_error(error));
            }
        };
        if buffer.copy_from(bytes).is_err() {
            self.failed.set(true);
            let _ = buffer.release();
            return Err(Error::CudaExecution);
        }
        self.counters.read_bytes = self.counters.read_bytes.saturating_add(bytes.len() as u64);
        self.counters.upload_bytes = self
            .counters
            .upload_bytes
            .saturating_add(bytes.len() as u64);
        Ok(buffer)
    }
    pub(super) fn main_entry_protected(
        &mut self,
        key: MoeWeightDescriptor,
        protected: &[MoeWeightDescriptor],
        read: impl FnOnce() -> Result<Box<[u8]>>,
    ) -> Result<CachedMoeMatrix<'_, 'ctx>> {
        if self.failed.get() {
            return Err(Error::CudaExecution);
        }
        let hit = self.main.contains_key(&key);
        if self.is_pinned(key) && !hit {
            return Err(Error::IdentityMismatch);
        }
        self.note_profile_request(key, hit);
        self.age = self.age.checked_add(1).ok_or(Error::Overflow)?;
        if hit {
            let update = self.prepare_lru_updates(&[(key, self.age)])?;
            self.commit_lru_updates(update, 1)?;
            self.counters.hits = self.counters.hits.saturating_add(1);
        } else {
            self.counters.misses = self.counters.misses.saturating_add(1);
            let dual = self.weight_layout(key)?;
            let charged_bytes = dual.map_or(key.bytes, |(_, bytes)| bytes);
            self.room_protected(charged_bytes, protected)?;
            self.reserve_main(1)?;
            let update = self.prepare_lru_updates(&[(key, self.age)])?;
            let bytes = read()?;
            if bytes.len() != key.bytes {
                return Err(Error::InvalidDimension);
            }
            let weight = if let Some((format, expected)) = dual {
                let owner = match self.context.mmq_weights(format, &bytes) {
                    Ok(owner) => owner,
                    Err(error) => {
                        if self.context.is_poisoned() {
                            self.failed.set(true);
                        }
                        return Err(driver_error(error));
                    }
                };
                if owner.allocated_bytes() != expected {
                    let cleanup = owner.close();
                    if cleanup.is_err() {
                        self.failed.set(true);
                    }
                    return Err(Error::IdentityMismatch);
                }
                self.counters.read_bytes =
                    self.counters.read_bytes.saturating_add(bytes.len() as u64);
                self.counters.upload_bytes = self
                    .counters
                    .upload_bytes
                    .saturating_add(charged_bytes as u64);
                EncodedWeight::Dual(format, owner)
            } else {
                EncodedWeight::Raw(self.upload(&bytes)?)
            };
            let main_bytes = self
                .main_bytes
                .checked_add(charged_bytes)
                .ok_or(Error::Overflow)?;
            if let Err(primary) = self.commit_lru_updates(update, 1) {
                if weight.close().is_err() {
                    self.failed.set(true);
                }
                return Err(primary);
            }
            self.main_bytes = main_bytes;
            self.main.insert(
                key,
                Entry {
                    weight,
                    charged_bytes,
                    age: self.age,
                },
            );
        }
        self.note_permanent_lookup(key, hit);
        let entry = self.main.get_mut(&key).ok_or(Error::IdentityMismatch)?;
        entry.age = self.age;
        Ok(match &entry.weight {
            EncodedWeight::Raw(buffer) => CachedMoeMatrix::Raw(buffer),
            EncodedWeight::Dual(format, owner) => CachedMoeMatrix::Dual(*format, owner),
        })
    }
    pub(super) fn main_entry(
        &mut self,
        key: MoeWeightDescriptor,
        read: impl FnOnce() -> Result<Box<[u8]>>,
    ) -> Result<CachedMoeMatrix<'_, 'ctx>> {
        if self.failed.get() {
            return Err(Error::CudaExecution);
        }
        let hit = self.main.contains_key(&key);
        if self.is_pinned(key) && !hit {
            return Err(Error::IdentityMismatch);
        }
        self.note_profile_request(key, hit);
        self.age = self.age.checked_add(1).ok_or(Error::Overflow)?;
        if hit {
            let update = self.prepare_lru_updates(&[(key, self.age)])?;
            self.commit_lru_updates(update, 1)?;
            self.counters.hits = self.counters.hits.saturating_add(1);
        } else {
            self.counters.misses = self.counters.misses.saturating_add(1);
            let dual = self.weight_layout(key)?;
            let charged_bytes = dual.map_or(key.bytes, |(_, bytes)| bytes);
            self.room(charged_bytes)?;
            self.reserve_main(1)?;
            let update = self.prepare_lru_updates(&[(key, self.age)])?;
            let bytes = read()?;
            if bytes.len() != key.bytes {
                return Err(Error::InvalidDimension);
            }
            let weight = if let Some((format, expected)) = dual {
                let owner = match self.context.mmq_weights(format, &bytes) {
                    Ok(owner) => owner,
                    Err(error) => {
                        if self.context.is_poisoned() {
                            self.failed.set(true);
                        }
                        return Err(driver_error(error));
                    }
                };
                if owner.allocated_bytes() != expected {
                    let cleanup = owner.close();
                    if cleanup.is_err() {
                        self.failed.set(true);
                    }
                    return Err(Error::IdentityMismatch);
                }
                self.counters.read_bytes =
                    self.counters.read_bytes.saturating_add(bytes.len() as u64);
                self.counters.upload_bytes = self
                    .counters
                    .upload_bytes
                    .saturating_add(charged_bytes as u64);
                EncodedWeight::Dual(format, owner)
            } else {
                EncodedWeight::Raw(self.upload(&bytes)?)
            };
            let main_bytes = self
                .main_bytes
                .checked_add(charged_bytes)
                .ok_or(Error::Overflow)?;
            if let Err(primary) = self.commit_lru_updates(update, 1) {
                if weight.close().is_err() {
                    self.failed.set(true);
                }
                return Err(primary);
            }
            self.main_bytes = main_bytes;
            self.main.insert(
                key,
                Entry {
                    weight,
                    charged_bytes,
                    age: self.age,
                },
            );
        }
        self.note_permanent_lookup(key, hit);
        let entry = self.main.get_mut(&key).ok_or(Error::IdentityMismatch)?;
        entry.age = self.age;
        Ok(match &entry.weight {
            EncodedWeight::Raw(buffer) => CachedMoeMatrix::Raw(buffer),
            EncodedWeight::Dual(format, owner) => CachedMoeMatrix::Dual(*format, owner),
        })
    }
    /// Selected scoped cold GU only. The genuine final source block transfers
    /// its storage at the original role point; hits keep the original policy.
    #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    pub(super) fn main_entry_owned_gate_up(
        &mut self,
        key: MoeWeightDescriptor,
        read: impl FnOnce() -> Result<Box<[u8]>>,
    ) -> Result<CachedMoeMatrix<'_, 'ctx>> {
        if self.failed.get() {
            return Err(Error::CudaExecution);
        }
        let hit = self.main.contains_key(&key);
        if self.is_pinned(key) && !hit {
            return Err(Error::IdentityMismatch);
        }
        self.note_profile_request(key, hit);
        self.age = self.age.checked_add(1).ok_or(Error::Overflow)?;
        if hit {
            let update = self.prepare_lru_updates(&[(key, self.age)])?;
            self.commit_lru_updates(update, 1)?;
            self.counters.hits = self.counters.hits.saturating_add(1);
        } else {
            self.counters.misses = self.counters.misses.saturating_add(1);
            let dual = self.weight_layout(key)?;
            let charged_bytes = dual.map_or(key.bytes, |(_, bytes)| bytes);
            self.room(charged_bytes)?;
            self.reserve_main(1)?;
            let update = self.prepare_lru_updates(&[(key, self.age)])?;
            let bytes = read()?;
            if bytes.len() != key.bytes {
                return Err(Error::InvalidDimension);
            }
            let raw_bytes = bytes.len();
            let weight = if let Some((format, expected)) = dual {
                let kind = match key.raw_kind {
                    18 => leleka_cuda_driver::RoutedFormat::IQ3_XXS,
                    22 => leleka_cuda_driver::RoutedFormat::IQ2_S,
                    _ => return Err(Error::InvalidDimension),
                };
                let shape = leleka_cuda_driver::ProjectionSpec {
                    kind: leleka_cuda_driver::ProjectionKind::Routed(kind),
                    rows: key.rows,
                    columns: key.columns,
                };
                let owner =
                    match self
                        .context
                        .mmq_weights_owned_gate_up(shape, format, bytes.into_vec())
                    {
                        Ok(owner) => owner,
                        Err(error) => {
                            if self.context.is_poisoned() {
                                self.failed.set(true);
                            }
                            return Err(driver_error(error));
                        }
                    };
                if owner.allocated_bytes() != expected {
                    let cleanup = owner.close();
                    if cleanup.is_err() {
                        self.failed.set(true);
                    }
                    return Err(Error::IdentityMismatch);
                }
                self.counters.read_bytes =
                    self.counters.read_bytes.saturating_add(raw_bytes as u64);
                self.counters.upload_bytes = self
                    .counters
                    .upload_bytes
                    .saturating_add(charged_bytes as u64);
                EncodedWeight::Dual(format, owner)
            } else {
                EncodedWeight::Raw(self.upload(&bytes)?)
            };
            let main_bytes = self
                .main_bytes
                .checked_add(charged_bytes)
                .ok_or(Error::Overflow)?;
            if let Err(primary) = self.commit_lru_updates(update, 1) {
                if weight.close().is_err() {
                    self.failed.set(true);
                }
                return Err(primary);
            }
            self.main_bytes = main_bytes;
            self.main.insert(
                key,
                Entry {
                    weight,
                    charged_bytes,
                    age: self.age,
                },
            );
        }
        self.note_permanent_lookup(key, hit);
        let entry = self.main.get_mut(&key).ok_or(Error::IdentityMismatch)?;
        entry.age = self.age;
        Ok(match &entry.weight {
            EncodedWeight::Raw(buffer) => CachedMoeMatrix::Raw(buffer),
            EncodedWeight::Dual(format, owner) => CachedMoeMatrix::Dual(*format, owner),
        })
    }
    /// Fill through the original cache policy, then retain actual immutable
    /// cache/weight/failure-cell loans for the complete closed consumer.
    #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    pub(in super::super) fn with_matrix_routed_source<'source, 'group, T>(
        &mut self,
        binding: &ModelBinding,
        source: &mut crate::model_binding::qwen4exp_input::MoeRoutedSourceScope<'source, 'group>,
        member: usize,
        role: MoeMatrixRole,
        consume: impl FnOnce(
            CachedMoeMatrix<'_, 'ctx>,
            &RoutedSourceHealth<'_, 'ctx>,
            &mut crate::model_binding::qwen4exp_input::MoeRoutedSourceScope<'source, 'group>,
        ) -> Result<T>,
    ) -> Result<T> {
        self.validate(binding, self.context)?;
        if !self.uses_direct_native_down_packets() {
            return Err(Error::IdentityMismatch);
        }
        source.validate_binding(binding).map_err(binding_error)?;
        let key = source.descriptor(member, role).map_err(binding_error)?;
        if let Some(adaptive) = &self.adaptive
            && key.expert.is_some()
        {
            let matrix = adaptive
                .matrix(binding, key)?
                .ok_or(Error::Unsupported(super::super::contract::Stage::MoeExpert))?;
            let health = RoutedSourceHealth {
                binding: &self.binding,
                context: self.context,
                failed: &self.failed,
            };
            return consume(matrix, &health, source);
        }
        // The temporary returned view ends here. No cache fill/eviction occurs
        // while the consumer below holds actual cache fields immutably.
        let read = || {
            Ok(source
                .block(member, role)
                .map_err(binding_error)?
                .into_bytes())
        };
        let _ =
            if key.expert.is_some() && matches!(key.role, 0 | 1) && matches!(key.raw_kind, 18 | 22)
            {
                self.main_entry_owned_gate_up(key, read)?
            } else {
                self.main_entry(key, read)?
            };
        self.validate(binding, self.context)?;
        let entry = self.main.get(&key).ok_or(Error::IdentityMismatch)?;
        let matrix = match &entry.weight {
            EncodedWeight::Raw(buffer) => CachedMoeMatrix::Raw(buffer),
            EncodedWeight::Dual(format, owner) => CachedMoeMatrix::Dual(*format, owner),
        };
        let health = RoutedSourceHealth {
            binding: &self.binding,
            context: self.context,
            failed: &self.failed,
        };
        consume(matrix, &health, source)
    }
    pub(in super::super) fn matrix(
        &mut self,
        binding: &ModelBinding,
        weights: &MoeExpertWeights,
        selection: MoeExpertSelection,
        role: MoeMatrixRole,
    ) -> Result<CachedMoeMatrix<'_, 'ctx>> {
        self.validate(binding, self.context)?;
        let key = binding
            .moe_weight_descriptor(weights, selection, role)
            .map_err(binding_error)?;
        #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
        if self.adaptive.is_some() && key.expert.is_some() {
            return self
                .adaptive
                .as_ref()
                .ok_or(Error::IdentityMismatch)?
                .matrix(binding, key)?
                .ok_or(Error::Unsupported(super::super::contract::Stage::MoeExpert));
        }
        self.main_entry(key, || {
            let block = binding
                .moe_expert_block(weights, selection, role, 0, key.rows)
                .map_err(binding_error)?;
            Ok(block.into_bytes())
        })
    }
    pub(crate) fn shared_scalar(
        &mut self,
        binding: &ModelBinding,
        weights: &MoeExpertWeights,
    ) -> Result<&DeviceBuffer<'ctx>> {
        self.validate(binding, self.context)?;
        let key = binding
            .moe_shared_scalar_descriptor(weights)
            .map_err(binding_error)?;
        match self.main_entry(key, || {
            binding.moe_shared_scalar(weights).map_err(binding_error)
        })? {
            CachedMoeMatrix::Raw(buffer) => Ok(buffer),
            CachedMoeMatrix::Dual(_, _) => Err(Error::IdentityMismatch),
        }
    }
    /// Only the explicit new profile factory calls this before PrefixPlan/preload.
    /// Eligibility uses immutable already-loaded metadata, not a hoisted source check.
    #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    pub(super) fn admit_mtp_input_workspace(&mut self, binding: &ModelBinding) -> Result<()> {
        self.validate(binding, self.context)?;
        if !self.main.is_empty() || self.main_bytes != 0 || self.mtp_input_workspace.is_some() {
            return Err(Error::IdentityMismatch);
        }
        let supported = [MtpRole::FcEmbedding, MtpRole::FcHidden]
            .into_iter()
            .all(|role| {
                self.dense.iter().any(|entry| {
                    entry.role == role
                        && (entry.kind, entry.rows, entry.columns) == (MtpKind::Q8_0, 2560, 2560)
                })
            })
            && [(MtpRole::EmbeddingNorm, 2560), (MtpRole::HiddenNorm, 10240)]
                .into_iter()
                .all(|(role, words)| {
                    self.dense.iter().any(|entry| {
                        entry.role == role
                            && entry.kind == MtpKind::F32
                            && entry
                                .f32
                                .as_ref()
                                .is_some_and(|values| values.len() == words)
                    })
                });
        if !supported {
            return Ok(());
        }
        // Actual Context charge is counted once. Both admission predicates leave
        // the independent working reserve; metadata plan sees the eager allocation.
        self.reserve_mmq_transient(binding, self.context, MTP_INPUT_WORKSPACE_BYTES)?;
        self.mtp_input_workspace = Some(Rc::new(MtpInputWorkspaceOwner::new(
            self.binding.clone(),
            self.context,
        )?));
        self.room(0)?;
        self.validate(binding, self.context)
    }
    #[cfg(test)]
    pub(in super::super) fn note_mtp_input_completed(&self) {
        self.mtp_input_completions
            .set(self.mtp_input_completions.get().saturating_add(1));
    }
    #[cfg(test)]
    pub(crate) fn test_mtp_input_completions(&self) -> u64 {
        self.mtp_input_completions.get()
    }
    pub(in super::super) fn has_mtp_input_workspace(&self) -> bool {
        self.mtp_input_workspace.is_some()
    }
    pub(in super::super) fn mtp_input_workspace_owner(
        &self,
        binding: &ModelBinding,
        context: &Context<'_>,
    ) -> Result<Rc<MtpInputWorkspaceOwner<'ctx>>> {
        self.validate(binding, context)?;
        let owner = self
            .mtp_input_workspace
            .as_ref()
            .ok_or(Error::IdentityMismatch)?;
        if !owner.binding.matches(&binding.identity()) || !std::ptr::eq(owner.context, context) {
            return Err(Error::IdentityMismatch);
        }
        Ok(Rc::clone(owner))
    }
    pub(crate) fn mtp_bank(
        &self,
        binding: &ModelBinding,
        context: &Context<'_>,
    ) -> Result<&DeviceBuffer<'ctx>> {
        self.validate(binding, context)?;
        binding
            .mtp_weights()
            .map_err(binding_error)?
            .validate_sources(binding)
            .map_err(binding_error)?;
        self.mtp_hits.set(self.mtp_hits.get().saturating_add(1));
        self.bank.as_deref().ok_or(Error::IdentityMismatch)
    }
    pub(crate) fn mtp_matrix(
        &self,
        binding: &ModelBinding,
        context: &Context<'_>,
        role: MtpRole,
    ) -> Result<(MtpKind, usize, usize, &DeviceBuffer<'ctx>)> {
        self.validate(binding, context)?;
        let pack = binding.mtp_weights().map_err(binding_error)?;
        pack.validate_sources(binding).map_err(binding_error)?;
        let entry = self
            .dense
            .iter()
            .find(|e| e.role == role)
            .ok_or(Error::IdentityMismatch)?;
        if pack.dense_shape(binding, role).map_err(binding_error)?
            != (entry.kind, entry.rows, entry.columns)
        {
            return Err(Error::IdentityMismatch);
        }
        self.mtp_hits.set(self.mtp_hits.get().saturating_add(1));
        Ok((entry.kind, entry.rows, entry.columns, &entry.buffer))
    }
    pub(crate) fn mtp_f32(&self, binding: &ModelBinding, role: MtpRole) -> Result<&[f32]> {
        self.mtp_matrix(binding, self.context, role)?;
        self.dense
            .iter()
            .find(|e| e.role == role)
            .and_then(|e| e.f32.as_deref())
            .ok_or(Error::InvalidDimension)
    }
    pub(crate) fn counters(&self) -> WeightCacheCounters {
        let mut counters = self.counters;
        counters.hits = counters.hits.saturating_add(self.mtp_hits.get());
        counters
    }
    pub(crate) fn close(mut self) -> Result<()> {
        let mut failed = self.failed.get();
        #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
        if let Some(owner) = self.original_copy_schedule.take() {
            failed |= owner.close().is_err();
        }
        #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
        if let Some(owner) = self.original_prompt_device.take() {
            failed |= owner.close().is_err();
        }
        #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
        {
            self.original_finite_experts = [0; 48 * 512 / 64];
            self.original_span_cache = (0, Vec::new());
        }
        #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
        if let Some(bank) = self.original_expert_bank.take() {
            failed |= match Rc::try_unwrap(bank) {
                Ok(bank) => bank.close().is_err(),
                Err(bank) => { drop(bank); true }
            };
        }
        #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
        if let Some(owner) = self.ephemeral_routed.take() {
            failed |= match Rc::try_unwrap(owner) {
                Ok(owner) => owner.into_inner().close().is_err(),
                Err(owner) => {
                    drop(owner);
                    true
                }
            };
        }
        #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
        if let Some(owner) = self.routed_outputs.take() {
            failed |= match Rc::try_unwrap(owner) {
                Ok(owner) => owner.close().is_err(),
                Err(owner) => {
                    drop(owner);
                    true
                }
            };
        }
        #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
        if let Some(adaptive) = self.adaptive.take() {
            failed |= adaptive.close().is_err();
        }
        if let Some(owner) = self.mtp_input_workspace.take() {
            failed |= match Rc::try_unwrap(owner) {
                Ok(owner) => owner.close().is_err(),
                Err(owner) => {
                    drop(owner);
                    true
                }
            };
        }
        if let Some(owner) = self.routed_resident.take() {
            failed |= match Rc::try_unwrap(owner) {
                Ok(owner) => owner.close().is_err(),
                Err(owner) => {
                    drop(owner);
                    true
                }
            };
        }
        if let Some(owner) = self.routed_workspace.take() {
            failed |= match Rc::try_unwrap(owner) {
                Ok(owner) => owner.close().is_err(),
                Err(owner) => {
                    drop(owner);
                    true
                }
            };
        }
        if let Some(owner) = self.routed_finite.take() {
            failed |= match Rc::try_unwrap(owner) {
                Ok(owner) => owner.close().is_err(),
                Err(owner) => {
                    drop(owner);
                    true
                }
            };
        }
        #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
        if let Some(owner) = self.native_prefill.take() {
            failed |= owner.into_inner().close().is_err();
        }
        if let Some(workspace) = self.target_shared.take() {
            failed |= workspace.close().is_err();
        }
        if let Some(workspace) = self.mtp_experts.get_mut().take() {
            failed |= workspace.close().is_err();
        }
        if let Some(ring) = self.mtp_kv.get_mut().take() {
            failed |= ring.close().is_err();
        }
        if let Some(workspace) = self.mmq_workspace.take() {
            failed |= workspace.close().is_err();
        }
        // No more lookup/publication is possible during consuming teardown.
        // Drop metadata before draining every actual weight owner.
        drop(self.lru.take());
        for (_, entry) in self.main.drain() {
            failed |= entry.weight.close().is_err();
        }
        for entry in self.dense.drain(..) {
            // Captured graphs retain genuine immutable allocations. Releasing
            // this cache's reference cannot free a graph's live weight bank.
            if let Ok(buffer)=Rc::try_unwrap(entry.buffer){failed|=buffer.release().is_err();}
        }
        if let Some(bank) = self.bank.take() {
            if let Ok(bank)=Rc::try_unwrap(bank){failed|=bank.release().is_err();}
        }
        if failed {
            Err(Error::CudaExecution)
        } else {
            Ok(())
        }
    }
}
