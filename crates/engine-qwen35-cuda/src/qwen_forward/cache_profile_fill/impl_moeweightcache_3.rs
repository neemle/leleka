//! Moved out of the parent module by STRA-338: impl MoeWeightCache, impl MoeWeightCache.

#[allow(unused_imports)]
use super::*;

#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
impl<'ctx> MoeWeightCache<'ctx> {
    /// New policy only: keep genuine preload bytes, then learn routed main residency.
    pub(crate) fn new_native_integer_iq3_mmq_retained_mtp_kv_shared_tail_profile_mtp_input_spill_floor_shared_permanent_learned_main_lru(
        binding: &ModelBinding,
        context: &'ctx Context<'ctx>,
        bytes: &[u8],
    ) -> Result<Self> {
        let profile = RankedProfile::parse(bytes, PROFILE_SHA)?;
        let mut cache =
            Self::new_native_integer_iq3_mmq_retained_mtp_kv_shared_tail_lru_with_prompt(binding, context, true)?;
        let operation = (|| {
            cache.validate(binding, context)?;
            cache.admit_mtp_input_workspace(binding)?;
            let baseline = cache.counters;
            let mut layer_keys = Vec::new();
            layer_keys.try_reserve_exact(48).map_err(|_| Error::InputAllocation)?;
            let mut shared_keys = Vec::new();
            shared_keys.try_reserve_exact(48).map_err(|_| Error::InputAllocation)?;
            let mut charges = [[0usize; 3]; 48];
            for (layer, charge) in charges.iter_mut().enumerate() {
                let keys = [
                    binding.moe_preload_descriptor(layer as u32, 0, MoeMatrixRole::Gate).map_err(binding_error)?,
                    binding.moe_preload_descriptor(layer as u32, 0, MoeMatrixRole::Up).map_err(binding_error)?,
                    binding.moe_preload_descriptor(layer as u32, 0, MoeMatrixRole::Down).map_err(binding_error)?,
                ];
                for (n, key) in keys.iter().enumerate() {
                    charge[n] = cache.weight_layout(*key)?.map_or(key.bytes, |(_, bytes)| bytes);
                }
                layer_keys.push(keys);
                shared_keys.push(binding.moe_shared_preload_descriptors(layer as u32).map_err(binding_error)?);
            }
            let mut shared = cache_profile::SharedPermanentPool::new(shared_keys)?;
            shared.baseline =
                [baseline.hits, baseline.misses, baseline.read_bytes, baseline.upload_bytes, baseline.eviction_bytes];
            let remaining_main = cache_profile::remaining_shared_main(MAIN_LIMIT, shared.bytes)?;
            let mut totals = [0usize; 48];
            for (total, roles) in totals.iter_mut().zip(charges) {
                *total = roles.into_iter().try_fold(0usize, |n, v| n.checked_add(v)).ok_or(Error::Overflow)?;
            }
            let minimum = *totals.iter().min().ok_or(Error::InvalidDimension)?;
            let largest = *totals.iter().max().ok_or(Error::InvalidDimension)?;
            if minimum == 0 {
                return Err(Error::InvalidDimension);
            }
            let window_spill = profile_window_spill_with_floor(1usize << 30)?;
            let spill = window_spill.checked_add(largest).ok_or(Error::Overflow)?;
            // Metadata for even the largest possible selected prefix is charged BEFORE H2D.
            let maximum_count = cache_profile::learned_main_slot_bound(&charges, remaining_main)?
                .checked_add(shared.descriptor_count())
                .ok_or(Error::Overflow)?;
            cache.main.try_reserve(maximum_count.max(1 << 15)).map_err(|_| Error::InputAllocation)?;
            let main_slot_limit = cache.main.capacity();
            let mut selected = Vec::new();
            selected.try_reserve_exact(48 * 512).map_err(|_| Error::InputAllocation)?;
            selected.resize(48 * 512, false);
            let buckets =
                main_slot_limit.checked_mul(4).and_then(|n| n.checked_add(2)).map(|n| n / 3).ok_or(Error::Overflow)?;
            let map_bytes = buckets
                .checked_mul(std::mem::size_of::<(MoeWeightDescriptor, Entry<'ctx>)>() + 1)
                .and_then(|n| n.checked_add(16 + std::mem::size_of::<HashMap<MoeWeightDescriptor, Entry<'ctx>>>()))
                .ok_or(Error::Overflow)?;
            let metadata_bytes = profile
                .metadata_bytes()
                .checked_add(shared.metadata_bytes()?)
                .and_then(|n| n.checked_add(selected.capacity() * std::mem::size_of::<bool>()))
                .and_then(|n| n.checked_add(std::mem::size_of::<PrefixPlan>()))
                .and_then(|n| n.checked_add(std::mem::size_of::<PinnedPool>()))
                .and_then(|n| n.checked_add(bytes.len()))
                .and_then(|n| n.checked_add(layer_keys.capacity() * std::mem::size_of::<[MoeWeightDescriptor; 3]>()))
                .and_then(|n| n.checked_add(cache.lru.as_ref()?.metadata_bytes().ok()?))
                .and_then(|n| n.checked_add(map_bytes))
                .and_then(|n| n.checked_add(std::mem::size_of::<Self>()))
                .and_then(|n| n.checked_add(std::mem::size_of::<[usize; 144]>()))
                .ok_or(Error::Overflow)?;
            if metadata_bytes > HOST_CAP || maximum_count > main_slot_limit {
                return Err(Error::InputAllocation);
            }
            cache.learned_metadata_bytes = metadata_bytes;
            // Closed source/geometry was checked for every descriptor above. Only
            // full finite actual owned bytes from the same binding are uploaded.
            for layer in 0..48 {
                let keys = shared.quartet(layer)?;
                cache.preload_shared_quartet(binding, keys, spill, &mut shared)?;
            }
            if cache.main_bytes != shared.bytes
                || cache.main.len() != shared.descriptor_count()
                || cache.lru.as_ref().ok_or(Error::IdentityMismatch)?.len() != 0
            {
                return Err(Error::IdentityMismatch);
            }
            // Actual owners now appear in both allocated_bytes and physical_free.
            // Subtract their bytes ONLY from the remaining main pool.
            let (free, _) = context.memory_info().map_err(driver_error)?;
            let plan = PrefixPlan::new_shared_with_storage(
                &profile,
                &charges,
                ProfileLimits {
                    main_cap: remaining_main,
                    allocated: context.allocated_bytes(),
                    device_budget: context.budget_bytes(),
                    physical_free: free,
                    working_reserve: WORKING_RESERVE,
                    window_spill,
                },
                selected,
            )?;
            let count = plan.prefix.checked_mul(3).ok_or(Error::Overflow)?;
            if count.checked_add(shared.descriptor_count()).is_none_or(|n| n > main_slot_limit) {
                return Err(Error::InputAllocation);
            }
            let expected_bytes = plan.charged_bytes.checked_add(shared.bytes).ok_or(Error::Overflow)?;
            let shared_bytes = shared.bytes as u64;
            cache.pinned = Some(PinnedPool {
                plan,
                loaded_matrices: 0,
                shared: Some(shared),
                #[cfg(test)]
                metadata_bytes,
                main_slot_limit,
                #[cfg(test)]
                fixed_resident_upload_bytes: baseline.upload_bytes,
                #[cfg(test)]
                fixed_resident_read_bytes: baseline.read_bytes,
                pinned_hits: 0,
                spill_hits: 0,
                spill_misses: 0,
                preload_read_bytes: shared_bytes,
                preload_upload_bytes: shared_bytes,
            });
            let prefix = cache.pinned.as_ref().ok_or(Error::IdentityMismatch)?.plan.prefix;
            for &(layer, expert) in &profile.ordered_pairs()[..prefix] {
                let keys = [
                    binding
                        .moe_preload_descriptor(u32::from(layer), u32::from(expert), MoeMatrixRole::Gate)
                        .map_err(binding_error)?,
                    binding
                        .moe_preload_descriptor(u32::from(layer), u32::from(expert), MoeMatrixRole::Up)
                        .map_err(binding_error)?,
                    binding
                        .moe_preload_descriptor(u32::from(layer), u32::from(expert), MoeMatrixRole::Down)
                        .map_err(binding_error)?,
                ];
                let mut topology_keys = layer_keys[usize::from(layer)];
                for key in &mut topology_keys {
                    key.expert = Some(u32::from(expert));
                }
                if keys != topology_keys {
                    return Err(Error::IdentityMismatch);
                }
                cache.preload_pinned_triplet(binding, keys)?;
            }
            if cache.main_bytes != expected_bytes
                || cache.spill_len()? != 0
                || cache.pinned.as_ref().is_none_or(|pool| pool.loaded_matrices != count)
            {
                return Err(Error::IdentityMismatch);
            }
            cache
                .pinned
                .as_mut()
                .and_then(|pool| pool.shared.as_mut())
                .ok_or(Error::IdentityMismatch)?
                .finish_preload();
            // The same real owners are already complete. Seed the existing empty
            // metadata only; no source read, allocation or H2D occurs here.
            let shared = cache.pinned.as_ref().and_then(|pool| pool.shared.as_ref()).ok_or(Error::IdentityMismatch)?;
            for (key, entry) in &cache.main {
                let expected = cache.weight_layout(*key)?.map_or(key.bytes, |(_, charge)| charge);
                if entry.charged_bytes != expected
                    || entry.age == 0
                    || entry.age > cache.age
                    || (key.expert.is_none() && !shared.contains(*key))
                {
                    return Err(Error::IdentityMismatch);
                }
            }
            cache.lru.as_mut().ok_or(Error::IdentityMismatch)?.seed_existing(
                cache.age,
                cache.main.iter().filter(|(key, _)| !shared.contains(**key)).map(|(key, entry)| (*key, entry.age)),
            )?;
            cache.learned_main = true;
            if cache.lru.as_ref().ok_or(Error::IdentityMismatch)?.len() != cache.spill_len()? {
                return Err(Error::IdentityMismatch);
            }
            cache.validate(binding, context)
        })();
        if let Err(primary) = operation {
            let _ = cache.close();
            return Err(primary);
        }
        Ok(cache)
    }
}

#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
impl MoeWeightCache<'_> {
    /// Actual current residency only; historical ranked prefix is not pinned now.
    pub(crate) fn learned_main_witness(&self, binding: &ModelBinding) -> Result<cache_profile::LearnedMainWitness> {
        self.validate(binding, self.context)?;
        if !self.learned_main {
            return Err(Error::IdentityMismatch);
        }
        let pool = self.pinned.as_ref().ok_or(Error::IdentityMismatch)?;
        let shared = pool.shared.as_ref().ok_or(Error::IdentityMismatch)?;
        let _ = self.shared_permanent_witness()?;
        let index = self.lru.as_ref().ok_or(Error::IdentityMismatch)?;
        let routed_matrices = index.matches_existing(
            self.age,
            self.main.iter().filter(|(key, _)| !shared.contains(**key)).map(|(key, entry)| (*key, entry.age)),
        )?;
        let mut routed_bytes = 0usize;
        let mut main_bytes = 0usize;
        for (key, entry) in &self.main {
            if entry.charged_bytes != self.weight_layout(*key)?.map_or(key.bytes, |(_, bytes)| bytes)
                || entry.age == 0
                || entry.age > self.age
            {
                return Err(Error::IdentityMismatch);
            }
            main_bytes = main_bytes.checked_add(entry.charged_bytes).ok_or(Error::Overflow)?;
            if !shared.contains(*key) {
                if key.expert.is_none() {
                    return Err(Error::IdentityMismatch);
                }
                routed_bytes = routed_bytes.checked_add(entry.charged_bytes).ok_or(Error::Overflow)?;
            }
        }
        if main_bytes != self.main_bytes
            || main_bytes > MAIN_LIMIT
            || routed_matrices != self.spill_len()?
            || self.main.len() > pool.main_slot_limit
        {
            return Err(Error::IdentityMismatch);
        }
        let metadata_bytes = self.learned_metadata_bytes;
        if metadata_bytes > HOST_CAP {
            return Err(Error::IdentityMismatch);
        }
        Ok(cache_profile::LearnedMainWitness {
            routed_matrices,
            routed_bytes,
            shared_matrices: shared.descriptor_count(),
            shared_bytes: shared.bytes,
            main_bytes,
            main_slot_limit: pool.main_slot_limit,
            metadata_bytes,
            historical_prefix: pool.plan.prefix,
            historical_routed_preload_bytes: pool.plan.charged_bytes,
            age: self.age,
        })
    }
}
