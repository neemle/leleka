//! Moved out of the parent module by STRA-338: impl MoeWeightCache.

#[allow(unused_imports)]
use super::*;

#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
impl<'ctx> MoeWeightCache<'ctx> {
    /// Separately selected only: all target shared weights precede the ranked prefix.
    #[cfg(test)]
    pub(crate) fn new_native_integer_iq3_mmq_retained_mtp_kv_shared_tail_profile_mtp_input_spill_floor_shared_permanent(
        binding: &ModelBinding,
        context: &'ctx Context<'ctx>,
        bytes: &[u8],
    ) -> Result<Self> {
        let profile = RankedProfile::parse(bytes, PROFILE_SHA)?;
        let mut cache = Self::new_native_integer_iq3_mmq_retained_mtp_kv_shared_tail_lru(binding, context)?;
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
            let maximum_count = remaining_main
                .checked_sub(spill)
                .ok_or(Error::InputAllocation)?
                .checked_div(minimum)
                .ok_or(Error::InvalidDimension)?
                .min(profile.ordered_pairs().len())
                .checked_mul(3)
                .and_then(|n| n.checked_add(shared.descriptor_count()))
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
                .ok_or(Error::Overflow)?;
            if metadata_bytes > HOST_CAP || maximum_count > main_slot_limit {
                return Err(Error::InputAllocation);
            }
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
            cache.validate(binding, context)
        })();
        if let Err(primary) = operation {
            let _ = cache.close();
            return Err(primary);
        }
        Ok(cache)
    }
    pub(super) fn preload_shared_quartet(
        &mut self,
        binding: &ModelBinding,
        keys: [MoeWeightDescriptor; 4],
        spill: usize,
        shared: &mut cache_profile::SharedPermanentPool,
    ) -> Result<()> {
        self.validate(binding, self.context)?;
        crate::qwen_forward::shared_expert_workspace::validate_descriptors(&keys)?;
        if keys.iter().any(|key| !shared.contains(*key) || self.main.contains_key(key)) {
            return Err(Error::IdentityMismatch);
        }
        let extra = keys.iter().try_fold(0usize, |n, key| n.checked_add(key.bytes)).ok_or(Error::Overflow)?;
        let next_bytes = self.main_bytes.checked_add(extra).ok_or(Error::Overflow)?;
        let next_age = self.age.checked_add(4).ok_or(Error::Overflow)?;
        if self.main.len().checked_add(4).is_none_or(|n| n > self.main.capacity()) {
            return Err(Error::InputAllocation);
        }
        let mut owned: [Option<EncodedWeight<'ctx>>; 4] = std::array::from_fn(|_| None);
        let operation = (|| {
            // Each role keeps its complete spill/headroom admission before source
            // read or allocation; no previous permanent weight may be evicted.
            for (index, key) in keys.iter().copied().enumerate() {
                let (free, _) = self.context.memory_info().map_err(driver_error)?;
                let remaining =
                    keys[index..].iter().try_fold(0usize, |n, key| n.checked_add(key.bytes)).ok_or(Error::Overflow)?;
                let required =
                    remaining.checked_add(spill).and_then(|n| n.checked_add(WORKING_RESERVE)).ok_or(Error::Overflow)?;
                if required > free
                    || self
                        .context
                        .allocated_bytes()
                        .checked_add(required)
                        .is_none_or(|n| n > self.context.budget_bytes())
                    || next_bytes.checked_add(spill).is_none_or(|n| n > MAIN_LIMIT)
                {
                    return Err(Error::InputAllocation);
                }
                let raw = binding.moe_shared_preload_block(key).map_err(binding_error)?;
                if raw.len() != key.bytes {
                    return Err(Error::InvalidDimension);
                }
                owned[index] = Some(EncodedWeight::Raw(self.upload(&raw)?));
            }
            Ok(())
        })();
        if let Err(primary) = operation {
            for owner in owned.into_iter().rev().flatten() {
                if owner.close().is_err() {
                    self.failed.set(true);
                }
            }
            if self.context.is_poisoned() {
                self.failed.set(true);
            }
            return Err(primary);
        }
        // All owners/geometry, byte/age/capacity arithmetic admitted before first
        // insertion. No fallible work follows the quartet publication boundary.
        for (index, owner) in owned.into_iter().enumerate() {
            self.main.insert(
                keys[index],
                Entry { weight: owner.unwrap(), charged_bytes: keys[index].bytes, age: self.age + index as u64 + 1 },
            );
            shared.fill(keys[index], keys[index].bytes, keys[index].bytes);
        }
        self.main_bytes = next_bytes;
        self.age = next_age;
        self.counters.misses = self.counters.misses.saturating_add(4);
        Ok(())
    }
    /// Closed bookkeeping witness; does not certify model arithmetic or Ready.
    pub(crate) fn shared_permanent_witness(&self) -> Result<cache_profile::SharedPermanentWitness> {
        let shared = self.pinned.as_ref().and_then(|pool| pool.shared.as_ref()).ok_or(Error::IdentityMismatch)?;
        if shared.descriptor_count() != 192
            || shared.roles[3..].iter().any(|role| role.evictions != 0 || role.eviction_bytes != 0)
        {
            return Err(Error::IdentityMismatch);
        }
        for layer in 0..48 {
            for key in shared.quartet(layer)? {
                let entry = self.main.get(&key).ok_or(Error::IdentityMismatch)?;
                if entry.charged_bytes != key.bytes || !matches!(&entry.weight, EncodedWeight::Raw(_)) {
                    return Err(Error::IdentityMismatch);
                }
            }
        }
        let now = self.counters;
        let mut delta = [0u64; 5];
        for (index, (n, old)) in [now.hits, now.misses, now.read_bytes, now.upload_bytes, now.eviction_bytes]
            .into_iter()
            .zip(shared.baseline)
            .enumerate()
        {
            delta[index] = n.checked_sub(old).ok_or(Error::IdentityMismatch)?;
        }
        let sum = |f: fn(&cache_profile::RoleTraffic) -> u64| -> Result<u64> {
            shared.roles.iter().try_fold(0u64, |n, c| n.checked_add(f(c)).ok_or(Error::Overflow))
        };
        Ok(cache_profile::SharedPermanentWitness {
            descriptors: shared.descriptor_count(),
            bytes: shared.bytes,
            roles: shared.roles,
            preload_roles: shared.preload_roles,
            request_roles: shared.request_roles()?,
            inclusive_hits: delta[0],
            inclusive_misses: delta[1],
            inclusive_source_read_bytes: delta[2],
            inclusive_upload_bytes: delta[3],
            inclusive_eviction_bytes: delta[4],
            successful_bytes_reconcile: sum(|c| c.hits)? == delta[0]
                && sum(|c| c.fills)? == delta[1]
                && sum(|c| c.source_read_bytes)? == delta[2]
                && sum(|c| c.upload_bytes)? == delta[3]
                && sum(|c| c.eviction_bytes)? == delta[4],
        })
    }
    /// Actual shared-only counters; raw adaptive slots have their own witness.
    pub(crate) fn strata_adaptive_shared_witness(&self) -> Result<cache_profile::SharedPermanentWitness> {
        let shared = self.adaptive_shared.as_ref().ok_or(Error::IdentityMismatch)?;
        if shared.descriptor_count() != 192
            || shared.roles[3..].iter().any(|role| role.evictions != 0 || role.eviction_bytes != 0)
        {
            return Err(Error::IdentityMismatch);
        }
        for layer in 0..48 {
            for key in shared.quartet(layer)? {
                let entry = self.main.get(&key).ok_or(Error::IdentityMismatch)?;
                if entry.charged_bytes != key.bytes || !matches!(&entry.weight, EncodedWeight::Raw(_)) {
                    return Err(Error::IdentityMismatch);
                }
            }
        }
        let now = self.counters;
        let mut delta = [0u64; 5];
        for (index, (n, old)) in [now.hits, now.misses, now.read_bytes, now.upload_bytes, now.eviction_bytes]
            .into_iter()
            .zip(shared.baseline)
            .enumerate()
        {
            delta[index] = n.checked_sub(old).ok_or(Error::IdentityMismatch)?;
        }
        let sum = |f: fn(&cache_profile::RoleTraffic) -> u64| -> Result<u64> {
            shared.roles.iter().try_fold(0u64, |n, c| n.checked_add(f(c)).ok_or(Error::Overflow))
        };
        Ok(cache_profile::SharedPermanentWitness {
            descriptors: shared.descriptor_count(),
            bytes: shared.bytes,
            roles: shared.roles,
            preload_roles: shared.preload_roles,
            request_roles: shared.request_roles()?,
            inclusive_hits: delta[0],
            inclusive_misses: delta[1],
            inclusive_source_read_bytes: delta[2],
            inclusive_upload_bytes: delta[3],
            inclusive_eviction_bytes: delta[4],
            successful_bytes_reconcile: sum(|c| c.hits)? == delta[0]
                && sum(|c| c.fills)? == delta[1]
                && sum(|c| c.source_read_bytes)? == delta[2]
                && sum(|c| c.upload_bytes)? == delta[3]
                && sum(|c| c.eviction_bytes)? == delta[4],
        })
    }
}
