//! Moved out of the parent module by STRA-338: impl MoeWeightCache.

#[allow(unused_imports)]
use super::*;


impl<'ctx> MoeWeightCache<'ctx> {
    /// Private candidate only. The caller creates all eager Dense owners first.
    pub(crate) fn new_native_integer_iq3_mmq_retained_mtp_kv_shared_tail_profile(
        binding: &ModelBinding,
        context: &'ctx Context<'ctx>,
        bytes: &[u8],
    ) -> Result<Self> {
        Self::profile_with_mtp_input(binding, context, bytes, false)
    }
    /// Explicit new candidate only; all prior constructors create no input queue.
    #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    pub(crate) fn new_native_integer_iq3_mmq_retained_mtp_kv_shared_tail_profile_mtp_input(
        binding: &ModelBinding,
        context: &'ctx Context<'ctx>,
        bytes: &[u8],
    ) -> Result<Self> {
        Self::profile_with_mtp_input(binding, context, bytes, true)
    }
    pub(super) fn profile_with_mtp_input(
        binding: &ModelBinding,
        context: &'ctx Context<'ctx>,
        bytes: &[u8],
        with_mtp_input: bool,
    ) -> Result<Self> {
        Self::profile_with_mtp_input_and_spill_floor(binding, context, bytes, with_mtp_input, 0)
    }
    // Only the separately named experimental factory supplies a nonzero floor.
    // Old constructors preserve their original complete-prefix policy via zero.
    pub(in super::super) fn profile_with_mtp_input_and_spill_floor(
        binding: &ModelBinding,
        context: &'ctx Context<'ctx>,
        bytes: &[u8],
        with_mtp_input: bool,
        reusable_spill_floor: usize,
    ) -> Result<Self> {
        let profile = RankedProfile::parse(bytes, PROFILE_SHA)?;
        let mut cache =
            Self::new_native_integer_iq3_mmq_retained_mtp_kv_shared_tail_lru(binding, context)?;
        let operation = (|| {
            cache.validate(binding, context)?;
            if with_mtp_input {
                cache.admit_mtp_input_workspace(binding)?;
            }
            // These are genuine bound tensor descriptors, not chosen routes.
            let mut layer_keys = Vec::new();
            layer_keys
                .try_reserve_exact(48)
                .map_err(|_| Error::InputAllocation)?;
            let mut charges = [[0usize; 3]; 48];
            for (layer, charge) in charges.iter_mut().enumerate() {
                let keys = [
                    binding
                        .moe_preload_descriptor(layer as u32, 0, MoeMatrixRole::Gate)
                        .map_err(binding_error)?,
                    binding
                        .moe_preload_descriptor(layer as u32, 0, MoeMatrixRole::Up)
                        .map_err(binding_error)?,
                    binding
                        .moe_preload_descriptor(layer as u32, 0, MoeMatrixRole::Down)
                        .map_err(binding_error)?,
                ];
                for (n, key) in keys.iter().enumerate() {
                    charge[n] = cache.weight_layout(*key)?.map_or(key.bytes, |(_, n)| n);
                }
                layer_keys.push(keys);
            }
            let (free, _) = context.memory_info().map_err(driver_error)?;
            // Max simultaneously live original native micro64 allocation set;
            // this exceeds the resident-MMQ packet peak. Weight triplet is separate.
            // PrefixPlan subtracts this additive floor from main, typed and
            // physical capacity. Its published spill_reserve is also rechecked
            // by every unchanged preload_pinned_triplet before real uploads.
            let window_spill = profile_window_spill_with_floor(reusable_spill_floor)?;
            let plan = PrefixPlan::new(
                &profile,
                &charges,
                ProfileLimits {
                    main_cap: MAIN_LIMIT,
                    allocated: context.allocated_bytes(),
                    device_budget: context.budget_bytes(),
                    physical_free: free,
                    working_reserve: WORKING_RESERVE,
                    window_spill,
                },
            )?;
            let metadata_base = profile
                .metadata_bytes()
                .checked_add(plan.metadata_bytes())
                .and_then(|n| n.checked_add(bytes.len()))
                .and_then(|n| n.checked_add(std::mem::size_of::<PinnedPool>()))
                .and_then(|n| {
                    n.checked_add(
                        layer_keys.capacity() * std::mem::size_of::<[MoeWeightDescriptor; 3]>(),
                    )
                })
                .and_then(|n| n.checked_add(cache.lru.as_ref()?.metadata_bytes().ok()?))
                .ok_or(Error::Overflow)?;
            let count = plan.prefix.checked_mul(3).ok_or(Error::Overflow)?;
            // One weight map, allocated before publishing any owner. A 2^15
            // request fits every real complete prefix allowed by the 24GiB
            // cap (smallest admitted triplet is >1.5MB). Actual capacity is
            // rechecked rather than assumed, and bounds all later spill inserts.
            cache
                .main
                .try_reserve(count.max(1 << 15))
                .map_err(|_| Error::InputAllocation)?;
            let main_slot_limit = cache.main.capacity();
            // Current pinned Rust std HashMap uses 7/8 load factor. 4/3 of
            // reported capacity conservatively covers buckets, plus controls
            // and the extra SIMD control group. This includes real owner tuples.
            let buckets = main_slot_limit
                .checked_mul(4)
                .and_then(|n| n.checked_add(2))
                .map(|n| n / 3)
                .ok_or(Error::Overflow)?;
            let map_bytes = buckets
                .checked_mul(std::mem::size_of::<(MoeWeightDescriptor, Entry<'ctx>)>() + 1)
                .and_then(|n| {
                    n.checked_add(
                        16 + std::mem::size_of::<HashMap<MoeWeightDescriptor, Entry<'ctx>>>(),
                    )
                })
                .ok_or(Error::Overflow)?;
            let metadata_bytes = metadata_base
                .checked_add(map_bytes)
                .ok_or(Error::Overflow)?;
            if metadata_bytes > HOST_CAP || count > main_slot_limit {
                return Err(Error::InputAllocation);
            }
            let expected_bytes = plan.charged_bytes;
            cache.pinned = Some(PinnedPool {
                plan,
                loaded_matrices: 0,
                shared: None,
                #[cfg(test)]
                metadata_bytes,
                main_slot_limit,
                #[cfg(test)]
                fixed_resident_upload_bytes: cache.counters.upload_bytes,
                #[cfg(test)]
                fixed_resident_read_bytes: cache.counters.read_bytes,
                pinned_hits: 0,
                spill_hits: 0,
                spill_misses: 0,
                preload_read_bytes: 0,
                preload_upload_bytes: 0,
            });
            let prefix = cache
                .pinned
                .as_ref()
                .ok_or(Error::IdentityMismatch)?
                .plan
                .prefix;
            for &(layer, expert) in &profile.ordered_pairs()[..prefix] {
                // Re-admit each actual expert source before reading any matrix.
                let keys = [
                    binding
                        .moe_preload_descriptor(
                            u32::from(layer),
                            u32::from(expert),
                            MoeMatrixRole::Gate,
                        )
                        .map_err(binding_error)?,
                    binding
                        .moe_preload_descriptor(
                            u32::from(layer),
                            u32::from(expert),
                            MoeMatrixRole::Up,
                        )
                        .map_err(binding_error)?,
                    binding
                        .moe_preload_descriptor(
                            u32::from(layer),
                            u32::from(expert),
                            MoeMatrixRole::Down,
                        )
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
                || cache
                    .pinned
                    .as_ref()
                    .is_none_or(|pool| pool.loaded_matrices != count)
            {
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
    pub(super) fn preload_pinned_triplet(
        &mut self,
        binding: &ModelBinding,
        keys: [MoeWeightDescriptor; 3],
    ) -> Result<()> {
        if keys
            .iter()
            .any(|key| !self.is_pinned(*key) || self.main.contains_key(key))
        {
            return Err(Error::IdentityMismatch);
        }
        let layouts = [
            self.weight_layout(keys[0])?,
            self.weight_layout(keys[1])?,
            self.weight_layout(keys[2])?,
        ];
        let charges =
            std::array::from_fn::<_, 3, _>(|i| layouts[i].map_or(keys[i].bytes, |(_, n)| n));
        let extra = charges
            .iter()
            .try_fold(0usize, |n, v| n.checked_add(*v))
            .ok_or(Error::Overflow)?;
        let spill = self
            .pinned
            .as_ref()
            .ok_or(Error::IdentityMismatch)?
            .plan
            .spill_reserve;
        // Requery real physical room for each upload, leaving the complete spill
        // allowance and working reserve intact. No eviction of already pinned owners.
        let (free, _) = self.context.memory_info().map_err(driver_error)?;
        let required = extra
            .checked_add(spill)
            .and_then(|n| n.checked_add(WORKING_RESERVE))
            .ok_or(Error::Overflow)?;
        if required > free
            || self
                .context
                .allocated_bytes()
                .checked_add(required)
                .is_none_or(|n| n > self.context.budget_bytes())
            || self
                .main_bytes
                .checked_add(extra)
                .and_then(|n| n.checked_add(spill))
                .is_none_or(|n| n > MAIN_LIMIT)
        {
            return Err(Error::InputAllocation);
        }
        let next_bytes = self.main_bytes.checked_add(extra).ok_or(Error::Overflow)?;
        let next_age = self.age.checked_add(3).ok_or(Error::Overflow)?;
        let next_loaded = self
            .pinned
            .as_ref()
            .ok_or(Error::IdentityMismatch)?
            .loaded_matrices
            .checked_add(3)
            .ok_or(Error::Overflow)?;
        let raw = [
            binding.moe_preload_block(keys[0]).map_err(binding_error)?,
            binding.moe_preload_block(keys[1]).map_err(binding_error)?,
            binding.moe_preload_block(keys[2]).map_err(binding_error)?,
        ];
        let read_bytes = raw
            .iter()
            .try_fold(0usize, |n, b| n.checked_add(b.len()))
            .ok_or(Error::Overflow)?;
        let mut owned: [Option<EncodedWeight<'ctx>>; 3] = std::array::from_fn(|_| None);
        let operation: Result<()> = (|| {
            if let [Some((gate, _)), Some((up, _)), Some((down, _))] = layouts {
                let owners = if self.original_prompt_mmq {
                    self.context.mmq_original_weight_triplet(
                        [gate, up, down], [&raw[0], &raw[1], &raw[2]])
                } else {
                    self.context.mmq_weight_triplet(
                        [gate, up, down], [&raw[0], &raw[1], &raw[2]])
                }.map_err(driver_error)?;
                if owners
                    .iter()
                    .zip(charges)
                    .any(|(owner, charge)| owner.allocated_bytes() != charge)
                {
                    for owner in owners.into_iter().rev() {
                        if owner.close().is_err() {
                            self.failed.set(true);
                        }
                    }
                    return Err(Error::IdentityMismatch);
                }
                for (i, owner) in owners.into_iter().enumerate() {
                    owned[i] = Some(EncodedWeight::Dual([gate, up, down][i], owner));
                }
            } else {
                for i in 0..3 {
                    if raw[i].len() != keys[i].bytes {
                        return Err(Error::InvalidDimension);
                    }
                    let weight = if let Some((format, expected)) = layouts[i] {
                        let owner = self
                            .context
                            .mmq_weights(format, &raw[i])
                            .map_err(driver_error)?;
                        if owner.allocated_bytes() != expected {
                            if owner.close().is_err() {
                                self.failed.set(true);
                            }
                            return Err(Error::IdentityMismatch);
                        }
                        EncodedWeight::Dual(format, owner)
                    } else {
                        // Original upload includes the same full encoded bytes.
                        EncodedWeight::Raw(self.upload(&raw[i])?)
                    };
                    owned[i] = Some(weight);
                }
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
        // Capacity, complete ownership, byte/age/count arithmetic checked above.
        // No fallible work or allocation follows the first triplet insertion.
        for (i, owner) in owned.into_iter().enumerate() {
            self.main.insert(
                keys[i],
                Entry {
                    weight: owner.unwrap(),
                    charged_bytes: charges[i],
                    age: self.age + i as u64 + 1,
                },
            );
        }
        self.main_bytes = next_bytes;
        self.age = next_age;
        self.counters.misses = self.counters.misses.saturating_add(3);
        let pool = self.pinned.as_mut().unwrap();
        pool.loaded_matrices = next_loaded;
        pool.preload_read_bytes = pool.preload_read_bytes.saturating_add(read_bytes as u64);
        pool.preload_upload_bytes = pool.preload_upload_bytes.saturating_add(extra as u64);
        // Raw uploads already update source/upload counters; Dual uploads do not.
        for i in 0..3 {
            if layouts[i].is_some() {
                self.counters.read_bytes =
                    self.counters.read_bytes.saturating_add(raw[i].len() as u64);
                self.counters.upload_bytes =
                    self.counters.upload_bytes.saturating_add(charges[i] as u64);
            }
        }
        for (key, charge) in keys.into_iter().zip(charges) {
            self.note_permanent_fill(key, key.bytes, charge);
        }
        Ok(())
    }
    #[cfg(test)]
    pub(crate) fn test_profile_witness(&self) -> Result<ProfileWitness> {
        let pool = self.pinned.as_ref().ok_or(Error::IdentityMismatch)?;
        if pool.loaded_matrices != pool.plan.prefix * 3 {
            return Err(Error::IdentityMismatch);
        }
        Ok(ProfileWitness {
            main_slot_limit: pool.main_slot_limit,
            fixed_resident_upload_bytes: pool.fixed_resident_upload_bytes,
            spill_bytes: self
                .main_bytes
                .checked_sub(pool.plan.charged_bytes)
                .and_then(|n| n.checked_sub(pool.shared.as_ref().map_or(0, |shared| shared.bytes)))
                .ok_or(Error::IdentityMismatch)?,
            post_preload_read_bytes: self
                .counters
                .read_bytes
                .checked_sub(pool.fixed_resident_read_bytes)
                .and_then(|n| n.checked_sub(pool.preload_read_bytes))
                .ok_or(Error::IdentityMismatch)?,
            post_preload_upload_bytes: self
                .counters
                .upload_bytes
                .checked_sub(pool.fixed_resident_upload_bytes)
                .and_then(|n| n.checked_sub(pool.preload_upload_bytes))
                .ok_or(Error::IdentityMismatch)?,
            prefix: pool.plan.prefix,
            pinned_bytes: pool.plan.charged_bytes,
            spill_reserve: pool.plan.spill_reserve,
            largest_triplet: pool.plan.largest_triplet,
            metadata_bytes: pool.metadata_bytes,
            pinned_hits: pool.pinned_hits,
            spill_hits: pool.spill_hits,
            spill_misses: pool.spill_misses,
            preload_read_bytes: pool.preload_read_bytes,
            preload_upload_bytes: self.profile_preload_upload_bytes(),
        })
    }
}
