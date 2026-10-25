//! Binding-authenticated constructor; metadata alone cannot produce weights.
use super::*;
#[cfg(test)]
use cache_profile::ProfileWitness;
use cache_profile::{HOST_CAP, PROFILE_SHA, PinnedPool, PrefixPlan, ProfileLimits, RankedProfile};
#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
#[path = "cache_cpu_budget.rs"]
mod cpu_budget;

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
    fn profile_with_mtp_input(
        binding: &ModelBinding,
        context: &'ctx Context<'ctx>,
        bytes: &[u8],
        with_mtp_input: bool,
    ) -> Result<Self> {
        Self::profile_with_mtp_input_and_spill_floor(binding, context, bytes, with_mtp_input, 0)
    }
    // Only the separately named experimental factory supplies a nonzero floor.
    // Old constructors preserve their original complete-prefix policy via zero.
    pub(super) fn profile_with_mtp_input_and_spill_floor(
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
    fn preload_pinned_triplet(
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

// Complete simultaneously live prefill owners; reserve is additive.
fn profile_window_spill() -> Result<usize> {
    64usize
        .checked_mul(10 * 2560 * 4 + 10240 + 2884 + 3 * 640 * 4 + 2560 * 4 + 720)
        // The ordinary prefill GDN chunk keeps both full state owners
        // and its status word live through this MoE micro-window.
        .and_then(|n| n.checked_add(crate::qwen_forward::gdn::chunk_device::CHUNK_DEVICE_CHARGE))
        .and_then(|n| n.checked_add(2 * 1024 * 1024))
        .ok_or(Error::Overflow)
}

#[cfg(test)]
mod concurrent_gdn_budget_regression {
    use super::*;

    #[test]
    fn actual_micro64_failure_keeps_full_working_reserve() {
        let live_gdn = crate::qwen_forward::gdn::chunk_device::CHUNK_DEVICE_CHARGE;
        assert_eq!(live_gdn, 6_291_460);
        let window = profile_window_spill().unwrap();
        assert_eq!(window, 16_975_108);
        // Actual failed d82b owner and typed reserve from the retained result.
        let old_ready = 29_915_314_704usize;
        let budget = 30_064_771_072usize;
        let actual_native_moe = 9_306_112usize;
        let concurrent = live_gdn + actual_native_moe;
        assert!(10_683_648 < concurrent);
        assert!(window >= concurrent);
        assert!(old_ready + concurrent + WORKING_RESERVE > budget);
        // Reserving the complete genuine GDN owners before choosing a prefix
        // is sufficient for the observed failed peak, without relaxing guard.
        assert!(old_ready - live_gdn + concurrent + WORKING_RESERVE <= budget);
        assert_eq!(WORKING_RESERVE, 134_217_728);

        // Actual819a layer36 row0 refusal after intervening spill fills. The
        // once-at-chunk-start input reservation cannot cover later layer reuse.
        let retained = crate::qwen_forward::gdn::FOUR_BORROW_BYTES;
        assert_eq!(retained, 82_304);
        let live_with_inputs = live_gdn.checked_add(retained).unwrap();
        assert_eq!(live_with_inputs, 6_373_764);
        let failed_allocated = 29_924_190_656usize;
        assert!(room_fits(failed_allocated, budget, 0, live_gdn));
        assert!(!room_fits(failed_allocated, budget, 0, live_with_inputs));
        assert_eq!(
            failed_allocated + live_with_inputs + WORKING_RESERVE - budget,
            11_076,
        );
        let guarded_boundary = budget - live_with_inputs - WORKING_RESERVE;
        assert!(room_fits(guarded_boundary, budget, 0, live_with_inputs));
        assert!(!room_fits(guarded_boundary + 1, budget, 0, live_with_inputs));
        // Existing whole-window preload reserve already covers the input set.
        assert!(window >= live_with_inputs + actual_native_moe);
    }
}

// No allocation or device capability: retain the whole existing window margin.
fn profile_window_spill_with_floor(reusable_spill_floor: usize) -> Result<usize> {
    profile_window_spill()?
        .checked_add(reusable_spill_floor)
        .ok_or(Error::Overflow)
}

#[cfg(test)]
mod reusable_spill_floor_planning {
    use super::*;
    use sha2::{Digest, Sha256};

    #[test]
    fn original_plan_first_spill_floor_whole_prefix_and_all_budget_boundaries() {
        // Sanitized full-domain metadata only; no ModelBinding or device owner.
        let mut bytes = Vec::new();
        bytes.extend_from_slice(b"STRP");
        for field in [1u32, 48, 512, 24_576, 24_576] {
            bytes.extend_from_slice(&field.to_le_bytes());
        }
        for layer in 0u16..48 {
            for expert in 0u16..512 {
                bytes.extend_from_slice(&layer.to_le_bytes());
                bytes.extend_from_slice(&expert.to_le_bytes());
            }
        }
        let profile = RankedProfile::parse(&bytes, Sha256::digest(&bytes).into()).unwrap();
        let charges = [[1usize << 20; 3]; 48];
        let triplet = 3usize << 20;
        let floor = 1usize << 30;
        let window = profile_window_spill().unwrap();
        let original_spill = window + triplet;
        let reserve = WORKING_RESERVE;
        let allocated = 7usize << 20;
        let old_limits = ProfileLimits {
            main_cap: floor + original_spill + 4 * triplet,
            allocated,
            device_budget: allocated + floor + original_spill + reserve + 4 * triplet,
            physical_free: floor + original_spill + reserve + 4 * triplet,
            working_reserve: reserve,
            window_spill: window,
        };
        // Run the original plan FIRST; independent whole-triplet capacity oracle.
        let original = PrefixPlan::new(&profile, &charges, old_limits).unwrap();
        assert_eq!(original.prefix, (floor + 4 * triplet) / triplet);
        assert_eq!(original.charged_bytes, original.prefix * triplet);
        assert_eq!(original.spill_reserve, original_spill);
        assert_eq!(profile_window_spill_with_floor(0).unwrap(), window);
        let with_floor = ProfileLimits {
            window_spill: profile_window_spill_with_floor(floor).unwrap(),
            ..old_limits
        };
        let candidate = PrefixPlan::new(&profile, &charges, with_floor).unwrap();
        assert_eq!(candidate.prefix, 4);
        assert_eq!(candidate.charged_bytes, 4 * triplet);
        assert_eq!(candidate.spill_reserve, original_spill + floor);
        assert!(candidate.contains(0, Some(3), 2));
        assert!(!candidate.contains(0, Some(4), 0));
        assert_eq!(candidate.metadata_bytes(), original.metadata_bytes());
        let complete = floor + original_spill + triplet;
        // Isolate each bound; exact one-triplet admission, one byte less refuses.
        for boundary in 0..3 {
            let mut limits = ProfileLimits {
                main_cap: usize::MAX,
                device_budget: usize::MAX,
                physical_free: usize::MAX,
                ..with_floor
            };
            match boundary {
                0 => limits.main_cap = complete,
                1 => limits.device_budget = allocated + complete + reserve,
                _ => limits.physical_free = complete + reserve,
            }
            let admitted = PrefixPlan::new(&profile, &charges, limits).unwrap();
            assert_eq!(admitted.prefix, 1);
            match boundary {
                0 => limits.main_cap -= 1,
                1 => limits.device_budget -= 1,
                _ => limits.physical_free -= 1,
            }
            assert!(matches!(PrefixPlan::new(&profile, &charges, limits), Err(Error::InputAllocation)));
            assert_eq!(admitted.prefix, 1);
            assert_eq!(admitted.charged_bytes, triplet);
        }
        assert!(matches!(profile_window_spill_with_floor(usize::MAX), Err(Error::Overflow)));
        assert_eq!(profile.ordered_pairs().len(), 24_576);
        assert_eq!(MAIN_LIMIT, 24usize << 30);
        assert_eq!(WORKING_RESERVE, 128usize << 20);
    }
}

#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
impl<'ctx> MoeWeightCache<'ctx> {
    /// Separately selected only: all target shared weights precede the ranked prefix.
    #[cfg(test)]
    pub(crate) fn new_native_integer_iq3_mmq_retained_mtp_kv_shared_tail_profile_mtp_input_spill_floor_shared_permanent(
        binding: &ModelBinding, context: &'ctx Context<'ctx>, bytes: &[u8],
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
                let keys = [binding.moe_preload_descriptor(layer as u32, 0, MoeMatrixRole::Gate).map_err(binding_error)?,
                    binding.moe_preload_descriptor(layer as u32, 0, MoeMatrixRole::Up).map_err(binding_error)?,
                    binding.moe_preload_descriptor(layer as u32, 0, MoeMatrixRole::Down).map_err(binding_error)?];
                for (n, key) in keys.iter().enumerate() { charge[n] = cache.weight_layout(*key)?.map_or(key.bytes, |(_, bytes)| bytes); }
                layer_keys.push(keys);
                shared_keys.push(binding.moe_shared_preload_descriptors(layer as u32).map_err(binding_error)?);
            }
            let mut shared = cache_profile::SharedPermanentPool::new(shared_keys)?;
            shared.baseline = [baseline.hits, baseline.misses, baseline.read_bytes,
                baseline.upload_bytes, baseline.eviction_bytes];
            let remaining_main = cache_profile::remaining_shared_main(MAIN_LIMIT, shared.bytes)?;
            let mut totals = [0usize; 48];
            for (total, roles) in totals.iter_mut().zip(charges) {
                *total = roles.into_iter().try_fold(0usize, |n, v| n.checked_add(v)).ok_or(Error::Overflow)?;
            }
            let minimum = *totals.iter().min().ok_or(Error::InvalidDimension)?;
            let largest = *totals.iter().max().ok_or(Error::InvalidDimension)?;
            if minimum == 0 { return Err(Error::InvalidDimension); }
            let window_spill = profile_window_spill_with_floor(1usize << 30)?;
            let spill = window_spill.checked_add(largest).ok_or(Error::Overflow)?;
            // Metadata for even the largest possible selected prefix is charged BEFORE H2D.
            let maximum_count = remaining_main.checked_sub(spill).ok_or(Error::InputAllocation)?
                .checked_div(minimum).ok_or(Error::InvalidDimension)?
                .min(profile.ordered_pairs().len()).checked_mul(3)
                .and_then(|n| n.checked_add(shared.descriptor_count())).ok_or(Error::Overflow)?;
            cache.main.try_reserve(maximum_count.max(1 << 15)).map_err(|_| Error::InputAllocation)?;
            let main_slot_limit = cache.main.capacity();
            let mut selected = Vec::new();
            selected.try_reserve_exact(48 * 512).map_err(|_| Error::InputAllocation)?;
            selected.resize(48 * 512, false);
            let buckets = main_slot_limit.checked_mul(4).and_then(|n| n.checked_add(2))
                .map(|n| n / 3).ok_or(Error::Overflow)?;
            let map_bytes = buckets.checked_mul(std::mem::size_of::<(MoeWeightDescriptor, Entry<'ctx>)>() + 1)
                .and_then(|n| n.checked_add(16 + std::mem::size_of::<HashMap<MoeWeightDescriptor, Entry<'ctx>>>()))
                .ok_or(Error::Overflow)?;
            let metadata_bytes = profile.metadata_bytes()
                .checked_add(shared.metadata_bytes()?)
                .and_then(|n| n.checked_add(selected.capacity() * std::mem::size_of::<bool>()))
                .and_then(|n| n.checked_add(std::mem::size_of::<PrefixPlan>()))
                .and_then(|n| n.checked_add(std::mem::size_of::<PinnedPool>()))
                .and_then(|n| n.checked_add(bytes.len()))
                .and_then(|n| n.checked_add(layer_keys.capacity() * std::mem::size_of::<[MoeWeightDescriptor; 3]>()))
                .and_then(|n| n.checked_add(cache.lru.as_ref()?.metadata_bytes().ok()?))
                .and_then(|n| n.checked_add(map_bytes)).ok_or(Error::Overflow)?;
            if metadata_bytes > HOST_CAP || maximum_count > main_slot_limit { return Err(Error::InputAllocation); }
            // Closed source/geometry was checked for every descriptor above. Only
            // full finite actual owned bytes from the same binding are uploaded.
            for layer in 0..48 {
                let keys = shared.quartet(layer)?;
                cache.preload_shared_quartet(binding, keys, spill, &mut shared)?;
            }
            if cache.main_bytes != shared.bytes || cache.main.len() != shared.descriptor_count()
                || cache.lru.as_ref().ok_or(Error::IdentityMismatch)?.len() != 0 {
                return Err(Error::IdentityMismatch);
            }
            // Actual owners now appear in both allocated_bytes and physical_free.
            // Subtract their bytes ONLY from the remaining main pool.
            let (free, _) = context.memory_info().map_err(driver_error)?;
            let plan = PrefixPlan::new_shared_with_storage(&profile, &charges, ProfileLimits {
                main_cap: remaining_main, allocated: context.allocated_bytes(),
                device_budget: context.budget_bytes(), physical_free: free,
                working_reserve: WORKING_RESERVE, window_spill,
            }, selected)?;
            let count = plan.prefix.checked_mul(3).ok_or(Error::Overflow)?;
            if count.checked_add(shared.descriptor_count()).is_none_or(|n| n > main_slot_limit) {
                return Err(Error::InputAllocation);
            }
            let expected_bytes = plan.charged_bytes.checked_add(shared.bytes).ok_or(Error::Overflow)?;
            let shared_bytes = shared.bytes as u64;
            cache.pinned = Some(PinnedPool { plan, loaded_matrices: 0, shared: Some(shared),
                #[cfg(test)] metadata_bytes, main_slot_limit,
                #[cfg(test)] fixed_resident_upload_bytes: baseline.upload_bytes,
                #[cfg(test)] fixed_resident_read_bytes: baseline.read_bytes,
                pinned_hits: 0, spill_hits: 0, spill_misses: 0,
                preload_read_bytes: shared_bytes, preload_upload_bytes: shared_bytes });
            let prefix = cache.pinned.as_ref().ok_or(Error::IdentityMismatch)?.plan.prefix;
            for &(layer, expert) in &profile.ordered_pairs()[..prefix] {
                let keys = [binding.moe_preload_descriptor(u32::from(layer), u32::from(expert), MoeMatrixRole::Gate).map_err(binding_error)?,
                    binding.moe_preload_descriptor(u32::from(layer), u32::from(expert), MoeMatrixRole::Up).map_err(binding_error)?,
                    binding.moe_preload_descriptor(u32::from(layer), u32::from(expert), MoeMatrixRole::Down).map_err(binding_error)?];
                let mut topology_keys = layer_keys[usize::from(layer)];
                for key in &mut topology_keys { key.expert = Some(u32::from(expert)); }
                if keys != topology_keys { return Err(Error::IdentityMismatch); }
                cache.preload_pinned_triplet(binding, keys)?;
            }
            if cache.main_bytes != expected_bytes || cache.spill_len()? != 0
                || cache.pinned.as_ref().is_none_or(|pool| pool.loaded_matrices != count) {
                return Err(Error::IdentityMismatch);
            }
            cache.pinned.as_mut().and_then(|pool| pool.shared.as_mut())
                .ok_or(Error::IdentityMismatch)?.finish_preload();
            cache.validate(binding, context)
        })();
        if let Err(primary) = operation { let _ = cache.close(); return Err(primary); }
        Ok(cache)
    }
    fn preload_shared_quartet(
        &mut self, binding: &ModelBinding, keys: [MoeWeightDescriptor; 4],
        spill: usize, shared: &mut cache_profile::SharedPermanentPool,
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
                let remaining = keys[index..].iter().try_fold(0usize, |n, key| n.checked_add(key.bytes))
                    .ok_or(Error::Overflow)?;
                let required = remaining.checked_add(spill).and_then(|n| n.checked_add(WORKING_RESERVE))
                    .ok_or(Error::Overflow)?;
                if required > free || self.context.allocated_bytes().checked_add(required)
                    .is_none_or(|n| n > self.context.budget_bytes())
                    || next_bytes.checked_add(spill).is_none_or(|n| n > MAIN_LIMIT) {
                    return Err(Error::InputAllocation);
                }
                let raw = binding.moe_shared_preload_block(key).map_err(binding_error)?;
                if raw.len() != key.bytes { return Err(Error::InvalidDimension); }
                owned[index] = Some(EncodedWeight::Raw(self.upload(&raw)?));
            }
            Ok(())
        })();
        if let Err(primary) = operation {
            for owner in owned.into_iter().rev().flatten() {
                if owner.close().is_err() { self.failed.set(true); }
            }
            if self.context.is_poisoned() { self.failed.set(true); }
            return Err(primary);
        }
        // All owners/geometry, byte/age/capacity arithmetic admitted before first
        // insertion. No fallible work follows the quartet publication boundary.
        for (index, owner) in owned.into_iter().enumerate() {
            self.main.insert(keys[index], Entry { weight: owner.unwrap(),
                charged_bytes: keys[index].bytes, age: self.age + index as u64 + 1 });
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
        { return Err(Error::IdentityMismatch); }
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
            .into_iter().zip(shared.baseline).enumerate() {
            delta[index] = n.checked_sub(old).ok_or(Error::IdentityMismatch)?;
        }
        let sum = |f: fn(&cache_profile::RoleTraffic) -> u64| -> Result<u64> {
            shared.roles.iter().try_fold(0u64, |n, c| n.checked_add(f(c)).ok_or(Error::Overflow))
        };
        Ok(cache_profile::SharedPermanentWitness { descriptors: shared.descriptor_count(), bytes: shared.bytes,
            roles: shared.roles, preload_roles: shared.preload_roles, request_roles: shared.request_roles()?,
            inclusive_hits: delta[0], inclusive_misses: delta[1], inclusive_source_read_bytes: delta[2],
            inclusive_upload_bytes: delta[3], inclusive_eviction_bytes: delta[4],
            successful_bytes_reconcile: sum(|c| c.hits)? == delta[0] && sum(|c| c.fills)? == delta[1]
                && sum(|c| c.source_read_bytes)? == delta[2] && sum(|c| c.upload_bytes)? == delta[3]
                && sum(|c| c.eviction_bytes)? == delta[4] })
    }
    /// Actual shared-only counters; raw adaptive slots have their own witness.
    pub(crate) fn strata_adaptive_shared_witness(&self) -> Result<cache_profile::SharedPermanentWitness> {
        let shared = self.adaptive_shared.as_ref().ok_or(Error::IdentityMismatch)?;
        if shared.descriptor_count() != 192
            || shared.roles[3..].iter().any(|role| role.evictions != 0 || role.eviction_bytes != 0)
        { return Err(Error::IdentityMismatch); }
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
            .into_iter().zip(shared.baseline).enumerate() {
            delta[index] = n.checked_sub(old).ok_or(Error::IdentityMismatch)?;
        }
        let sum = |f: fn(&cache_profile::RoleTraffic) -> u64| -> Result<u64> {
            shared.roles.iter().try_fold(0u64, |n, c| n.checked_add(f(c)).ok_or(Error::Overflow))
        };
        Ok(cache_profile::SharedPermanentWitness { descriptors: shared.descriptor_count(), bytes: shared.bytes,
            roles: shared.roles, preload_roles: shared.preload_roles, request_roles: shared.request_roles()?,
            inclusive_hits: delta[0], inclusive_misses: delta[1], inclusive_source_read_bytes: delta[2],
            inclusive_upload_bytes: delta[3], inclusive_eviction_bytes: delta[4],
            successful_bytes_reconcile: sum(|c| c.hits)? == delta[0] && sum(|c| c.fills)? == delta[1]
                && sum(|c| c.source_read_bytes)? == delta[2] && sum(|c| c.upload_bytes)? == delta[3]
                && sum(|c| c.eviction_bytes)? == delta[4] })
    }
}

#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
impl<'ctx> MoeWeightCache<'ctx> {
    /// New policy only: keep genuine preload bytes, then learn routed main residency.
    pub(crate) fn new_native_integer_iq3_mmq_retained_mtp_kv_shared_tail_profile_mtp_input_spill_floor_shared_permanent_learned_main_lru(
        binding: &ModelBinding, context: &'ctx Context<'ctx>, bytes: &[u8],
    ) -> Result<Self> {
        let profile = RankedProfile::parse(bytes, PROFILE_SHA)?;
        let mut cache = Self::new_native_integer_iq3_mmq_retained_mtp_kv_shared_tail_lru_with_prompt(binding, context, true)?;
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
                let keys = [binding.moe_preload_descriptor(layer as u32, 0, MoeMatrixRole::Gate).map_err(binding_error)?,
                    binding.moe_preload_descriptor(layer as u32, 0, MoeMatrixRole::Up).map_err(binding_error)?,
                    binding.moe_preload_descriptor(layer as u32, 0, MoeMatrixRole::Down).map_err(binding_error)?];
                for (n, key) in keys.iter().enumerate() { charge[n] = cache.weight_layout(*key)?.map_or(key.bytes, |(_, bytes)| bytes); }
                layer_keys.push(keys);
                shared_keys.push(binding.moe_shared_preload_descriptors(layer as u32).map_err(binding_error)?);
            }
            let mut shared = cache_profile::SharedPermanentPool::new(shared_keys)?;
            shared.baseline = [baseline.hits, baseline.misses, baseline.read_bytes,
                baseline.upload_bytes, baseline.eviction_bytes];
            let remaining_main = cache_profile::remaining_shared_main(MAIN_LIMIT, shared.bytes)?;
            let mut totals = [0usize; 48];
            for (total, roles) in totals.iter_mut().zip(charges) {
                *total = roles.into_iter().try_fold(0usize, |n, v| n.checked_add(v)).ok_or(Error::Overflow)?;
            }
            let minimum = *totals.iter().min().ok_or(Error::InvalidDimension)?;
            let largest = *totals.iter().max().ok_or(Error::InvalidDimension)?;
            if minimum == 0 { return Err(Error::InvalidDimension); }
            let window_spill = profile_window_spill_with_floor(1usize << 30)?;
            let spill = window_spill.checked_add(largest).ok_or(Error::Overflow)?;
            // Metadata for even the largest possible selected prefix is charged BEFORE H2D.
            let maximum_count = cache_profile::learned_main_slot_bound(&charges, remaining_main)?
                .checked_add(shared.descriptor_count()).ok_or(Error::Overflow)?;
            cache.main.try_reserve(maximum_count.max(1 << 15)).map_err(|_| Error::InputAllocation)?;
            let main_slot_limit = cache.main.capacity();
            let mut selected = Vec::new();
            selected.try_reserve_exact(48 * 512).map_err(|_| Error::InputAllocation)?;
            selected.resize(48 * 512, false);
            let buckets = main_slot_limit.checked_mul(4).and_then(|n| n.checked_add(2))
                .map(|n| n / 3).ok_or(Error::Overflow)?;
            let map_bytes = buckets.checked_mul(std::mem::size_of::<(MoeWeightDescriptor, Entry<'ctx>)>() + 1)
                .and_then(|n| n.checked_add(16 + std::mem::size_of::<HashMap<MoeWeightDescriptor, Entry<'ctx>>>()))
                .ok_or(Error::Overflow)?;
            let metadata_bytes = profile.metadata_bytes()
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
            if metadata_bytes > HOST_CAP || maximum_count > main_slot_limit { return Err(Error::InputAllocation); }
            cache.learned_metadata_bytes = metadata_bytes;
            // Closed source/geometry was checked for every descriptor above. Only
            // full finite actual owned bytes from the same binding are uploaded.
            for layer in 0..48 {
                let keys = shared.quartet(layer)?;
                cache.preload_shared_quartet(binding, keys, spill, &mut shared)?;
            }
            if cache.main_bytes != shared.bytes || cache.main.len() != shared.descriptor_count()
                || cache.lru.as_ref().ok_or(Error::IdentityMismatch)?.len() != 0 {
                return Err(Error::IdentityMismatch);
            }
            // Actual owners now appear in both allocated_bytes and physical_free.
            // Subtract their bytes ONLY from the remaining main pool.
            let (free, _) = context.memory_info().map_err(driver_error)?;
            let plan = PrefixPlan::new_shared_with_storage(&profile, &charges, ProfileLimits {
                main_cap: remaining_main, allocated: context.allocated_bytes(),
                device_budget: context.budget_bytes(), physical_free: free,
                working_reserve: WORKING_RESERVE, window_spill,
            }, selected)?;
            let count = plan.prefix.checked_mul(3).ok_or(Error::Overflow)?;
            if count.checked_add(shared.descriptor_count()).is_none_or(|n| n > main_slot_limit) {
                return Err(Error::InputAllocation);
            }
            let expected_bytes = plan.charged_bytes.checked_add(shared.bytes).ok_or(Error::Overflow)?;
            let shared_bytes = shared.bytes as u64;
            cache.pinned = Some(PinnedPool { plan, loaded_matrices: 0, shared: Some(shared),
                #[cfg(test)] metadata_bytes, main_slot_limit,
                #[cfg(test)] fixed_resident_upload_bytes: baseline.upload_bytes,
                #[cfg(test)] fixed_resident_read_bytes: baseline.read_bytes,
                pinned_hits: 0, spill_hits: 0, spill_misses: 0,
                preload_read_bytes: shared_bytes, preload_upload_bytes: shared_bytes });
            let prefix = cache.pinned.as_ref().ok_or(Error::IdentityMismatch)?.plan.prefix;
            for &(layer, expert) in &profile.ordered_pairs()[..prefix] {
                let keys = [binding.moe_preload_descriptor(u32::from(layer), u32::from(expert), MoeMatrixRole::Gate).map_err(binding_error)?,
                    binding.moe_preload_descriptor(u32::from(layer), u32::from(expert), MoeMatrixRole::Up).map_err(binding_error)?,
                    binding.moe_preload_descriptor(u32::from(layer), u32::from(expert), MoeMatrixRole::Down).map_err(binding_error)?];
                let mut topology_keys = layer_keys[usize::from(layer)];
                for key in &mut topology_keys { key.expert = Some(u32::from(expert)); }
                if keys != topology_keys { return Err(Error::IdentityMismatch); }
                cache.preload_pinned_triplet(binding, keys)?;
            }
            if cache.main_bytes != expected_bytes || cache.spill_len()? != 0
                || cache.pinned.as_ref().is_none_or(|pool| pool.loaded_matrices != count) {
                return Err(Error::IdentityMismatch);
            }
            cache.pinned.as_mut().and_then(|pool| pool.shared.as_mut())
                .ok_or(Error::IdentityMismatch)?.finish_preload();
            // The same real owners are already complete. Seed the existing empty
            // metadata only; no source read, allocation or H2D occurs here.
            let shared = cache.pinned.as_ref().and_then(|pool| pool.shared.as_ref())
                .ok_or(Error::IdentityMismatch)?;
            for (key, entry) in &cache.main {
                let expected = cache.weight_layout(*key)?.map_or(key.bytes, |(_, charge)| charge);
                if entry.charged_bytes != expected || entry.age == 0 || entry.age > cache.age
                    || (key.expert.is_none() && !shared.contains(*key)) {
                    return Err(Error::IdentityMismatch);
                }
            }
            cache.lru.as_mut().ok_or(Error::IdentityMismatch)?.seed_existing(
                cache.age, cache.main.iter().filter(|(key, _)| !shared.contains(**key))
                    .map(|(key, entry)| (*key, entry.age)))?;
            cache.learned_main = true;
            if cache.lru.as_ref().ok_or(Error::IdentityMismatch)?.len() != cache.spill_len()? {
                return Err(Error::IdentityMismatch);
            }
            cache.validate(binding, context)
        })();
        if let Err(primary) = operation { let _ = cache.close(); return Err(primary); }
        Ok(cache)
    }
}

#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
impl MoeWeightCache<'_> {
    /// Actual current residency only; historical ranked prefix is not pinned now.
    pub(crate) fn learned_main_witness(&self, binding: &ModelBinding) -> Result<cache_profile::LearnedMainWitness> {
        self.validate(binding, self.context)?;
        if !self.learned_main { return Err(Error::IdentityMismatch); }
        let pool = self.pinned.as_ref().ok_or(Error::IdentityMismatch)?;
        let shared = pool.shared.as_ref().ok_or(Error::IdentityMismatch)?;
        let _ = self.shared_permanent_witness()?;
        let index = self.lru.as_ref().ok_or(Error::IdentityMismatch)?;
        let routed_matrices = index.matches_existing(self.age, self.main.iter()
            .filter(|(key, _)| !shared.contains(**key)).map(|(key, entry)| (*key, entry.age)))?;
        let mut routed_bytes = 0usize;
        let mut main_bytes = 0usize;
        for (key, entry) in &self.main {
            if entry.charged_bytes != self.weight_layout(*key)?.map_or(key.bytes, |(_, bytes)| bytes)
                || entry.age == 0 || entry.age > self.age {
                return Err(Error::IdentityMismatch);
            }
            main_bytes = main_bytes.checked_add(entry.charged_bytes).ok_or(Error::Overflow)?;
            if !shared.contains(*key) {
                if key.expert.is_none() { return Err(Error::IdentityMismatch); }
                routed_bytes = routed_bytes.checked_add(entry.charged_bytes).ok_or(Error::Overflow)?;
            }
        }
        if main_bytes != self.main_bytes || main_bytes > MAIN_LIMIT
            || routed_matrices != self.spill_len()? || self.main.len() > pool.main_slot_limit {
            return Err(Error::IdentityMismatch);
        }
        let metadata_bytes = self.learned_metadata_bytes;
        if metadata_bytes > HOST_CAP { return Err(Error::IdentityMismatch); }
        Ok(cache_profile::LearnedMainWitness { routed_matrices, routed_bytes,
            shared_matrices: shared.descriptor_count(), shared_bytes: shared.bytes,
            main_bytes, main_slot_limit: pool.main_slot_limit, metadata_bytes,
            historical_prefix: pool.plan.prefix, historical_routed_preload_bytes: pool.plan.charged_bytes,
            age: self.age })
    }
}

#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
impl<'ctx> MoeWeightCache<'ctx> {
    /// Authentic Strata frequency/slot policy, selected separately. Initial
    /// expert slots are raw native G/U/D owners; misses never enter old LRU.
    /// Root must wire actual route observation + verifier cadence + CPU miss
    /// producer before exposing this constructor in a serving identity.
    pub(crate) fn new_native_strata_adaptive_shared_permanent(
        binding: &ModelBinding, context: &'ctx Context<'ctx>, bytes: &[u8],
    ) -> Result<Self> {
        Self::native_strata_adaptive_source_transport(binding, context, bytes, false)
    }
    /// Separately selected direct-port constructor. Root must bind this policy
    /// into the operator digest and seal the fixed byte-copy PTX before Ready.
    pub(crate) fn new_native_strata_adaptive_shared_permanent_mapped(
        binding: &ModelBinding, context: &'ctx Context<'ctx>, bytes: &[u8],
    ) -> Result<Self> {
        Self::native_strata_adaptive_source_transport(binding, context, bytes, true)
    }
    fn native_strata_adaptive_source_transport(
        binding: &ModelBinding, context: &'ctx Context<'ctx>, bytes: &[u8], mapped: bool,
    ) -> Result<Self> {
        let profile = RankedProfile::parse(bytes, PROFILE_SHA)?;
        let mut cache = Self::new_native_integer_iq3_mmq_retained_mtp_kv_shared_tail_lru_with_prompt(binding, context, mapped)?;
        let operation = (|| {
            cache.validate(binding, context)?;
            let required = 46_612usize.checked_add(WORKING_RESERVE).ok_or(Error::Overflow)?;
            let (free, _) = context.memory_info().map_err(driver_error)?;
            if free < required || context.allocated_bytes().checked_add(required)
                .is_none_or(|n| n > context.budget_bytes()) { return Err(Error::InputAllocation); }
            cache.routed_resident = Some(Rc::new(super::RoutedResidentOwner::new(context)?));
            cache.admit_mtp_input_workspace(binding)?;
            let mut layer_keys = Vec::new();
            layer_keys.try_reserve_exact(48).map_err(|_| Error::InputAllocation)?;
            let mut shared_keys = Vec::new();
            shared_keys.try_reserve_exact(48).map_err(|_| Error::InputAllocation)?;
            let mut largest = 0usize;
            for layer in 0..48 {
                let keys = [
                    binding.moe_preload_descriptor(layer, 0, MoeMatrixRole::Gate).map_err(binding_error)?,
                    binding.moe_preload_descriptor(layer, 0, MoeMatrixRole::Up).map_err(binding_error)?,
                    binding.moe_preload_descriptor(layer, 0, MoeMatrixRole::Down).map_err(binding_error)?,
                ];
                largest = largest.max(keys.iter().try_fold(0usize, |n, k|
                    n.checked_add(k.bytes).ok_or(Error::Overflow))?);
                layer_keys.push(keys);
                shared_keys.push(binding.moe_shared_preload_descriptors(layer).map_err(binding_error)?);
            }
            let template: [[MoeWeightDescriptor; 3]; 48] = layer_keys.try_into()
                .map_err(|_| Error::InvalidDimension)?;
            // These are genuine whole owners allocated before PrefixPlan. Their
            // bytes are already in Context::allocated_bytes, charged once.
            cache.routed_outputs = Some(Rc::new(super::cache_routed_outputs::RoutedOutputBank::new(
                binding.identity(), context,
            )?));
            if cache.routed_outputs.as_ref().ok_or(Error::IdentityMismatch)?.allocated_bytes() != 37_273_600 {
                return Err(Error::IdentityMismatch);
            }
            let maximum = std::array::from_fn(|role| template.iter().map(|keys| keys[role].bytes).max().unwrap_or(0));
            cache.ephemeral_routed = Some(Rc::new(RefCell::new(if mapped {
                super::cache_ephemeral_routed::EphemeralRoutedOwner::new_mapped(binding,context,maximum,
                    super::cache_ephemeral_routed::MappedStageShape::Single16)?
            } else {
                super::cache_ephemeral_routed::EphemeralRoutedOwner::new(binding, context, maximum)?
            })));
            let ephemeral_charge = maximum.into_iter().try_fold(if mapped {36usize} else {0}, |n, b| n.checked_add(b).ok_or(Error::Overflow))?
                .checked_mul(if mapped {16} else {2}).ok_or(Error::Overflow)?;
            if cache.ephemeral_routed.as_ref().ok_or(Error::IdentityMismatch)?.try_borrow()
                .map_err(|_| Error::IdentityMismatch)?.allocated_bytes() != ephemeral_charge {
                return Err(Error::IdentityMismatch);
            }
            let mut shared = cache_profile::SharedPermanentPool::new(shared_keys)?;
            let baseline = cache.counters;
            shared.baseline = [baseline.hits, baseline.misses, baseline.read_bytes,
                baseline.upload_bytes, baseline.eviction_bytes];
            let remaining_main = cache_profile::remaining_shared_main(MAIN_LIMIT, shared.bytes)?;
            let window_spill = profile_window_spill_with_floor(1usize << 30)?;
            let spill = window_spill.checked_add(largest).ok_or(Error::Overflow)?;
            // Only the permanent192 descriptor map survives. No second routed
            // HashMap/LRU representation competes with the actual slot map.
            cache.main.try_reserve(shared.descriptor_count()).map_err(|_| Error::InputAllocation)?;
            let buckets = cache.main.capacity().checked_mul(4).and_then(|n| n.checked_add(2))
                .map(|n| n / 3).ok_or(Error::Overflow)?;
            let map_bytes = buckets.checked_mul(std::mem::size_of::<(MoeWeightDescriptor, Entry<'ctx>)>() + 1)
                .and_then(|n| n.checked_add(16 + std::mem::size_of::<HashMap<MoeWeightDescriptor, Entry<'ctx>>>()))
                .ok_or(Error::Overflow)?;
            let metadata = profile.metadata_bytes()
                .checked_add(shared.metadata_bytes()?)
                .and_then(|n| n.checked_add(cache.routed_outputs.as_ref()?.metadata_bytes()))
                .and_then(|n| n.checked_add(cache.ephemeral_routed.as_ref()?.try_borrow().ok()?.metadata_bytes()))
                .and_then(|n| n.checked_add(map_bytes))
                .and_then(|n| n.checked_add(cache.lru.as_ref()?.metadata_bytes().ok()?))
                .and_then(|n| n.checked_add(bytes.len())).ok_or(Error::Overflow)?;
            // Prove the COMPLETE adaptive allocation bound before first shared
            // H2D, not after the remaining physical memory became tight.
            let (free, _) = context.memory_info().map_err(driver_error)?;
            let before = cache_strata_adaptive::AdaptivePolicy::new(&profile, template,
                ProfileLimits { main_cap: remaining_main,
                    allocated: context.allocated_bytes().checked_add(shared.bytes).ok_or(Error::Overflow)?,
                    device_budget: context.budget_bytes(),
                    physical_free: free.checked_sub(shared.bytes).ok_or(Error::InputAllocation)?,
                    working_reserve: WORKING_RESERVE, window_spill })?;
            let adaptive_metadata = before.metadata_bytes()
                .checked_add(before.initial_slots().len() * std::mem::size_of::<Option<[DeviceBuffer<'ctx>; 3]>>())
                .and_then(|n| n.checked_add(cache_strata_adaptive::transfer_metadata_bound()))
                .and_then(|n| n.checked_add(metadata)).ok_or(Error::Overflow)?;
            if adaptive_metadata > HOST_CAP { return Err(Error::InputAllocation); }
            drop(before);
            // Persistent15-worker stacks/coordinator/fixed scratch belong to
            // the model source lifetime, not every request's CPU job budget.
            cpu_budget::admit_pool(binding, adaptive_metadata)?;
            let cpu = super::super::cpu_expert_miss::CpuMissWorkspace::new(binding, 15)
                .map_err(super::super::cpu_expert_miss::runtime_error)?;
            if cpu.workers() != 15 { return Err(Error::IdentityMismatch); }
            cache.cpu_miss = Some(Rc::new(RefCell::new(cpu)));
            for layer in 0..48 {
                cache.preload_shared_quartet(binding, shared.quartet(layer)?, spill, &mut shared)?;
            }
            if cache.main_bytes != shared.bytes || cache.main.len() != 192 { return Err(Error::IdentityMismatch); }
            shared.finish_preload();
            let (free, _) = context.memory_info().map_err(driver_error)?;
            let owner = cache_strata_adaptive::AdaptiveCache::preload(binding, context, &profile, template,
                ProfileLimits { main_cap: remaining_main, allocated: context.allocated_bytes(),
                    device_budget: context.budget_bytes(), physical_free: free,
                    working_reserve: WORKING_RESERVE, window_spill }, shared.bytes, metadata)?;
            let Some(main_bytes) = cache.main_bytes.checked_add(owner.charged_bytes()) else {
                let _ = owner.close(); return Err(Error::Overflow);
            };
            cache.adaptive_shared = Some(shared);
            cache.adaptive = Some(owner);
            cache.main_bytes = main_bytes;
            let shared = cache.strata_adaptive_shared_witness()?;
            if shared.descriptors != 192 || !shared.successful_bytes_reconcile {
                return Err(Error::IdentityMismatch);
            }
            cache.validate(binding, context)
        })();
        if let Err(primary) = operation { let _ = cache.close(); return Err(primary); }
        Ok(cache)
    }
}
