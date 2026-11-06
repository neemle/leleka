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
    pub(in super::super) fn profile_with_mtp_input(
        binding: &ModelBinding,
        context: &'ctx Context<'ctx>,
        bytes: &[u8],
        with_mtp_input: bool,
    ) -> Result<Self> {
        Self::profile_with_mtp_input_and_spill_floor(binding, context, bytes, with_mtp_input, 0)
    }
    // Only the separately named experimental factory supplies a nonzero floor.
    // Old constructors preserve their original complete-prefix policy via zero.
    pub(in super::super::super) fn profile_with_mtp_input_and_spill_floor(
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
}
