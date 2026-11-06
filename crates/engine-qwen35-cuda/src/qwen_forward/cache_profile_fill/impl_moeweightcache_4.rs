//! Moved out of the parent module by STRA-338: impl MoeWeightCache.

#[allow(unused_imports)]
use super::*;

#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
impl<'ctx> MoeWeightCache<'ctx> {
    /// Authentic Strata frequency/slot policy, selected separately. Initial
    /// expert slots are raw native G/U/D owners; misses never enter old LRU.
    /// Root must wire actual route observation + verifier cadence + CPU miss
    /// producer before exposing this constructor in a serving identity.
    pub(crate) fn new_native_strata_adaptive_shared_permanent(
        binding: &ModelBinding,
        context: &'ctx Context<'ctx>,
        bytes: &[u8],
    ) -> Result<Self> {
        Self::native_strata_adaptive_source_transport(binding, context, bytes, false)
    }
    /// Separately selected direct-port constructor. Root must bind this policy
    /// into the operator digest and seal the fixed byte-copy PTX before Ready.
    pub(crate) fn new_native_strata_adaptive_shared_permanent_mapped(
        binding: &ModelBinding,
        context: &'ctx Context<'ctx>,
        bytes: &[u8],
    ) -> Result<Self> {
        Self::native_strata_adaptive_source_transport(binding, context, bytes, true)
    }
    pub(super) fn native_strata_adaptive_source_transport(
        binding: &ModelBinding,
        context: &'ctx Context<'ctx>,
        bytes: &[u8],
        mapped: bool,
    ) -> Result<Self> {
        let profile = RankedProfile::parse(bytes, PROFILE_SHA)?;
        let mut cache =
            Self::new_native_integer_iq3_mmq_retained_mtp_kv_shared_tail_lru_with_prompt(binding, context, mapped)?;
        let operation = (|| {
            cache.validate(binding, context)?;
            let required = 46_612usize.checked_add(WORKING_RESERVE).ok_or(Error::Overflow)?;
            let (free, _) = context.memory_info().map_err(driver_error)?;
            if free < required
                || context.allocated_bytes().checked_add(required).is_none_or(|n| n > context.budget_bytes())
            {
                return Err(Error::InputAllocation);
            }
            cache.routed_resident = Some(Rc::new(super::super::RoutedResidentOwner::new(context)?));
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
                largest =
                    largest.max(keys.iter().try_fold(0usize, |n, k| n.checked_add(k.bytes).ok_or(Error::Overflow))?);
                layer_keys.push(keys);
                shared_keys.push(binding.moe_shared_preload_descriptors(layer).map_err(binding_error)?);
            }
            let template: [[MoeWeightDescriptor; 3]; 48] =
                layer_keys.try_into().map_err(|_| Error::InvalidDimension)?;
            // These are genuine whole owners allocated before PrefixPlan. Their
            // bytes are already in Context::allocated_bytes, charged once.
            cache.routed_outputs =
                Some(Rc::new(super::super::cache_routed_outputs::RoutedOutputBank::new(binding.identity(), context)?));
            if cache.routed_outputs.as_ref().ok_or(Error::IdentityMismatch)?.allocated_bytes() != 37_273_600 {
                return Err(Error::IdentityMismatch);
            }
            let maximum = std::array::from_fn(|role| template.iter().map(|keys| keys[role].bytes).max().unwrap_or(0));
            cache.ephemeral_routed = Some(Rc::new(RefCell::new(if mapped {
                super::super::cache_ephemeral_routed::EphemeralRoutedOwner::new_mapped(
                    binding,
                    context,
                    maximum,
                    super::super::cache_ephemeral_routed::MappedStageShape::Single16,
                )?
            } else {
                super::super::cache_ephemeral_routed::EphemeralRoutedOwner::new(binding, context, maximum)?
            })));
            let ephemeral_charge = maximum
                .into_iter()
                .try_fold(if mapped { 36usize } else { 0 }, |n, b| n.checked_add(b).ok_or(Error::Overflow))?
                .checked_mul(if mapped { 16 } else { 2 })
                .ok_or(Error::Overflow)?;
            if cache
                .ephemeral_routed
                .as_ref()
                .ok_or(Error::IdentityMismatch)?
                .try_borrow()
                .map_err(|_| Error::IdentityMismatch)?
                .allocated_bytes()
                != ephemeral_charge
            {
                return Err(Error::IdentityMismatch);
            }
            let mut shared = cache_profile::SharedPermanentPool::new(shared_keys)?;
            let baseline = cache.counters;
            shared.baseline =
                [baseline.hits, baseline.misses, baseline.read_bytes, baseline.upload_bytes, baseline.eviction_bytes];
            let remaining_main = cache_profile::remaining_shared_main(MAIN_LIMIT, shared.bytes)?;
            let window_spill = profile_window_spill_with_floor(1usize << 30)?;
            let spill = window_spill.checked_add(largest).ok_or(Error::Overflow)?;
            // Only the permanent192 descriptor map survives. No second routed
            // HashMap/LRU representation competes with the actual slot map.
            cache.main.try_reserve(shared.descriptor_count()).map_err(|_| Error::InputAllocation)?;
            let buckets = cache
                .main
                .capacity()
                .checked_mul(4)
                .and_then(|n| n.checked_add(2))
                .map(|n| n / 3)
                .ok_or(Error::Overflow)?;
            let map_bytes = buckets
                .checked_mul(std::mem::size_of::<(MoeWeightDescriptor, Entry<'ctx>)>() + 1)
                .and_then(|n| n.checked_add(16 + std::mem::size_of::<HashMap<MoeWeightDescriptor, Entry<'ctx>>>()))
                .ok_or(Error::Overflow)?;
            let metadata = profile
                .metadata_bytes()
                .checked_add(shared.metadata_bytes()?)
                .and_then(|n| n.checked_add(cache.routed_outputs.as_ref()?.metadata_bytes()))
                .and_then(|n| n.checked_add(cache.ephemeral_routed.as_ref()?.try_borrow().ok()?.metadata_bytes()))
                .and_then(|n| n.checked_add(map_bytes))
                .and_then(|n| n.checked_add(cache.lru.as_ref()?.metadata_bytes().ok()?))
                .and_then(|n| n.checked_add(bytes.len()))
                .ok_or(Error::Overflow)?;
            // Prove the COMPLETE adaptive allocation bound before first shared
            // H2D, not after the remaining physical memory became tight.
            let (free, _) = context.memory_info().map_err(driver_error)?;
            let before = cache_strata_adaptive::AdaptivePolicy::new(
                &profile,
                template,
                ProfileLimits {
                    main_cap: remaining_main,
                    allocated: context.allocated_bytes().checked_add(shared.bytes).ok_or(Error::Overflow)?,
                    device_budget: context.budget_bytes(),
                    physical_free: free.checked_sub(shared.bytes).ok_or(Error::InputAllocation)?,
                    working_reserve: WORKING_RESERVE,
                    window_spill,
                },
            )?;
            let adaptive_metadata = before
                .metadata_bytes()
                .checked_add(before.initial_slots().len() * std::mem::size_of::<Option<[DeviceBuffer<'ctx>; 3]>>())
                .and_then(|n| n.checked_add(cache_strata_adaptive::transfer_metadata_bound()))
                .and_then(|n| n.checked_add(metadata))
                .ok_or(Error::Overflow)?;
            if adaptive_metadata > HOST_CAP {
                return Err(Error::InputAllocation);
            }
            drop(before);
            // Persistent15-worker stacks/coordinator/fixed scratch belong to
            // the model source lifetime, not every request's CPU job budget.
            cpu_budget::admit_pool(binding, adaptive_metadata)?;
            let cpu = super::super::super::cpu_expert_miss::CpuMissWorkspace::new(binding, 15)
                .map_err(super::super::super::cpu_expert_miss::runtime_error)?;
            if cpu.workers() != 15 {
                return Err(Error::IdentityMismatch);
            }
            cache.cpu_miss = Some(Rc::new(RefCell::new(cpu)));
            for layer in 0..48 {
                cache.preload_shared_quartet(binding, shared.quartet(layer)?, spill, &mut shared)?;
            }
            if cache.main_bytes != shared.bytes || cache.main.len() != 192 {
                return Err(Error::IdentityMismatch);
            }
            shared.finish_preload();
            let (free, _) = context.memory_info().map_err(driver_error)?;
            let owner = cache_strata_adaptive::AdaptiveCache::preload(
                binding,
                context,
                &profile,
                template,
                ProfileLimits {
                    main_cap: remaining_main,
                    allocated: context.allocated_bytes(),
                    device_budget: context.budget_bytes(),
                    physical_free: free,
                    working_reserve: WORKING_RESERVE,
                    window_spill,
                },
                shared.bytes,
                metadata,
            )?;
            let Some(main_bytes) = cache.main_bytes.checked_add(owner.charged_bytes()) else {
                let _ = owner.close();
                return Err(Error::Overflow);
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
        if let Err(primary) = operation {
            let _ = cache.close();
            return Err(primary);
        }
        Ok(cache)
    }
}
