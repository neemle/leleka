//! Constructors of the MoE cache for the ranked profile with the retained MTP KV and shared tail: derive the prefix
//! plan from the first-expert descriptors of every layer, reserve the one weight map under the metadata ceiling,
//! install the pinned pool and preload the ranked prefix. An MTP input or spill floor widens the window reserve.

use super::{
    Context, Entry, Error, HOST_CAP, HashMap, MAIN_LIMIT, ModelBinding, MoeMatrixRole, MoeWeightCache,
    MoeWeightDescriptor, PROFILE_SHA, PinnedPool, PrefixPlan, ProfileLimits, RankedProfile, Result, WORKING_RESERVE,
    binding_error, driver_error, profile_window_spill_with_floor,
};

/// Slot count and metadata ceiling proven when the weight map was reserved.
struct MapReservation {
    count: usize,
    main_slot_limit: usize,
    #[cfg(test)]
    metadata_bytes: usize,
}

/// The ranked profile and the sizing inputs of one fill.
struct ProfileFill<'a> {
    profile_len: usize,
    profile: &'a RankedProfile,
    with_mtp_input: bool,
    reusable_spill_floor: usize,
}

/// The descriptors of every layer's first expert and their layout charges.
type ProfileLayerKeys = (Vec<[MoeWeightDescriptor; 3]>, [[usize; 3]; 48]);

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
        let mut cache = Self::new_native_integer_iq3_mmq_retained_mtp_kv_shared_tail_lru(binding, context)?;
        let fill = ProfileFill { profile_len: bytes.len(), profile: &profile, with_mtp_input, reusable_spill_floor };
        let operation = cache.fill_ranked_profile(binding, context, &fill);
        if let Err(primary) = operation {
            let _ = cache.close();
            return Err(primary);
        }
        Ok(cache)
    }
    fn fill_ranked_profile(
        &mut self,
        binding: &ModelBinding,
        context: &'ctx Context<'ctx>,
        fill: &ProfileFill<'_>,
    ) -> Result<()> {
        let (profile, reusable_spill_floor) = (fill.profile, fill.reusable_spill_floor);
        self.validate(binding, context)?;
        if fill.with_mtp_input {
            self.admit_mtp_input_workspace(binding)?;
        }
        let (layer_keys, charges) = self.profile_layer_keys(binding)?;
        let plan = Self::profile_prefix_plan(context, profile, &charges, reusable_spill_floor)?;
        let reservation = self.reserve_profile_map(profile, &plan, fill.profile_len, layer_keys.capacity())?;
        let (expected_bytes, count) = (plan.charged_bytes, reservation.count);
        self.install_profile_pool(plan, reservation);
        self.preload_ranked_prefix(binding, profile, &layer_keys)?;
        self.check_profile_loaded(expected_bytes, count)?;
        self.validate(binding, context)
    }
    fn check_profile_loaded(&self, expected_bytes: usize, count: usize) -> Result<()> {
        if self.main_bytes != expected_bytes
            || self.spill_len()? != 0
            || self.pinned.as_ref().is_none_or(|pool| pool.loaded_matrices != count)
        {
            return Err(Error::IdentityMismatch);
        }
        Ok(())
    }
    /// The genuine bound tensor descriptors of every layer's first expert and their layout charges.
    fn profile_layer_keys(&self, binding: &ModelBinding) -> Result<ProfileLayerKeys> {
        let mut layer_keys = Vec::new();
        layer_keys.try_reserve_exact(48).map_err(|_| Error::InputAllocation)?;
        let mut charges = [[0usize; 3]; 48];
        for (layer, charge) in charges.iter_mut().enumerate() {
            let keys = [
                binding.moe_preload_descriptor(layer as u32, 0, MoeMatrixRole::Gate).map_err(binding_error)?,
                binding.moe_preload_descriptor(layer as u32, 0, MoeMatrixRole::Up).map_err(binding_error)?,
                binding.moe_preload_descriptor(layer as u32, 0, MoeMatrixRole::Down).map_err(binding_error)?,
            ];
            for (n, key) in keys.iter().enumerate() {
                charge[n] = self.weight_layout(*key)?.map_or(key.bytes, |(_, n)| n);
            }
            layer_keys.push(keys);
        }
        Ok((layer_keys, charges))
    }
    fn profile_prefix_plan(
        context: &Context<'_>,
        profile: &RankedProfile,
        charges: &[[usize; 3]; 48],
        reusable_spill_floor: usize,
    ) -> Result<PrefixPlan> {
        let (free, _) = context.memory_info().map_err(driver_error)?;
        // Max simultaneously live original native micro64 allocation set;
        // this exceeds the resident-MMQ packet peak. Weight triplet is separate.
        // PrefixPlan subtracts this additive floor from main, typed and
        // physical capacity. Its published spill_reserve is also rechecked
        // by every unchanged preload_pinned_triplet before real uploads.
        let window_spill = profile_window_spill_with_floor(reusable_spill_floor)?;
        PrefixPlan::new(
            profile,
            charges,
            ProfileLimits {
                main_cap: MAIN_LIMIT,
                allocated: context.allocated_bytes(),
                device_budget: context.budget_bytes(),
                physical_free: free,
                working_reserve: WORKING_RESERVE,
                window_spill,
            },
        )
    }
    /// Reserves the one weight map before any owner is published and checks the metadata ceiling.
    fn reserve_profile_map(
        &mut self,
        profile: &RankedProfile,
        plan: &PrefixPlan,
        profile_len: usize,
        layer_keys_capacity: usize,
    ) -> Result<MapReservation> {
        let metadata_base = self.profile_metadata_base(profile, plan, profile_len, layer_keys_capacity)?;
        let count = plan.prefix.checked_mul(3).ok_or(Error::Overflow)?;
        // One weight map, allocated before publishing any owner. A 2^15
        // request fits every real complete prefix allowed by the 24GiB
        // cap (smallest admitted triplet is >1.5MB). Actual capacity is
        // rechecked rather than assumed, and bounds all later spill inserts.
        self.main.try_reserve(count.max(1 << 15)).map_err(|_| Error::InputAllocation)?;
        let main_slot_limit = self.main.capacity();
        let map_bytes = Self::map_metadata_bytes(main_slot_limit)?;
        let metadata_bytes = metadata_base.checked_add(map_bytes).ok_or(Error::Overflow)?;
        if metadata_bytes > HOST_CAP || count > main_slot_limit {
            return Err(Error::InputAllocation);
        }
        Ok(MapReservation {
            count,
            main_slot_limit,
            #[cfg(test)]
            metadata_bytes,
        })
    }
    fn profile_metadata_base(
        &self,
        profile: &RankedProfile,
        plan: &PrefixPlan,
        profile_len: usize,
        layer_keys_capacity: usize,
    ) -> Result<usize> {
        profile
            .metadata_bytes()
            .checked_add(plan.metadata_bytes())
            .and_then(|n| n.checked_add(profile_len))
            .and_then(|n| n.checked_add(std::mem::size_of::<PinnedPool>()))
            .and_then(|n| n.checked_add(layer_keys_capacity * std::mem::size_of::<[MoeWeightDescriptor; 3]>()))
            .and_then(|n| n.checked_add(self.lru.as_ref()?.metadata_bytes().ok()?))
            .ok_or(Error::Overflow)
    }
    fn map_metadata_bytes(main_slot_limit: usize) -> Result<usize> {
        // Current pinned Rust std HashMap uses 7/8 load factor. 4/3 of
        // reported capacity conservatively covers buckets, plus controls
        // and the extra SIMD control group. This includes real owner tuples.
        let buckets =
            main_slot_limit.checked_mul(4).and_then(|n| n.checked_add(2)).map(|n| n / 3).ok_or(Error::Overflow)?;
        buckets
            .checked_mul(std::mem::size_of::<(MoeWeightDescriptor, Entry<'ctx>)>() + 1)
            .and_then(|n| n.checked_add(16 + std::mem::size_of::<HashMap<MoeWeightDescriptor, Entry<'ctx>>>()))
            .ok_or(Error::Overflow)
    }
    fn install_profile_pool(&mut self, plan: PrefixPlan, reservation: MapReservation) {
        self.pinned = Some(PinnedPool {
            plan,
            loaded_matrices: 0,
            shared: None,
            #[cfg(test)]
            metadata_bytes: reservation.metadata_bytes,
            main_slot_limit: reservation.main_slot_limit,
            #[cfg(test)]
            fixed_resident_upload_bytes: self.counters.upload_bytes,
            #[cfg(test)]
            fixed_resident_read_bytes: self.counters.read_bytes,
            pinned_hits: 0,
            spill_hits: 0,
            spill_misses: 0,
            preload_read_bytes: 0,
            preload_upload_bytes: 0,
        });
    }
    fn preload_ranked_prefix(
        &mut self,
        binding: &ModelBinding,
        profile: &RankedProfile,
        layer_keys: &[[MoeWeightDescriptor; 3]],
    ) -> Result<()> {
        let prefix = self.pinned.as_ref().ok_or(Error::IdentityMismatch)?.plan.prefix;
        for &(layer, expert) in &profile.ordered_pairs()[..prefix] {
            // Re-admit each actual expert source before reading any matrix.
            let keys = ranked_keys(binding, layer, expert)?;
            let mut topology_keys = layer_keys[usize::from(layer)];
            for key in &mut topology_keys {
                key.expert = Some(u32::from(expert));
            }
            if keys != topology_keys {
                return Err(Error::IdentityMismatch);
            }
            self.preload_pinned_triplet(binding, keys)?;
        }
        Ok(())
    }
}

fn ranked_keys(binding: &ModelBinding, layer: u16, expert: u16) -> Result<[MoeWeightDescriptor; 3]> {
    let key = |role| binding.moe_preload_descriptor(u32::from(layer), u32::from(expert), role).map_err(binding_error);
    Ok([key(MoeMatrixRole::Gate)?, key(MoeMatrixRole::Up)?, key(MoeMatrixRole::Down)?])
}
