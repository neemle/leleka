//! The shared-permanent profile build behind the fixed-prefix and learned-main constructors (STRA-338 size:
//! extract-method only).

// Stays a glob on purpose: the file is at the 400-line limit and the explicit list would put it over.
use super::{
    Context, Entry, Error, HOST_CAP, HashMap, MAIN_LIMIT, ModelBinding, MoeMatrixRole, MoeWeightCache,
    MoeWeightDescriptor, PinnedPool, PrefixPlan, ProfileLimits, RankedProfile, Result, WORKING_RESERVE,
    WeightCacheCounters, binding_error, cache_profile, driver_error, profile_window_spill_with_floor,
};

/// Which sizing and seeding the profile build uses.
#[allow(dead_code)]
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum ProfileKind {
    /// Ranked prefix only: the pinned pool is the whole selection.
    Fixed,
    /// Genuine preload bytes first, then the routed main residency is learned.
    Learned,
}

/// The parsed ranked profile with the byte size of the file it came from, which is charged as host metadata.
#[derive(Clone, Copy)]
pub(super) struct ProfileFile<'a> {
    pub(super) profile: &'a RankedProfile,
    pub(super) size_bytes: usize,
}

/// A profile to build the shared-permanent cache from: the file and which sizing and seeding to use.
#[derive(Clone, Copy)]
pub(super) struct ProfileRequest<'a> {
    pub(super) file: ProfileFile<'a>,
    pub(super) kind: ProfileKind,
}

/// The shared permanent pool with the counters at the moment it was sized: what the pinned pool starts from.
struct SharedPoolSeed {
    pool: cache_profile::SharedPermanentPool,
    baseline: WeightCacheCounters,
}

/// The byte limits that bound the metadata slot count: what is left of the main pool, the spill reserve and the
/// smallest per-layer charge.
#[derive(Clone, Copy)]
struct MainPoolBounds {
    remaining_main: usize,
    spill: usize,
    minimum_layer_charge: usize,
}

type LayerKeys = Vec<[MoeWeightDescriptor; 3]>;
type SharedKeys = Vec<[MoeWeightDescriptor; 4]>;

/// The first-expert descriptors, shared descriptors and per-layer charges of every layer.
struct ProfileLayers {
    layer_keys: LayerKeys,
    shared_keys: SharedKeys,
    charges: [[usize; 3]; 48],
}

/// The spill window, main slot limit and host metadata the profile build is admitted against.
struct ProfileBudget {
    remaining_main: usize,
    window_spill: usize,
    spill: usize,
    main_slot_limit: usize,
    selected: Vec<bool>,
    metadata_bytes: usize,
}

impl<'ctx> MoeWeightCache<'ctx> {
    pub(super) fn build_profile(
        &mut self,
        binding: &ModelBinding,
        context: &'ctx Context<'ctx>,
        request: ProfileRequest<'_>,
    ) -> Result<()> {
        let ProfileRequest { file, kind } = request;
        let (layers, mut seed) = self.profile_open(binding, context)?;
        let budget = self.profile_budget(request, &layers, &seed.pool)?;
        if kind == ProfileKind::Learned {
            self.learned_metadata_bytes = budget.metadata_bytes;
        }
        // Closed source/geometry was checked for every descriptor above. Only
        // full finite actual owned bytes from the same binding are uploaded.
        self.profile_preload_shared(binding, &mut seed.pool, budget.spill)?;
        let expected_bytes = self.profile_pin(file.profile, &layers, seed, budget)?;
        self.profile_preload_pinned(binding, file.profile, &layers.layer_keys, expected_bytes)?;
        if kind == ProfileKind::Learned {
            self.seed_learned_main()?;
        }
        self.validate(binding, context)
    }

    /// Validate, admit the MTP input workspace and size the layers and the shared permanent pool.
    fn profile_open(
        &mut self,
        binding: &ModelBinding,
        context: &'ctx Context<'ctx>,
    ) -> Result<(ProfileLayers, SharedPoolSeed)> {
        self.validate(binding, context)?;
        self.admit_mtp_input_workspace(binding)?;
        let baseline = self.counters;
        let mut layers = self.profile_layers(binding)?;
        let mut shared = cache_profile::SharedPermanentPool::new(std::mem::take(&mut layers.shared_keys))?;
        shared.baseline =
            [baseline.hits, baseline.misses, baseline.read_bytes, baseline.upload_bytes, baseline.eviction_bytes];
        Ok((layers, SharedPoolSeed { pool: shared, baseline }))
    }

    fn profile_layers(&self, binding: &ModelBinding) -> Result<ProfileLayers> {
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
                charge[n] = self.weight_layout(*key)?.map_or(key.bytes, |(_, bytes)| bytes);
            }
            layer_keys.push(keys);
            shared_keys.push(binding.moe_shared_preload_descriptors(layer as u32).map_err(binding_error)?);
        }
        Ok(ProfileLayers { layer_keys, shared_keys, charges })
    }

    fn profile_budget(
        &mut self,
        request: ProfileRequest<'_>,
        layers: &ProfileLayers,
        shared: &cache_profile::SharedPermanentPool,
    ) -> Result<ProfileBudget> {
        let remaining_main = cache_profile::remaining_shared_main(MAIN_LIMIT, shared.bytes)?;
        let (minimum, largest) = charge_extremes(&layers.charges)?;
        let window_spill = profile_window_spill_with_floor(1usize << 30)?;
        let spill = window_spill.checked_add(largest).ok_or(Error::Overflow)?;
        // Metadata for even the largest possible selected prefix is charged BEFORE H2D.
        let bounds = MainPoolBounds { remaining_main, spill, minimum_layer_charge: minimum };
        let maximum_count = profile_maximum(request, &layers.charges, bounds, shared)?;
        self.main.try_reserve(maximum_count.max(1 << 15)).map_err(|_| Error::InputAllocation)?;
        let main_slot_limit = self.main.capacity();
        let selected = selected_flags()?;
        let metadata_bytes = self.profile_metadata(request, layers, shared, selected.capacity())?;
        check_budget(metadata_bytes, maximum_count, main_slot_limit)?;
        Ok(ProfileBudget { remaining_main, window_spill, spill, main_slot_limit, selected, metadata_bytes })
    }

    fn profile_metadata(
        &self,
        request: ProfileRequest<'_>,
        layers: &ProfileLayers,
        shared: &cache_profile::SharedPermanentPool,
        selected_capacity: usize,
    ) -> Result<usize> {
        let ProfileRequest { file: ProfileFile { profile, size_bytes }, kind } = request;
        let map_bytes = self.main_map_bytes()?;
        let learned_extra = if kind == ProfileKind::Learned {
            std::mem::size_of::<Self>() + std::mem::size_of::<[usize; 144]>()
        } else {
            0
        };
        profile
            .metadata_bytes()
            .checked_add(shared.metadata_bytes()?)
            .and_then(|n| n.checked_add(selected_capacity * std::mem::size_of::<bool>()))
            .and_then(|n| n.checked_add(std::mem::size_of::<PrefixPlan>()))
            .and_then(|n| n.checked_add(std::mem::size_of::<PinnedPool>()))
            .and_then(|n| n.checked_add(size_bytes))
            .and_then(|n| n.checked_add(layers.layer_keys.capacity() * std::mem::size_of::<[MoeWeightDescriptor; 3]>()))
            .and_then(|n| n.checked_add(self.lru.as_ref()?.metadata_bytes().ok()?))
            .and_then(|n| n.checked_add(map_bytes))
            .and_then(|n| n.checked_add(learned_extra))
            .ok_or(Error::Overflow)
    }

    fn main_map_bytes(&self) -> Result<usize> {
        let buckets = self.main.capacity().checked_mul(4).and_then(|n| n.checked_add(2)).map(|n| n / 3);
        buckets
            .ok_or(Error::Overflow)?
            .checked_mul(std::mem::size_of::<(MoeWeightDescriptor, Entry<'ctx>)>() + 1)
            .and_then(|n| n.checked_add(16 + std::mem::size_of::<HashMap<MoeWeightDescriptor, Entry<'ctx>>>()))
            .ok_or(Error::Overflow)
    }

    fn profile_preload_shared(
        &mut self,
        binding: &ModelBinding,
        shared: &mut cache_profile::SharedPermanentPool,
        spill: usize,
    ) -> Result<()> {
        for layer in 0..48 {
            let keys = shared.quartet(layer)?;
            self.preload_shared_quartet(binding, keys, spill, shared)?;
        }
        if self.main_bytes != shared.bytes
            || self.main.len() != shared.descriptor_count()
            || self.lru.as_ref().ok_or(Error::IdentityMismatch)?.len() != 0
        {
            return Err(Error::IdentityMismatch);
        }
        Ok(())
    }

    /// Actual owners now appear in both allocated_bytes and physical_free. Subtract their bytes ONLY from the
    /// remaining main pool. Returns the byte total the pinned preload must reach.
    fn profile_pin(
        &mut self,
        profile: &RankedProfile,
        layers: &ProfileLayers,
        seed: SharedPoolSeed,
        budget: ProfileBudget,
    ) -> Result<usize> {
        let SharedPoolSeed { pool: shared, baseline } = seed;
        let limits = profile_limits(self.context, budget.remaining_main, budget.window_spill)?;
        let plan = PrefixPlan::new_shared_with_storage(profile, &layers.charges, limits, budget.selected)?;
        let count = plan.prefix.checked_mul(3).ok_or(Error::Overflow)?;
        if count.checked_add(shared.descriptor_count()).is_none_or(|n| n > budget.main_slot_limit) {
            return Err(Error::InputAllocation);
        }
        let expected_bytes = plan.charged_bytes.checked_add(shared.bytes).ok_or(Error::Overflow)?;
        self.pinned = Some(pinned_pool(plan, shared, budget.main_slot_limit, budget.metadata_bytes, baseline));
        Ok(expected_bytes)
    }

    fn profile_preload_pinned(
        &mut self,
        binding: &ModelBinding,
        profile: &RankedProfile,
        layer_keys: &LayerKeys,
        expected_bytes: usize,
    ) -> Result<()> {
        let prefix = self.pinned.as_ref().ok_or(Error::IdentityMismatch)?.plan.prefix;
        let count = prefix.checked_mul(3).ok_or(Error::Overflow)?;
        for &(layer, expert) in &profile.ordered_pairs()[..prefix] {
            let keys = pinned_keys(binding, layer_keys, layer, expert)?;
            self.preload_pinned_triplet(binding, keys)?;
        }
        self.finish_pinned(expected_bytes, count)
    }

    fn finish_pinned(&mut self, expected_bytes: usize, count: usize) -> Result<()> {
        if self.main_bytes != expected_bytes
            || self.spill_len()? != 0
            || self.pinned.as_ref().is_none_or(|pool| pool.loaded_matrices != count)
        {
            return Err(Error::IdentityMismatch);
        }
        let shared = self.pinned.as_mut().and_then(|pool| pool.shared.as_mut());
        shared.ok_or(Error::IdentityMismatch)?.finish_preload();
        Ok(())
    }

    /// Every cached entry must carry its exact charge, a live age and, if unrouted, a shared permanent identity.
    fn check_main_entries(&self, shared: &cache_profile::SharedPermanentPool) -> Result<()> {
        for (key, entry) in &self.main {
            let expected = self.weight_layout(*key)?.map_or(key.bytes, |(_, charge)| charge);
            if entry.charged_bytes != expected
                || entry.age == 0
                || entry.age > self.age
                || (key.expert.is_none() && !shared.contains(*key))
            {
                return Err(Error::IdentityMismatch);
            }
        }
        Ok(())
    }

    /// The same real owners are already complete. Seed the existing empty metadata only; no source read, allocation
    /// or H2D occurs here.
    fn seed_learned_main(&mut self) -> Result<()> {
        let shared = self.pinned.as_ref().and_then(|pool| pool.shared.as_ref()).ok_or(Error::IdentityMismatch)?;
        self.check_main_entries(shared)?;
        let resident =
            self.main.iter().filter(|(key, _)| !shared.contains(**key)).map(|(key, entry)| (*key, entry.age));
        self.lru.as_mut().ok_or(Error::IdentityMismatch)?.seed_existing(self.age, resident)?;
        self.learned_main = true;
        if self.lru.as_ref().ok_or(Error::IdentityMismatch)?.len() != self.spill_len()? {
            return Err(Error::IdentityMismatch);
        }
        Ok(())
    }
}

fn check_budget(metadata_bytes: usize, maximum_count: usize, main_slot_limit: usize) -> Result<()> {
    if metadata_bytes > HOST_CAP || maximum_count > main_slot_limit {
        return Err(Error::InputAllocation);
    }
    Ok(())
}

fn selected_flags() -> Result<Vec<bool>> {
    let mut selected = Vec::new();
    selected.try_reserve_exact(48 * 512).map_err(|_| Error::InputAllocation)?;
    selected.resize(48 * 512, false);
    Ok(selected)
}

/// The smallest and largest per-layer charge; an empty layer is refused.
fn charge_extremes(charges: &[[usize; 3]; 48]) -> Result<(usize, usize)> {
    let mut totals = [0usize; 48];
    for (total, roles) in totals.iter_mut().zip(charges) {
        *total = roles.iter().try_fold(0usize, |n, v| n.checked_add(*v)).ok_or(Error::Overflow)?;
    }
    let minimum = *totals.iter().min().ok_or(Error::InvalidDimension)?;
    let largest = *totals.iter().max().ok_or(Error::InvalidDimension)?;
    if minimum == 0 {
        return Err(Error::InvalidDimension);
    }
    Ok((minimum, largest))
}

/// Metadata slot bound for the fixed prefix or the learned main residency, plus the shared descriptors.
fn profile_maximum(
    request: ProfileRequest<'_>,
    charges: &[[usize; 3]; 48],
    bounds: MainPoolBounds,
    shared: &cache_profile::SharedPermanentPool,
) -> Result<usize> {
    let ProfileRequest { file: ProfileFile { profile, .. }, kind } = request;
    let MainPoolBounds { remaining_main, spill, minimum_layer_charge: minimum } = bounds;
    if kind == ProfileKind::Learned {
        return cache_profile::learned_main_slot_bound(charges, remaining_main)?
            .checked_add(shared.descriptor_count())
            .ok_or(Error::Overflow);
    }
    remaining_main
        .checked_sub(spill)
        .ok_or(Error::InputAllocation)?
        .checked_div(minimum)
        .ok_or(Error::InvalidDimension)?
        .min(profile.ordered_pairs().len())
        .checked_mul(3)
        .and_then(|n| n.checked_add(shared.descriptor_count()))
        .ok_or(Error::Overflow)
}

/// The Gate/Up/Down descriptors of one pinned expert; they must equal the layer's topology with the expert filled in.
fn pinned_keys(
    binding: &ModelBinding,
    layer_keys: &LayerKeys,
    layer: u16,
    expert: u16,
) -> Result<[MoeWeightDescriptor; 3]> {
    let (layer32, expert32) = (u32::from(layer), u32::from(expert));
    let keys = [
        binding.moe_preload_descriptor(layer32, expert32, MoeMatrixRole::Gate).map_err(binding_error)?,
        binding.moe_preload_descriptor(layer32, expert32, MoeMatrixRole::Up).map_err(binding_error)?,
        binding.moe_preload_descriptor(layer32, expert32, MoeMatrixRole::Down).map_err(binding_error)?,
    ];
    let mut topology_keys = layer_keys[usize::from(layer)];
    for key in &mut topology_keys {
        key.expert = Some(expert32);
    }
    if keys != topology_keys {
        return Err(Error::IdentityMismatch);
    }
    Ok(keys)
}

fn profile_limits(context: &Context<'_>, remaining_main: usize, window_spill: usize) -> Result<ProfileLimits> {
    let (free, _) = context.memory_info().map_err(driver_error)?;
    Ok(ProfileLimits {
        main_cap: remaining_main,
        allocated: context.allocated_bytes(),
        device_budget: context.budget_bytes(),
        physical_free: free,
        working_reserve: WORKING_RESERVE,
        window_spill,
    })
}

#[cfg_attr(not(test), allow(unused_variables))]
fn pinned_pool(
    plan: PrefixPlan,
    shared: cache_profile::SharedPermanentPool,
    main_slot_limit: usize,
    metadata_bytes: usize,
    baseline: WeightCacheCounters,
) -> PinnedPool {
    let shared_bytes = shared.bytes as u64;
    PinnedPool {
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
    }
}
