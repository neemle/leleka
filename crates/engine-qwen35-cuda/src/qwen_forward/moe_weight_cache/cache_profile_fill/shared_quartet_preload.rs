//! Preload of the shared-expert quartets (gate, up, down, scalar) into the main tier of a profile with a shared
//! permanent pool: admission against room and spill, upload, then publication with no fallible step after the first
//! insert. Also the shared-pool witness that reconciles the traffic counters with actual residency.

#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
#[cfg(test)]
use super::profile_build::{ProfileFile, ProfileKind, ProfileRequest};
#[cfg(test)]
use super::{Context, PROFILE_SHA, RankedProfile};
use super::{
    DeviceRef, EncodedWeight, Entry, Error, MAIN_LIMIT, ModelBinding, MoeWeightCache, MoeWeightDescriptor, Result,
    WORKING_RESERVE, binding_error, cache_profile, driver_error,
};

/// The room a shared quartet upload must leave free: the spill allowance and the main pool size once the quartet is
/// inserted.
#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
#[derive(Clone, Copy)]
struct QuartetRoom {
    spill: usize,
    next_bytes: usize,
}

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
        let file = ProfileFile { profile: &profile, size_bytes: bytes.len() };
        if let Err(primary) = cache.build_profile(binding, context, ProfileRequest { file, kind: ProfileKind::Fixed }) {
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
        let (next_bytes, next_age) = self.admit_shared_quartet(binding, &keys, shared)?;
        let mut owned: [Option<EncodedWeight<'ctx>>; 4] = std::array::from_fn(|_| None);
        if let Err(primary) = self.upload_shared_quartet(binding, &keys, QuartetRoom { spill, next_bytes }, &mut owned)
        {
            self.discard_owned(owned);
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
    fn admit_shared_quartet(
        &self,
        binding: &ModelBinding,
        keys: &[MoeWeightDescriptor; 4],
        shared: &cache_profile::SharedPermanentPool,
    ) -> Result<(usize, u64)> {
        self.validate(binding, self.context)?;
        crate::qwen_forward::shared_expert_workspace::validate_descriptors(keys, binding.dims())?;
        if keys.iter().any(|key| !shared.contains(*key) || self.main.contains_key(key)) {
            return Err(Error::IdentityMismatch);
        }
        let extra = keys.iter().try_fold(0usize, |n, key| n.checked_add(key.bytes)).ok_or(Error::Overflow)?;
        let next_bytes = self.main_bytes.checked_add(extra).ok_or(Error::Overflow)?;
        let next_age = self.age.checked_add(4).ok_or(Error::Overflow)?;
        if self.main.len().checked_add(4).is_none_or(|n| n > self.main.capacity()) {
            return Err(Error::InputAllocation);
        }
        Ok((next_bytes, next_age))
    }
    fn upload_shared_quartet(
        &mut self,
        binding: &ModelBinding,
        keys: &[MoeWeightDescriptor; 4],
        room: QuartetRoom,
        owned: &mut [Option<EncodedWeight<'ctx>>; 4],
    ) -> Result<()> {
        let QuartetRoom { spill, next_bytes } = room;
        // Each role keeps its complete spill/headroom admission before source
        // read or allocation; no previous permanent weight may be evicted.
        for (index, key) in keys.iter().copied().enumerate() {
            self.check_shared_room(&keys[index..], spill, next_bytes)?;
            let raw = binding.moe_shared_preload_block(key).map_err(binding_error)?;
            if raw.len() != key.bytes {
                return Err(Error::InvalidDimension);
            }
            owned[index] = Some(EncodedWeight::Raw(DeviceRef::from_buffer(self.upload(&raw)?)));
        }
        Ok(())
    }
    fn check_shared_room(&self, remaining_keys: &[MoeWeightDescriptor], spill: usize, next_bytes: usize) -> Result<()> {
        let (free, _) = self.context.memory_info().map_err(driver_error)?;
        let remaining =
            remaining_keys.iter().try_fold(0usize, |n, key| n.checked_add(key.bytes)).ok_or(Error::Overflow)?;
        let required =
            remaining.checked_add(spill).and_then(|n| n.checked_add(WORKING_RESERVE)).ok_or(Error::Overflow)?;
        if required > free
            || self.context.allocated_bytes().checked_add(required).is_none_or(|n| n > self.context.budget_bytes())
            || next_bytes.checked_add(spill).is_none_or(|n| n > MAIN_LIMIT)
        {
            return Err(Error::InputAllocation);
        }
        Ok(())
    }
    /// Closes every owner built so far, newest first, and marks the cache failed on a close error or poison.
    pub(super) fn discard_owned<const N: usize>(&self, owned: [Option<EncodedWeight<'ctx>>; N]) {
        for owner in owned.into_iter().rev().flatten() {
            if owner.close().is_err() {
                self.failed.set(true);
            }
        }
        if self.context.is_poisoned() {
            self.failed.set(true);
        }
    }
    /// Closed bookkeeping witness; does not certify model arithmetic or Ready.
    pub(crate) fn shared_permanent_witness(&self) -> Result<cache_profile::SharedPermanentWitness> {
        let shared = self.pinned.as_ref().and_then(|pool| pool.shared.as_ref()).ok_or(Error::IdentityMismatch)?;
        self.shared_witness(shared)
    }
    /// Actual shared-only counters; raw adaptive slots have their own witness.
    pub(crate) fn strata_adaptive_shared_witness(&self) -> Result<cache_profile::SharedPermanentWitness> {
        let shared = self.adaptive_shared.as_ref().ok_or(Error::IdentityMismatch)?;
        self.shared_witness(shared)
    }
    fn shared_witness(
        &self,
        shared: &cache_profile::SharedPermanentPool,
    ) -> Result<cache_profile::SharedPermanentWitness> {
        if shared.descriptor_count() != 192
            || shared.roles[3..].iter().any(|role| role.evictions != 0 || role.eviction_bytes != 0)
        {
            return Err(Error::IdentityMismatch);
        }
        self.check_shared_resident(shared)?;
        let delta = self.shared_counter_delta(shared)?;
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
            successful_bytes_reconcile: Self::traffic_reconciles(shared, &delta)?,
        })
    }
    fn check_shared_resident(&self, shared: &cache_profile::SharedPermanentPool) -> Result<()> {
        for layer in 0..48 {
            for key in shared.quartet(layer)? {
                let entry = self.main.get(&key).ok_or(Error::IdentityMismatch)?;
                if entry.charged_bytes != key.bytes || !matches!(&entry.weight, EncodedWeight::Raw(_)) {
                    return Err(Error::IdentityMismatch);
                }
            }
        }
        Ok(())
    }
    fn shared_counter_delta(&self, shared: &cache_profile::SharedPermanentPool) -> Result<[u64; 5]> {
        let now = self.counters;
        let mut delta = [0u64; 5];
        for (index, (n, old)) in [now.hits, now.misses, now.read_bytes, now.upload_bytes, now.eviction_bytes]
            .into_iter()
            .zip(shared.baseline)
            .enumerate()
        {
            delta[index] = n.checked_sub(old).ok_or(Error::IdentityMismatch)?;
        }
        Ok(delta)
    }
    fn traffic_reconciles(shared: &cache_profile::SharedPermanentPool, delta: &[u64; 5]) -> Result<bool> {
        let sum = |f: fn(&cache_profile::RoleTraffic) -> u64| -> Result<u64> {
            shared.roles.iter().try_fold(0u64, |n, c| n.checked_add(f(c)).ok_or(Error::Overflow))
        };
        Ok(sum(|c| c.hits)? == delta[0]
            && sum(|c| c.fills)? == delta[1]
            && sum(|c| c.source_read_bytes)? == delta[2]
            && sum(|c| c.upload_bytes)? == delta[3]
            && sum(|c| c.eviction_bytes)? == delta[4])
    }
}
