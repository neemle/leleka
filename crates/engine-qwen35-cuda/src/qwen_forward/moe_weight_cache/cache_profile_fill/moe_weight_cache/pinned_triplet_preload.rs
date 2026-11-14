//! Preload of one pinned routed expert triplet of the ranked profile: admit it against room and spill reserve, read
//! its three raw blocks from the binding, upload them (dual or mixed layout) and commit them as pinned main entries
//! with the traffic counters. Also the profile witness that reads those counters back for tests.

use super::{
    DeviceRef, EncodedWeight, Entry, Error, MAIN_LIMIT, ModelBinding, MoeWeightCache, MoeWeightDescriptor, Result,
    WORKING_RESERVE, binding_error, driver_error,
};
#[cfg(test)]
use super::ProfileWitness;
#[cfg(test)]
use super::PinnedPool;

/// Layouts, charges and the checked next counters of one pinned triplet upload.
#[derive(Clone, Copy)]
struct PinnedLayouts {
    layouts: [Option<(leleka_cuda_driver::MmqFormat, usize)>; 3],
    charges: [usize; 3],
    extra: usize,
}
/// The raw source blocks of one pinned triplet and the total number of bytes read for them.
struct PinnedSource<'a> {
    raw: &'a [Box<[u8]>; 3],
    read_bytes: usize,
}
struct PinnedAdmission {
    layouts: [Option<(leleka_cuda_driver::MmqFormat, usize)>; 3],
    charges: [usize; 3],
    extra: usize,
    next_bytes: usize,
    next_age: u64,
    next_loaded: usize,
}

impl<'ctx> MoeWeightCache<'ctx> {
    pub(in super::super) fn preload_pinned_triplet(
        &mut self,
        binding: &ModelBinding,
        keys: [MoeWeightDescriptor; 3],
    ) -> Result<()> {
        let admission = self.admit_pinned_triplet(&keys)?;
        let raw = [
            binding.moe_preload_block(keys[0]).map_err(binding_error)?,
            binding.moe_preload_block(keys[1]).map_err(binding_error)?,
            binding.moe_preload_block(keys[2]).map_err(binding_error)?,
        ];
        let read_bytes = raw.iter().try_fold(0usize, |n, b| n.checked_add(b.len())).ok_or(Error::Overflow)?;
        let mut owned: [Option<EncodedWeight<'ctx>>; 3] = std::array::from_fn(|_| None);
        if let Err(primary) = self.upload_pinned_triplet(&admission, &keys, &raw, &mut owned) {
            self.discard_owned(owned);
            return Err(primary);
        }
        self.commit_pinned_triplet(&admission, keys, owned, PinnedSource { raw: &raw, read_bytes });
        Ok(())
    }
    fn admit_pinned_triplet(&self, keys: &[MoeWeightDescriptor; 3]) -> Result<PinnedAdmission> {
        if keys.iter().any(|key| !self.is_pinned(*key) || self.main.contains_key(key)) {
            return Err(Error::IdentityMismatch);
        }
        let layouts = self.pinned_layouts(keys)?;
        let spill = self.pinned.as_ref().ok_or(Error::IdentityMismatch)?.plan.spill_reserve;
        self.check_pinned_room(layouts.extra, spill)?;
        self.pinned_admission(layouts)
    }
    fn pinned_layouts(&self, keys: &[MoeWeightDescriptor; 3]) -> Result<PinnedLayouts> {
        let layouts = [self.weight_layout(keys[0])?, self.weight_layout(keys[1])?, self.weight_layout(keys[2])?];
        let charges = std::array::from_fn::<_, 3, _>(|i| layouts[i].map_or(keys[i].bytes, |(_, n)| n));
        let extra = charges.iter().try_fold(0usize, |n, v| n.checked_add(*v)).ok_or(Error::Overflow)?;
        Ok(PinnedLayouts { layouts, charges, extra })
    }
    fn check_pinned_room(&self, extra: usize, spill: usize) -> Result<()> {
        // Requery real physical room for each upload, leaving the complete spill
        // allowance and working reserve intact. No eviction of already pinned owners.
        let (free, _) = self.context.memory_info().map_err(driver_error)?;
        let required = extra.checked_add(spill).and_then(|n| n.checked_add(WORKING_RESERVE)).ok_or(Error::Overflow)?;
        if required > free
            || self.context.allocated_bytes().checked_add(required).is_none_or(|n| n > self.context.budget_bytes())
            || self.main_bytes.checked_add(extra).and_then(|n| n.checked_add(spill)).is_none_or(|n| n > MAIN_LIMIT)
        {
            return Err(Error::InputAllocation);
        }
        Ok(())
    }
    fn pinned_admission(&self, found: PinnedLayouts) -> Result<PinnedAdmission> {
        let PinnedLayouts { layouts, charges, extra } = found;
        let next_bytes = self.main_bytes.checked_add(extra).ok_or(Error::Overflow)?;
        let next_age = self.age.checked_add(3).ok_or(Error::Overflow)?;
        let next_loaded = self
            .pinned
            .as_ref()
            .ok_or(Error::IdentityMismatch)?
            .loaded_matrices
            .checked_add(3)
            .ok_or(Error::Overflow)?;
        Ok(PinnedAdmission { layouts, charges, extra, next_bytes, next_age, next_loaded })
    }
    fn upload_pinned_triplet(
        &mut self,
        admission: &PinnedAdmission,
        keys: &[MoeWeightDescriptor; 3],
        raw: &[Box<[u8]>; 3],
        owned: &mut [Option<EncodedWeight<'ctx>>; 3],
    ) -> Result<()> {
        if let [Some((gate, _)), Some((up, _)), Some((down, _))] = admission.layouts {
            self.upload_dual_triplet([gate, up, down], admission.charges, raw, owned)
        } else {
            self.upload_mixed_triplet(admission, keys, raw, owned)
        }
    }
    fn upload_dual_triplet(
        &self,
        formats: [leleka_cuda_driver::MmqFormat; 3],
        charges: [usize; 3],
        raw: &[Box<[u8]>; 3],
        owned: &mut [Option<EncodedWeight<'ctx>>; 3],
    ) -> Result<()> {
        let owners = if self.original_prompt_mmq {
            self.context.mmq_original_weight_triplet(formats, [&raw[0], &raw[1], &raw[2]])
        } else {
            self.context.mmq_weight_triplet(formats, [&raw[0], &raw[1], &raw[2]])
        }
        .map_err(driver_error)?;
        if owners.iter().zip(charges).any(|(owner, charge)| owner.allocated_bytes() != charge) {
            for owner in owners.into_iter().rev() {
                if owner.close().is_err() {
                    self.failed.set(true);
                }
            }
            return Err(Error::IdentityMismatch);
        }
        for (i, owner) in owners.into_iter().enumerate() {
            owned[i] = Some(EncodedWeight::Dual(formats[i], owner));
        }
        Ok(())
    }
    fn upload_mixed_triplet(
        &mut self,
        admission: &PinnedAdmission,
        keys: &[MoeWeightDescriptor; 3],
        raw: &[Box<[u8]>; 3],
        owned: &mut [Option<EncodedWeight<'ctx>>; 3],
    ) -> Result<()> {
        for i in 0..3 {
            if raw[i].len() != keys[i].bytes {
                return Err(Error::InvalidDimension);
            }
            let weight = if let Some((format, expected)) = admission.layouts[i] {
                let owner = self.context.mmq_weights(format, &raw[i]).map_err(driver_error)?;
                if owner.allocated_bytes() != expected {
                    if owner.close().is_err() {
                        self.failed.set(true);
                    }
                    return Err(Error::IdentityMismatch);
                }
                EncodedWeight::Dual(format, owner)
            } else {
                // Original upload includes the same full encoded bytes.
                EncodedWeight::Raw(DeviceRef::from_buffer(self.upload(&raw[i])?))
            };
            owned[i] = Some(weight);
        }
        Ok(())
    }
    fn commit_pinned_triplet(
        &mut self,
        admission: &PinnedAdmission,
        keys: [MoeWeightDescriptor; 3],
        owned: [Option<EncodedWeight<'ctx>>; 3],
        source: PinnedSource<'_>,
    ) {
        let PinnedSource { raw, read_bytes } = source;
        let PinnedAdmission { layouts, charges, extra, next_bytes, next_age, next_loaded } = *admission;
        // Capacity, complete ownership, byte/age/count arithmetic checked above.
        // No fallible work or allocation follows the first triplet insertion.
        for (i, owner) in owned.into_iter().enumerate() {
            self.main.insert(
                keys[i],
                Entry { weight: owner.unwrap(), charged_bytes: charges[i], age: self.age + i as u64 + 1 },
            );
        }
        self.main_bytes = next_bytes;
        self.age = next_age;
        self.counters.misses = self.counters.misses.saturating_add(3);
        let pool = self.pinned.as_mut().unwrap();
        pool.loaded_matrices = next_loaded;
        pool.preload_read_bytes = pool.preload_read_bytes.saturating_add(read_bytes as u64);
        pool.preload_upload_bytes = pool.preload_upload_bytes.saturating_add(extra as u64);
        self.note_dual_traffic(&layouts, &charges, raw);
        for (key, charge) in keys.into_iter().zip(charges) {
            self.note_permanent_fill(key, key.bytes, charge);
        }
    }
    /// Raw uploads already update source/upload counters; Dual uploads do not.
    fn note_dual_traffic(
        &mut self,
        layouts: &[Option<(leleka_cuda_driver::MmqFormat, usize)>; 3],
        charges: &[usize; 3],
        raw: &[Box<[u8]>; 3],
    ) {
        for i in 0..3 {
            if layouts[i].is_some() {
                self.counters.read_bytes = self.counters.read_bytes.saturating_add(raw[i].len() as u64);
                self.counters.upload_bytes = self.counters.upload_bytes.saturating_add(charges[i] as u64);
            }
        }
    }
    #[cfg(test)]
    pub(crate) fn test_profile_witness(&self) -> Result<ProfileWitness> {
        let pool = self.pinned.as_ref().ok_or(Error::IdentityMismatch)?;
        if pool.loaded_matrices != pool.plan.prefix * 3 {
            return Err(Error::IdentityMismatch);
        }
        let (reads, uploads) = self.witness_post_preload_pair(pool)?;
        Ok(ProfileWitness {
            main_slot_limit: pool.main_slot_limit,
            fixed_resident_upload_bytes: pool.fixed_resident_upload_bytes,
            spill_bytes: self.witness_spill_bytes(pool)?,
            post_preload_read_bytes: reads,
            post_preload_upload_bytes: uploads,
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
    #[cfg(test)]
    fn witness_spill_bytes(&self, pool: &PinnedPool) -> Result<usize> {
        self.main_bytes
            .checked_sub(pool.plan.charged_bytes)
            .and_then(|n| n.checked_sub(pool.shared.as_ref().map_or(0, |shared| shared.bytes)))
            .ok_or(Error::IdentityMismatch)
    }
    #[cfg(test)]
    fn witness_post_preload_pair(&self, pool: &PinnedPool) -> Result<(u64, u64)> {
        let reads = Self::witness_post_preload(
            self.counters.read_bytes,
            pool.fixed_resident_read_bytes,
            pool.preload_read_bytes,
        )?;
        let uploads = Self::witness_post_preload(
            self.counters.upload_bytes,
            pool.fixed_resident_upload_bytes,
            pool.preload_upload_bytes,
        )?;
        Ok((reads, uploads))
    }
    #[cfg(test)]
    fn witness_post_preload(counter: u64, fixed: u64, preload: u64) -> Result<u64> {
        counter.checked_sub(fixed).and_then(|n| n.checked_sub(preload)).ok_or(Error::IdentityMismatch)
    }
}
