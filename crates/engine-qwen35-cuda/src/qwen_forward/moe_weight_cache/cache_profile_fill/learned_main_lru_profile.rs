//! Constructor of the MoE cache whose routed main tier is a learned LRU over the shared permanent pool: the preload
//! bytes are kept, routed residency is then learned from traffic. Also the witness and totals that check the actual
//! main entries against the byte limit and the slot bound.

#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
use super::profile_build::{ProfileFile, ProfileKind, ProfileRequest};
use super::{
    Context, Error, HOST_CAP, MAIN_LIMIT, ModelBinding, MoeWeightCache, PROFILE_SHA, RankedProfile, Result,
    cache_profile,
};

#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
impl<'ctx> MoeWeightCache<'ctx> {
    /// New policy only: keep genuine preload bytes, then learn routed main residency.
    pub(crate) fn new_profile_shared_permanent_learned_main_lru(
        binding: &ModelBinding,
        context: &'ctx Context<'ctx>,
        bytes: &[u8],
    ) -> Result<Self> {
        let profile = RankedProfile::parse(bytes, PROFILE_SHA)?;
        let mut cache =
            Self::new_native_integer_iq3_mmq_retained_mtp_kv_shared_tail_lru_with_prompt(binding, context, true)?;
        let file = ProfileFile { profile: &profile, size_bytes: bytes.len() };
        if let Err(primary) = cache.build_profile(binding, context, ProfileRequest { file, kind: ProfileKind::Learned })
        {
            let _ = cache.close();
            return Err(primary);
        }
        Ok(cache)
    }
}

#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
impl MoeWeightCache<'_> {
    fn learned_main_totals(&self, shared: &cache_profile::SharedPermanentPool) -> Result<(usize, usize)> {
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
        Ok((routed_bytes, main_bytes))
    }
    /// The residency totals and the learned metadata ceiling; returns the learned metadata bytes.
    fn check_learned_main(&self, main_bytes: usize, routed_matrices: usize, main_slot_limit: usize) -> Result<usize> {
        if main_bytes != self.main_bytes
            || main_bytes > MAIN_LIMIT
            || routed_matrices != self.spill_len()?
            || self.main.len() > main_slot_limit
        {
            return Err(Error::IdentityMismatch);
        }
        let metadata_bytes = self.learned_metadata_bytes;
        if metadata_bytes > HOST_CAP {
            return Err(Error::IdentityMismatch);
        }
        Ok(metadata_bytes)
    }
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
        let (routed_bytes, main_bytes) = self.learned_main_totals(shared)?;
        let metadata_bytes = self.check_learned_main(main_bytes, routed_matrices, pool.main_slot_limit)?;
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
