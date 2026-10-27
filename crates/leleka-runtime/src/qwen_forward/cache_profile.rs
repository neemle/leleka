//! Private experimental metadata. Neither a route nor a device-weight certificate.
use super::{Error, Result};
use sha2::{Digest, Sha256};

const LAYERS: usize = 48;
const EXPERTS: usize = 512;
const PAIRS: usize = LAYERS * EXPERTS;
pub(super) const HOST_CAP: usize = 16 * 1024 * 1024;
pub(super) const PROFILE_SHA: [u8; 32] = [
    0x8f, 0x59, 0xb4, 0xaa, 0x88, 0x73, 0x20, 0x9d, 0xff, 0x11, 0xc1, 0x1e, 0x37, 0xbc, 0xda, 0x95,
    0x29, 0xa1, 0x33, 0x5b, 0x72, 0x4a, 0x1a, 0xfe, 0xea, 0x37, 0xbf, 0x63, 0x88, 0x97, 0x5b, 0xaf,
];
pub(super) struct RankedProfile {
    pairs: Vec<(u16, u16)>,
}
impl RankedProfile {
    pub(super) fn parse(bytes: &[u8], expected_sha: [u8; 32]) -> Result<Self> {
        const BASE: usize = 24 + PAIRS * 4;
        if !matches!(bytes.len(), BASE | 196_632)
            || bytes[..4] != *b"STRP"
            || [1, 48, 512, 24_576, 24_576]
                .into_iter()
                .enumerate()
                .any(|(i, value)| {
                    let p = 4 + i * 4;
                    u32::from_le_bytes(bytes[p..p + 4].try_into().unwrap()) != value
                })
            || Sha256::digest(bytes).as_slice() != expected_sha
        {
            return Err(Error::IdentityMismatch);
        }
        let mut pairs = Vec::new();
        pairs
            .try_reserve_exact(PAIRS)
            .map_err(|_| Error::InputAllocation)?;
        let mut seen = [false; PAIRS];
        for (rank, b) in bytes[24..BASE].as_chunks::<4>().0.iter().enumerate() {
            let layer = u16::from_le_bytes([b[0], b[1]]);
            let expert = u16::from_le_bytes([b[2], b[3]]);
            if usize::from(layer) >= LAYERS || usize::from(expert) >= EXPERTS {
                return Err(Error::InvalidDimension);
            }
            let cell = usize::from(layer) * EXPERTS + usize::from(expert);
            if seen[cell] {
                return Err(Error::IdentityMismatch);
            }
            seen[cell] = true;
            if bytes.len() != BASE {
                let p = BASE + cell * 4;
                if i32::from_le_bytes(bytes[p..p + 4].try_into().unwrap()) != rank as i32 {
                    return Err(Error::IdentityMismatch);
                }
            }
            pairs.push((layer, expert));
        }
        let owner = Self { pairs };
        if owner.metadata_bytes() > HOST_CAP {
            return Err(Error::InputAllocation);
        }
        Ok(owner)
    }
    pub(super) fn ordered_pairs(&self) -> &[(u16, u16)] {
        &self.pairs
    }
    pub(super) fn metadata_bytes(&self) -> usize {
        self.pairs.capacity() * std::mem::size_of::<(u16, u16)>() + std::mem::size_of::<Self>()
    }
}
#[derive(Clone, Copy)]
pub(super) struct ProfileLimits {
    pub(super) main_cap: usize,
    pub(super) allocated: usize,
    pub(super) device_budget: usize,
    pub(super) physical_free: usize,
    pub(super) working_reserve: usize,
    pub(super) window_spill: usize,
}
pub(super) struct PrefixPlan {
    pub(super) prefix: usize,
    pub(super) charged_bytes: usize,
    pub(super) spill_reserve: usize,
    #[cfg(test)]
    pub(super) largest_triplet: usize,
    selected: Vec<bool>,
}
impl PrefixPlan {
    /// A whole expert prefix, never a partially pinned Gate/Up/Down triplet.
    /// Window live storage + worst missing triplet + working reserve are additive.
    pub(super) fn new(
        profile: &RankedProfile,
        charges: &[[usize; 3]; 48],
        limits: ProfileLimits,
    ) -> Result<Self> {
        let mut totals = [0usize; LAYERS];
        for (total, roles) in totals.iter_mut().zip(charges) {
            if roles.contains(&0) {
                return Err(Error::InvalidDimension);
            }
            *total = roles
                .iter()
                .try_fold(0usize, |v, n| v.checked_add(*n))
                .ok_or(Error::Overflow)?;
        }
        let largest_triplet = *totals.iter().max().ok_or(Error::InvalidDimension)?;
        let spill_reserve = limits
            .window_spill
            .checked_add(largest_triplet)
            .ok_or(Error::Overflow)?;
        let external = spill_reserve
            .checked_add(limits.working_reserve)
            .ok_or(Error::Overflow)?;
        let capacity = limits
            .main_cap
            .checked_sub(spill_reserve)
            .and_then(|main| {
                limits
                    .device_budget
                    .checked_sub(limits.allocated)
                    .and_then(|v| v.checked_sub(external))
                    .map(|typed| main.min(typed))
            })
            .and_then(|typed| {
                limits
                    .physical_free
                    .checked_sub(external)
                    .map(|free| typed.min(free))
            })
            .ok_or(Error::InputAllocation)?;
        let mut selected = Vec::new();
        selected
            .try_reserve_exact(PAIRS)
            .map_err(|_| Error::InputAllocation)?;
        selected.resize(PAIRS, false);
        if profile
            .metadata_bytes()
            .checked_add(selected.capacity() * std::mem::size_of::<bool>())
            .is_none_or(|n| n > HOST_CAP)
        {
            return Err(Error::InputAllocation);
        }
        let mut charged_bytes = 0usize;
        let mut prefix = 0;
        for &(layer, expert) in profile.ordered_pairs() {
            let next = charged_bytes
                .checked_add(totals[usize::from(layer)])
                .ok_or(Error::Overflow)?;
            if next > capacity {
                break;
            }
            selected[usize::from(layer) * EXPERTS + usize::from(expert)] = true;
            charged_bytes = next;
            prefix += 1;
        }
        if prefix == 0 {
            return Err(Error::InputAllocation);
        }
        Ok(Self {
            prefix,
            charged_bytes,
            spill_reserve,
            #[cfg(test)]
            largest_triplet,
            selected,
        })
    }
    pub(super) fn new_shared_with_storage(
        profile: &RankedProfile,
        charges: &[[usize; 3]; 48],
        limits: ProfileLimits,
        mut selected: Vec<bool>,
    ) -> Result<Self> {
        let mut totals = [0usize; LAYERS];
        for (total, roles) in totals.iter_mut().zip(charges) {
            if roles.contains(&0) {
                return Err(Error::InvalidDimension);
            }
            *total = roles
                .iter()
                .try_fold(0usize, |v, n| v.checked_add(*n))
                .ok_or(Error::Overflow)?;
        }
        let largest_triplet = *totals.iter().max().ok_or(Error::InvalidDimension)?;
        let spill_reserve = limits
            .window_spill
            .checked_add(largest_triplet)
            .ok_or(Error::Overflow)?;
        let external = spill_reserve
            .checked_add(limits.working_reserve)
            .ok_or(Error::Overflow)?;
        let capacity = limits
            .main_cap
            .checked_sub(spill_reserve)
            .and_then(|main| {
                limits
                    .device_budget
                    .checked_sub(limits.allocated)
                    .and_then(|v| v.checked_sub(external))
                    .map(|typed| main.min(typed))
            })
            .and_then(|typed| {
                limits
                    .physical_free
                    .checked_sub(external)
                    .map(|free| typed.min(free))
            })
            .ok_or(Error::InputAllocation)?;
        if selected.len() != PAIRS || selected.iter().any(|value| *value) {
            return Err(Error::IdentityMismatch);
        }
        if profile
            .metadata_bytes()
            .checked_add(selected.capacity() * std::mem::size_of::<bool>())
            .is_none_or(|n| n > HOST_CAP)
        {
            return Err(Error::InputAllocation);
        }
        let mut charged_bytes = 0usize;
        let mut prefix = 0;
        for &(layer, expert) in profile.ordered_pairs() {
            let next = charged_bytes
                .checked_add(totals[usize::from(layer)])
                .ok_or(Error::Overflow)?;
            if next > capacity {
                break;
            }
            selected[usize::from(layer) * EXPERTS + usize::from(expert)] = true;
            charged_bytes = next;
            prefix += 1;
        }
        if prefix == 0 {
            return Err(Error::InputAllocation);
        }
        Ok(Self {
            prefix,
            charged_bytes,
            spill_reserve,
            #[cfg(test)]
            largest_triplet,
            selected,
        })
    }
    pub(super) fn contains(&self, layer: u32, expert: Option<u32>, role: u8) -> bool {
        layer < 48
            && role < 3
            && expert
                .is_some_and(|e| e < 512 && self.selected[layer as usize * EXPERTS + e as usize])
    }
    pub(super) fn metadata_bytes(&self) -> usize {
        self.selected.capacity() * std::mem::size_of::<bool>() + std::mem::size_of::<Self>()
    }
}
pub(super) struct PinnedPool {
    pub(super) plan: PrefixPlan,
    pub(super) loaded_matrices: usize,
    pub(super) shared: Option<SharedPermanentPool>,
    #[cfg(test)]
    pub(super) metadata_bytes: usize,
    pub(super) main_slot_limit: usize,
    #[cfg(test)]
    pub(super) fixed_resident_upload_bytes: u64,
    #[cfg(test)]
    pub(super) fixed_resident_read_bytes: u64,
    pub(super) pinned_hits: u64,
    pub(super) spill_hits: u64,
    pub(super) spill_misses: u64,
    pub(super) preload_read_bytes: u64,
    pub(super) preload_upload_bytes: u64,
}

#[cfg(test)]
#[derive(Clone, Copy)]
pub(crate) struct ProfileWitness {
    pub(crate) main_slot_limit: usize,
    pub(crate) fixed_resident_upload_bytes: u64,
    pub(crate) spill_bytes: usize,
    pub(crate) post_preload_read_bytes: u64,
    pub(crate) post_preload_upload_bytes: u64,
    pub(crate) prefix: usize,
    pub(crate) pinned_bytes: usize,
    pub(crate) spill_reserve: usize,
    pub(crate) largest_triplet: usize,
    pub(crate) metadata_bytes: usize,
    pub(crate) pinned_hits: u64,
    pub(crate) spill_hits: u64,
    pub(crate) spill_misses: u64,
    pub(crate) preload_read_bytes: u64,
    pub(crate) preload_upload_bytes: u64,
}

#[cfg(test)]
#[path = "cache_profile_sdet.rs"]
mod sdet;

// Genuine descriptor list supplied only by the separate bound constructor.
use crate::model_binding::qwen4exp_input::MoeWeightDescriptor;
pub(super) const SHARED_MAX_BYTES: usize = 212_828_160;
#[derive(Default, Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct RoleTraffic {
    pub(crate) hits: u64,
    pub(crate) fills: u64,
    pub(crate) source_read_bytes: u64,
    pub(crate) upload_bytes: u64,
    pub(crate) evictions: u64,
    pub(crate) eviction_bytes: u64,
}
#[derive(Clone, Copy, Debug)]
pub(crate) struct SharedPermanentWitness {
    pub(crate) descriptors: usize,
    pub(crate) bytes: usize,
    /// Routed Gate/Up/Down, then shared Gate/Up/Down/scalar.
    pub(crate) roles: [RoleTraffic; 7],
    pub(crate) preload_roles: [RoleTraffic; 7],
    pub(crate) request_roles: [RoleTraffic; 7],
    pub(crate) inclusive_hits: u64,
    pub(crate) inclusive_misses: u64,
    pub(crate) inclusive_source_read_bytes: u64,
    pub(crate) inclusive_upload_bytes: u64,
    pub(crate) inclusive_eviction_bytes: u64,
    pub(crate) successful_bytes_reconcile: bool,
}
pub(super) struct SharedPermanentPool {
    descriptors: Vec<[MoeWeightDescriptor; 4]>,
    pub(super) bytes: usize,
    pub(super) roles: [RoleTraffic; 7],
    pub(super) preload_roles: [RoleTraffic; 7],
    pub(super) baseline: [u64; 5],
}
impl SharedPermanentPool {
    pub(super) fn new(descriptors: Vec<[MoeWeightDescriptor; 4]>) -> Result<Self> {
        if descriptors.len() != LAYERS { return Err(Error::InvalidDimension); }
        let mut bytes = 0usize;
        for (layer, keys) in descriptors.iter().enumerate() {
            super::super::shared_expert_workspace::validate_descriptors(keys)?;
            if keys.iter().any(|key| key.layer as usize != layer) {
                return Err(Error::IdentityMismatch);
            }
            for key in keys { bytes = bytes.checked_add(key.bytes).ok_or(Error::Overflow)?; }
        }
        if bytes > SHARED_MAX_BYTES { return Err(Error::InputAllocation); }
        Ok(Self { descriptors, bytes, roles: [RoleTraffic::default(); 7],
            preload_roles: [RoleTraffic::default(); 7], baseline: [0; 5] })
    }
    pub(super) fn contains(&self, key: MoeWeightDescriptor) -> bool {
        key.expert.is_none() && key.role < 4 && self.descriptors
            .get(key.layer as usize).is_some_and(|keys| keys[usize::from(key.role)] == key)
    }
    pub(super) fn quartet(&self, layer: usize) -> Result<[MoeWeightDescriptor; 4]> {
        self.descriptors.get(layer).copied().ok_or(Error::IdentityMismatch)
    }
    pub(super) fn descriptor_count(&self) -> usize { self.descriptors.len() * 4 }
    pub(super) fn metadata_bytes(&self) -> Result<usize> {
        self.descriptors.capacity().checked_mul(std::mem::size_of::<[MoeWeightDescriptor; 4]>())
            .and_then(|n| n.checked_add(std::mem::size_of::<Self>())).ok_or(Error::Overflow)
    }
    fn role(&self, key: MoeWeightDescriptor) -> Option<usize> {
        if key.expert.is_some_and(|expert| expert < 512) && key.layer < 48 && key.role < 3 {
            Some(usize::from(key.role))
        } else if self.contains(key) { Some(3 + usize::from(key.role)) } else { None }
    }
    pub(super) fn hit(&mut self, key: MoeWeightDescriptor) {
        if let Some(role) = self.role(key) { self.roles[role].hits = self.roles[role].hits.saturating_add(1); }
    }
    pub(super) fn fill(&mut self, key: MoeWeightDescriptor, read: usize, upload: usize) {
        if let Some(role) = self.role(key) {
            let c = &mut self.roles[role];
            c.fills = c.fills.saturating_add(1);
            c.source_read_bytes = c.source_read_bytes.saturating_add(read as u64);
            c.upload_bytes = c.upload_bytes.saturating_add(upload as u64);
        }
    }
    pub(super) fn evict(&mut self, key: MoeWeightDescriptor, bytes: usize) {
        if let Some(role) = self.role(key) {
            let c = &mut self.roles[role];
            c.evictions = c.evictions.saturating_add(1);
            c.eviction_bytes = c.eviction_bytes.saturating_add(bytes as u64);
        }
    }
    pub(super) fn finish_preload(&mut self) { self.preload_roles = self.roles; }
    pub(super) fn request_roles(&self) -> Result<[RoleTraffic; 7]> {
        let mut output = [RoleTraffic::default(); 7];
        for (i, out) in output.iter_mut().enumerate() {
            let now = self.roles[i]; let old = self.preload_roles[i];
            *out = RoleTraffic {
                hits: now.hits.checked_sub(old.hits).ok_or(Error::IdentityMismatch)?,
                fills: now.fills.checked_sub(old.fills).ok_or(Error::IdentityMismatch)?,
                source_read_bytes: now.source_read_bytes.checked_sub(old.source_read_bytes).ok_or(Error::IdentityMismatch)?,
                upload_bytes: now.upload_bytes.checked_sub(old.upload_bytes).ok_or(Error::IdentityMismatch)?,
                evictions: now.evictions.checked_sub(old.evictions).ok_or(Error::IdentityMismatch)?,
                eviction_bytes: now.eviction_bytes.checked_sub(old.eviction_bytes).ok_or(Error::IdentityMismatch)?,
            };
        }
        Ok(output)
    }
}
#[cfg(test)]
#[path = "cache_shared_permanent_sdet.rs"]
mod shared_permanent_sdet;

// Only MAIN is reduced here: caller's post-upload typed/free values are actual.
pub(super) fn remaining_shared_main(main: usize, shared: usize) -> Result<usize> {
    if shared == 0 || shared > SHARED_MAX_BYTES { return Err(Error::InvalidDimension); }
    main.checked_sub(shared).ok_or(Error::InputAllocation)
}

/// Exact upper cardinality for per-matrix mixed residency under actual charges.
/// Every layer/role has only 512 possible expert keys; no phantom minimum family.
pub(super) fn learned_main_slot_bound(charges: &[[usize; 3]; 48], main: usize) -> Result<usize> {
    let mut roles = [0usize; 144];
    for (slot, charge) in roles.iter_mut().zip(charges.iter().flatten()) {
        if *charge == 0 { return Err(Error::InvalidDimension); }
        *slot = *charge;
    }
    roles.sort_unstable();
    let mut remaining = main;
    let mut count = 0usize;
    for charge in roles {
        let fits = (remaining / charge).min(512);
        count = count.checked_add(fits).ok_or(Error::Overflow)?;
        remaining = remaining.checked_sub(fits.checked_mul(charge).ok_or(Error::Overflow)?)
            .ok_or(Error::Overflow)?;
        if fits < 512 { break; }
    }
    Ok(count)
}
#[derive(Clone, Copy)]
pub(crate) struct LearnedMainWitness {
    pub(crate) routed_matrices: usize,
    pub(crate) routed_bytes: usize,
    pub(crate) shared_matrices: usize,
    pub(crate) shared_bytes: usize,
    pub(crate) main_bytes: usize,
    pub(crate) main_slot_limit: usize,
    pub(crate) metadata_bytes: usize,
    pub(crate) historical_prefix: usize,
    pub(crate) historical_routed_preload_bytes: usize,
    pub(crate) age: u64,
}

#[cfg(test)]
#[path = "cache_learned_main_sdet.rs"]
mod learned_main_sdet;
