//! The permanent pool of shared-expert quartets (gate, up, down, scalar) of all 48 layers, pinned for the model
//! lifetime, with per-role hit, fill and eviction counters. Also the two sizing rules that leave the rest of the main
//! tier to the learned LRU: what remains after the shared bytes and the upper bound of routed slots. No device state.

use super::{Error, LAYERS, MoeWeightDescriptor, Result, RoleTraffic, SHARED_MAX_BYTES, SharedPermanentPool};

impl SharedPermanentPool {
    pub(in super::super) fn new(
        descriptors: Vec<[MoeWeightDescriptor; 4]>,
        dims: leleka_cuda_driver::Dims,
    ) -> Result<Self> {
        if descriptors.len() != dims.layers {
            return Err(Error::InvalidDimension);
        }
        let mut bytes = 0usize;
        for (layer, keys) in descriptors.iter().enumerate() {
            super::super::super::shared_expert_workspace::validate_descriptors(keys, dims)?;
            if keys.iter().any(|key| key.layer as usize != layer) {
                return Err(Error::IdentityMismatch);
            }
            for key in keys {
                bytes = bytes.checked_add(key.bytes).ok_or(Error::Overflow)?;
            }
        }
        if bytes > SHARED_MAX_BYTES {
            return Err(Error::InputAllocation);
        }
        Ok(Self {
            descriptors,
            bytes,
            roles: [RoleTraffic::default(); 7],
            preload_roles: [RoleTraffic::default(); 7],
            baseline: [0; 5],
        })
    }
    pub(in super::super) fn contains(&self, key: MoeWeightDescriptor) -> bool {
        key.expert.is_none()
            && key.role < 4
            && self.descriptors.get(key.layer as usize).is_some_and(|keys| keys[usize::from(key.role)] == key)
    }
    pub(in super::super) fn quartet(&self, layer: usize) -> Result<[MoeWeightDescriptor; 4]> {
        self.descriptors.get(layer).copied().ok_or(Error::IdentityMismatch)
    }
    pub(in super::super) fn descriptor_count(&self) -> usize {
        self.descriptors.len() * 4
    }
    pub(in super::super) fn metadata_bytes(&self) -> Result<usize> {
        self.descriptors
            .capacity()
            .checked_mul(std::mem::size_of::<[MoeWeightDescriptor; 4]>())
            .and_then(|n| n.checked_add(std::mem::size_of::<Self>()))
            .ok_or(Error::Overflow)
    }
    pub(super) fn role(&self, key: MoeWeightDescriptor) -> Option<usize> {
        if key.expert.is_some_and(|expert| expert < 512) && key.layer < 48 && key.role < 3 {
            Some(usize::from(key.role))
        } else if self.contains(key) {
            Some(3 + usize::from(key.role))
        } else {
            None
        }
    }
    pub(in super::super) fn hit(&mut self, key: MoeWeightDescriptor) {
        if let Some(role) = self.role(key) {
            self.roles[role].hits = self.roles[role].hits.saturating_add(1);
        }
    }
    pub(in super::super) fn fill(&mut self, key: MoeWeightDescriptor, read: usize, upload: usize) {
        if let Some(role) = self.role(key) {
            let c = &mut self.roles[role];
            c.fills = c.fills.saturating_add(1);
            c.source_read_bytes = c.source_read_bytes.saturating_add(read as u64);
            c.upload_bytes = c.upload_bytes.saturating_add(upload as u64);
        }
    }
    pub(in super::super) fn evict(&mut self, key: MoeWeightDescriptor, bytes: usize) {
        if let Some(role) = self.role(key) {
            let c = &mut self.roles[role];
            c.evictions = c.evictions.saturating_add(1);
            c.eviction_bytes = c.eviction_bytes.saturating_add(bytes as u64);
        }
    }
    pub(in super::super) fn finish_preload(&mut self) {
        self.preload_roles = self.roles;
    }
    pub(in super::super) fn request_roles(&self) -> Result<[RoleTraffic; 7]> {
        let mut output = [RoleTraffic::default(); 7];
        for (i, out) in output.iter_mut().enumerate() {
            let now = self.roles[i];
            let old = self.preload_roles[i];
            *out = RoleTraffic {
                hits: now.hits.checked_sub(old.hits).ok_or(Error::IdentityMismatch)?,
                fills: now.fills.checked_sub(old.fills).ok_or(Error::IdentityMismatch)?,
                source_read_bytes: now
                    .source_read_bytes
                    .checked_sub(old.source_read_bytes)
                    .ok_or(Error::IdentityMismatch)?,
                upload_bytes: now.upload_bytes.checked_sub(old.upload_bytes).ok_or(Error::IdentityMismatch)?,
                evictions: now.evictions.checked_sub(old.evictions).ok_or(Error::IdentityMismatch)?,
                eviction_bytes: now.eviction_bytes.checked_sub(old.eviction_bytes).ok_or(Error::IdentityMismatch)?,
            };
        }
        Ok(output)
    }
}

// Only MAIN is reduced here: caller's post-upload typed/free values are actual.
pub(in super::super) fn remaining_shared_main(main: usize, shared: usize) -> Result<usize> {
    if shared == 0 || shared > SHARED_MAX_BYTES {
        return Err(Error::InvalidDimension);
    }
    main.checked_sub(shared).ok_or(Error::InputAllocation)
}

/// Exact upper cardinality for per-matrix mixed residency under actual charges.
/// Every layer/role has only 512 possible expert keys; no phantom minimum family.
pub(in super::super) fn learned_main_slot_bound(charges: &[[usize; 3]; 48], main: usize) -> Result<usize> {
    let mut roles = [0usize; 144];
    for (slot, charge) in roles.iter_mut().zip(charges.iter().flatten()) {
        if *charge == 0 {
            return Err(Error::InvalidDimension);
        }
        *slot = *charge;
    }
    roles.sort_unstable();
    let mut remaining = main;
    let mut count = 0usize;
    for charge in roles {
        let fits = (remaining / charge).min(512);
        count = count.checked_add(fits).ok_or(Error::Overflow)?;
        remaining = remaining.checked_sub(fits.checked_mul(charge).ok_or(Error::Overflow)?).ok_or(Error::Overflow)?;
        if fits < 512 {
            break;
        }
    }
    Ok(count)
}
