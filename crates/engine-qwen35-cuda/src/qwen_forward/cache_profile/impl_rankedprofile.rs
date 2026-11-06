//! Moved out of the parent module by STRA-338: impl RankedProfile, impl PrefixPlan.

#[allow(unused_imports)]
use super::*;

impl RankedProfile {
    pub(in super::super) fn parse(bytes: &[u8], expected_sha: [u8; 32]) -> Result<Self> {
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
    pub(in super::super) fn ordered_pairs(&self) -> &[(u16, u16)] {
        &self.pairs
    }
    pub(in super::super) fn metadata_bytes(&self) -> usize {
        self.pairs.capacity() * std::mem::size_of::<(u16, u16)>() + std::mem::size_of::<Self>()
    }
}
impl PrefixPlan {
    /// A whole expert prefix, never a partially pinned Gate/Up/Down triplet.
    /// Window live storage + worst missing triplet + working reserve are additive.
    pub(in super::super) fn new(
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
    pub(in super::super) fn new_shared_with_storage(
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
    pub(in super::super) fn contains(&self, layer: u32, expert: Option<u32>, role: u8) -> bool {
        layer < 48
            && role < 3
            && expert
                .is_some_and(|e| e < 512 && self.selected[layer as usize * EXPERTS + e as usize])
    }
    pub(in super::super) fn metadata_bytes(&self) -> usize {
        self.selected.capacity() * std::mem::size_of::<bool>() + std::mem::size_of::<Self>()
    }
}
