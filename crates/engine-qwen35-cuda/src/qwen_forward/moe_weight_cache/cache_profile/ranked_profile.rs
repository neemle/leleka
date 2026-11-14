//! Parser of the ranked expert profile (the `STRP` file: header, SHA check, ordered layer/expert pairs and the
//! optional rank table) and the prefix planner: `PlanBudget` turns the device limits into the largest whole-triplet
//! prefix of the ranking that can stay pinned. Pure metadata; it reads no weights and touches no device.

use super::{
    Digest, EXPERTS, Error, HOST_CAP, LAYERS, PAIRS, PrefixPlan, ProfileLimits, RankedProfile, Result, Sha256,
};

const RANKED_BASE: usize = 24 + PAIRS * 4;

impl RankedProfile {
    pub(in super::super) fn parse(bytes: &[u8], expected_sha: [u8; 32]) -> Result<Self> {
        Self::check_header(bytes, expected_sha)?;
        let mut pairs = Vec::new();
        pairs.try_reserve_exact(PAIRS).map_err(|_| Error::InputAllocation)?;
        let mut seen = [false; PAIRS];
        for (rank, b) in bytes[24..RANKED_BASE].as_chunks::<4>().0.iter().enumerate() {
            pairs.push(Self::parse_pair(bytes, rank, b, &mut seen)?);
        }
        let owner = Self { pairs };
        if owner.metadata_bytes() > HOST_CAP {
            return Err(Error::InputAllocation);
        }
        Ok(owner)
    }
    fn check_header(bytes: &[u8], expected_sha: [u8; 32]) -> Result<()> {
        if !matches!(bytes.len(), RANKED_BASE | 196_632)
            || bytes[..4] != *b"STRP"
            || [1, 48, 512, 24_576, 24_576].into_iter().enumerate().any(|(i, value)| {
                let p = 4 + i * 4;
                u32::from_le_bytes(bytes[p..p + 4].try_into().unwrap()) != value
            })
            || Sha256::digest(bytes).as_slice() != expected_sha
        {
            return Err(Error::IdentityMismatch);
        }
        Ok(())
    }
    fn parse_pair(bytes: &[u8], rank: usize, b: &[u8; 4], seen: &mut [bool; PAIRS]) -> Result<(u16, u16)> {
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
        if bytes.len() != RANKED_BASE {
            let p = RANKED_BASE + cell * 4;
            if i32::from_le_bytes(bytes[p..p + 4].try_into().unwrap()) != rank as i32 {
                return Err(Error::IdentityMismatch);
            }
        }
        Ok((layer, expert))
    }
    pub(in super::super) fn ordered_pairs(&self) -> &[(u16, u16)] {
        &self.pairs
    }
    pub(in super::super) fn metadata_bytes(&self) -> usize {
        self.pairs.capacity() * std::mem::size_of::<(u16, u16)>() + std::mem::size_of::<Self>()
    }
}
/// Charged bytes per layer triplet and the device capacity left for a pinned prefix.
struct PlanBudget {
    totals: [usize; LAYERS],
    #[cfg(test)]
    largest_triplet: usize,
    spill_reserve: usize,
    capacity: usize,
}

impl PlanBudget {
    fn capacity(limits: &ProfileLimits, spill_reserve: usize) -> Result<usize> {
        let external = spill_reserve.checked_add(limits.working_reserve).ok_or(Error::Overflow)?;
        limits
            .main_cap
            .checked_sub(spill_reserve)
            .and_then(|main| {
                limits
                    .device_budget
                    .checked_sub(limits.allocated)
                    .and_then(|v| v.checked_sub(external))
                    .map(|typed| main.min(typed))
            })
            .and_then(|typed| limits.physical_free.checked_sub(external).map(|free| typed.min(free)))
            .ok_or(Error::InputAllocation)
    }
    fn new(charges: &[[usize; 3]; 48], limits: ProfileLimits) -> Result<Self> {
        let mut totals = [0usize; LAYERS];
        for (total, roles) in totals.iter_mut().zip(charges) {
            if roles.contains(&0) {
                return Err(Error::InvalidDimension);
            }
            *total = roles.iter().try_fold(0usize, |v, n| v.checked_add(*n)).ok_or(Error::Overflow)?;
        }
        let largest_triplet = *totals.iter().max().ok_or(Error::InvalidDimension)?;
        let spill_reserve = limits.window_spill.checked_add(largest_triplet).ok_or(Error::Overflow)?;
        let capacity = Self::capacity(&limits, spill_reserve)?;
        Ok(Self {
            totals,
            #[cfg(test)]
            largest_triplet,
            spill_reserve,
            capacity,
        })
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
        let budget = PlanBudget::new(charges, limits)?;
        let mut selected = Vec::new();
        selected.try_reserve_exact(PAIRS).map_err(|_| Error::InputAllocation)?;
        selected.resize(PAIRS, false);
        Self::select_prefix(profile, &budget, selected)
    }
    pub(in super::super) fn new_shared_with_storage(
        profile: &RankedProfile,
        charges: &[[usize; 3]; 48],
        limits: ProfileLimits,
        selected: Vec<bool>,
    ) -> Result<Self> {
        let budget = PlanBudget::new(charges, limits)?;
        if selected.len() != PAIRS || selected.iter().any(|value| *value) {
            return Err(Error::IdentityMismatch);
        }
        Self::select_prefix(profile, &budget, selected)
    }
    fn check_selected_metadata(profile: &RankedProfile, selected: &Vec<bool>) -> Result<()> {
        if profile
            .metadata_bytes()
            .checked_add(selected.capacity() * std::mem::size_of::<bool>())
            .is_none_or(|n| n > HOST_CAP)
        {
            return Err(Error::InputAllocation);
        }
        Ok(())
    }
    fn select_prefix(profile: &RankedProfile, budget: &PlanBudget, mut selected: Vec<bool>) -> Result<Self> {
        Self::check_selected_metadata(profile, &selected)?;
        let mut charged_bytes = 0usize;
        let mut prefix = 0;
        for &(layer, expert) in profile.ordered_pairs() {
            let next = charged_bytes.checked_add(budget.totals[usize::from(layer)]).ok_or(Error::Overflow)?;
            if next > budget.capacity {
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
            spill_reserve: budget.spill_reserve,
            #[cfg(test)]
            largest_triplet: budget.largest_triplet,
            selected,
        })
    }
    pub(in super::super) fn contains(&self, layer: u32, expert: Option<u32>, role: u8) -> bool {
        layer < 48
            && role < 3
            && expert.is_some_and(|e| e < 512 && self.selected[layer as usize * EXPERTS + e as usize])
    }
    pub(in super::super) fn metadata_bytes(&self) -> usize {
        self.selected.capacity() * std::mem::size_of::<bool>() + std::mem::size_of::<Self>()
    }
}
