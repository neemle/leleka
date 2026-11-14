//! Prefix-cache budget at stack open, recomputed from the memory then available: the auto rule (share of the elastic
//! memory, capped) and the explicit one (the wish clamped to the host, never above the wish).

use super::{MIB, Policy};

/// The `auto` prefix budget recomputed from the memory available when the stack opens (after the expert bank and the
/// other fixed items are really resident): the same rule as [`plan`] with `fixed = 0`.
pub fn auto_prefix_budget(available: Option<u64>, policy: &Policy, complement_pinned: u64) -> u64 {
    let Some(available) = available else { return 0 };
    let required = policy.soft_floor.saturating_add(policy.reserve);
    let elastic = available.saturating_sub(required).saturating_sub(complement_pinned.min(available));
    let share = (u128::from(elastic) * u128::from(policy.cache_share_percent.min(100)) / 100) as u64;
    let bytes = share.min(policy.prefix_cap) / MIB * MIB;
    if bytes < policy.min_useful_cache { 0 } else { bytes }
}

/// An explicit `--prefix-cache-mib N` at stack open: the wish, clamped to what the host has now, **never above the
/// wish**. Unlike [`auto_prefix_budget`] the result does not depend on how much memory is free beyond the wish: freeing
/// RAM elsewhere (a smaller archive copy, a smaller expert bank) cannot make the store bigger than the operator's
/// number. Returns the granted bytes and the elastic memory it was clamped against.
pub fn explicit_prefix_budget(
    wish: u64,
    available: Option<u64>,
    policy: &Policy,
    complement_pending: u64,
) -> (u64, u64) {
    let elastic = available
        .map_or(0, |a| a.saturating_sub(policy.soft_floor + policy.reserve).saturating_sub(complement_pending));
    (wish.min(elastic) / MIB * MIB, elastic)
}
