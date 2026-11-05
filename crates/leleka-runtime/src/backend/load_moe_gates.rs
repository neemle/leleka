//! Witness gates of the adaptive-slots and the learned-main MoE caches (CUDA platforms only): a cache is accepted
//! only when its witness shows the state a fresh load must have; otherwise it is closed and refused.
use super::*;
use crate::qwen_forward::contract::Error as ForwardError;
use crate::qwen_forward::moe_weight_cache::{
    AdaptiveWitness, LearnedMainWitness, SharedPermanentWitness,
};
use leleka_cuda_driver::Context;

type Cache<'c> = Result<MoeWeightCache<'c>, ForwardError>;

/// A refused cache is closed before the refusal is reported.
fn close_refused<'c>(cache: MoeWeightCache<'c>, error: ForwardError) -> Cache<'c> {
    let _ = cache.close();
    Err(error)
}

pub(super) fn adaptive_moe<'c>(
    binding: &ModelBinding,
    context: &'c Context<'_>,
    bytes: &[u8],
) -> Cache<'c> {
    let cache = MoeWeightCache::new_native_strata_adaptive_shared_permanent_mapped(
        binding, context, bytes,
    )?;
    match cache.strata_adaptive_witness(binding) {
        Ok(witness) if adaptive_fresh(&witness) => Ok(cache),
        Ok(_) => close_refused(cache, ForwardError::IdentityMismatch),
        Err(primary) => close_refused(cache, primary),
    }
}

/// A fresh adaptive cache holds its initial slots, all resident, with no swap, window or occurrence yet.
fn adaptive_fresh(w: &AdaptiveWitness) -> bool {
    w.initial_slots > 0
        && w.resident_slots == w.initial_slots
        && adaptive_idle(w)
        && w.preload_upload_bytes == w.raw_slot_bytes as u64
}

fn adaptive_idle(w: &AdaptiveWitness) -> bool {
    w.pending_swaps == 0
        && w.verified_windows == 0
        && w.routed_occurrences == 0
        && w.resident_occurrences == 0
        && w.cpu_occurrences == 0
        && w.completed_swaps == 0
        && w.completed_swap_upload_bytes == 0
}

pub(super) fn learned_main_moe<'c>(
    binding: &ModelBinding,
    context: &'c Context<'_>,
    bytes: &[u8],
) -> Cache<'c> {
    let cache = MoeWeightCache::
        new_native_integer_iq3_mmq_retained_mtp_kv_shared_tail_profile_mtp_input_spill_floor_shared_permanent_learned_main_lru(
            binding, context, bytes,
        )?;
    let checked = match cache.learned_main_witness(binding) {
        Ok(witness) => learned_main_check(&cache, &witness),
        Err(primary) => Err(primary),
    };
    match checked {
        Ok(()) => Ok(cache),
        Err(primary) => close_refused(cache, primary),
    }
}

fn learned_main_check(
    cache: &MoeWeightCache<'_>,
    w: &LearnedMainWitness,
) -> Result<(), ForwardError> {
    let s = cache.shared_permanent_witness()?;
    if learned_shared_mismatch(w, &s) || learned_main_mismatch(w) {
        return Err(ForwardError::IdentityMismatch);
    }
    let demand =
        u64::try_from(w.routed_matrices + w.shared_matrices).map_err(|_| ForwardError::Overflow)?;
    if w.age < demand || learned_traffic_mismatch(&s) {
        return Err(ForwardError::IdentityMismatch);
    }
    if role_totals(&s)? != inclusive_totals(&s) {
        return Err(ForwardError::IdentityMismatch);
    }
    Ok(())
}

fn learned_shared_mismatch(w: &LearnedMainWitness, s: &SharedPermanentWitness) -> bool {
    w.shared_matrices != 192 || s.descriptors != w.shared_matrices || s.bytes != w.shared_bytes
}

fn learned_main_mismatch(w: &LearnedMainWitness) -> bool {
    w.routed_matrices == 0
        || w.routed_bytes.checked_add(w.shared_bytes) != Some(w.main_bytes)
        || w.main_bytes > (24usize << 30)
        || w.metadata_bytes > (16usize << 20)
        || w.routed_matrices
            .checked_add(w.shared_matrices)
            .is_none_or(|n| n > w.main_slot_limit)
        || w.historical_prefix == 0
        || w.historical_routed_preload_bytes != w.routed_bytes
}

fn learned_traffic_mismatch(s: &SharedPermanentWitness) -> bool {
    s.roles != s.preload_roles
        || s.request_roles != [Default::default(); 7]
        || !s.successful_bytes_reconcile
}

/// Hits, fills, source-read, upload and eviction bytes summed over the seven roles.
fn role_totals(s: &SharedPermanentWitness) -> Result<[u64; 5], ForwardError> {
    s.roles.iter().try_fold([0u64; 5], |mut totals, c| {
        for (i, value) in [
            c.hits,
            c.fills,
            c.source_read_bytes,
            c.upload_bytes,
            c.eviction_bytes,
        ]
        .into_iter()
        .enumerate()
        {
            totals[i] = totals[i].checked_add(value).ok_or(ForwardError::Overflow)?;
        }
        Ok::<_, ForwardError>(totals)
    })
}

/// The inclusive counters the role totals must reconcile with (the fills column is compared with the misses).
fn inclusive_totals(s: &SharedPermanentWitness) -> [u64; 5] {
    [
        s.inclusive_hits,
        s.inclusive_misses,
        s.inclusive_source_read_bytes,
        s.inclusive_upload_bytes,
        s.inclusive_eviction_bytes,
    ]
}
