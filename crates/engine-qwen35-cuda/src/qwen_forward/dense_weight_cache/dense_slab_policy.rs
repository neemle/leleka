//! Startup policy of the dense weight cache: whether dense weights are packed into 64 MiB slabs or get one allocation
//! each, and the step-named refusal message of the prompt-capacity startup. Both layouts place the same bytes.

use super::SlabPolicy;

/// `LELEKA_DENSE_SLAB=0` keeps one allocation per weight (the A/B arm and the rollback); otherwise the dense weights
/// are packed into 64 MiB slabs. Both place the same bytes: only buffer addresses move.
pub(super) fn dense_slab_policy(settings: &crate::settings::Settings) -> SlabPolicy {
    if !settings.kv.dense_slab {
        // every request above one byte exceeds the direct limit: no slab is ever opened
        SlabPolicy { direct_above: 1, ..SlabPolicy::DENSE }
    } else {
        SlabPolicy::DENSE
    }
}
/// Startup refusals collapse into one error class; name the step that refused on stderr.
#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
pub(super) fn startup_step<T, E: std::fmt::Debug>(
    step: &str,
    result: std::result::Result<T, E>,
) -> std::result::Result<T, E> {
    if let Err(error) = &result {
        eprintln!("DenseWeightCache::new_original_prompt_capacity: {step} refused: {error:?}");
    }
    result
}
