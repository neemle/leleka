//! Moved out of the parent module by STRA-338: fn dense_slab_policy, fn startup_step.

#[allow(unused_imports)]
use super::*;

/// `LELEKA_DENSE_SLAB=0` keeps one allocation per weight (the A/B arm and the rollback); otherwise the dense weights are packed
/// into 64 MiB slabs. Both place the same bytes: only buffer addresses move.
pub(super) fn dense_slab_policy() -> SlabPolicy {
    if std::env::var("LELEKA_DENSE_SLAB").is_ok_and(|v| v == "0" || v == "off") {
        // every request above one byte exceeds the direct limit: no slab is ever opened
        SlabPolicy { direct_above: 1, ..SlabPolicy::DENSE }
    } else {
        SlabPolicy::DENSE
    }
}
/// Startup refusals collapse into one error class; name the step that refused on stderr.
#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
pub(super) fn startup_step<T, E: std::fmt::Debug>(step: &str, result: std::result::Result<T, E>) -> std::result::Result<T, E> {
    if let Err(error) = &result {
        eprintln!("DenseWeightCache::new_original_prompt_capacity: {step} refused: {error:?}");
    }
    result
}
