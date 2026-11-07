//! The MoE weight cache of a native Load: which constructor each execution selects.
use super::*;
use crate::qwen_forward::contract::Error as ForwardError;
use leleka_cuda_driver::Context;

type Cache<'c> = Result<MoeWeightCache<'c>, ForwardError>;

/// The policy flags of the Load and the pinned ranked expert profile that the optimized owners read.
#[derive(Clone, Copy)]
pub(super) struct RankedPolicy<'a> {
    pub(super) flags: PolicyFlags,
    pub(super) ranked_profile: Option<&'a [u8]>,
}

/// Build the MoE cache. On a refusal the optimized dense cache that was built first is closed.
pub(super) fn load_moe<'c>(
    env: &LoadEnv<'_>,
    binding: &ModelBinding,
    context: &'c Context<'_>,
    policy: RankedPolicy<'_>,
    optimized_dense: &mut Option<DenseWeightCache<'c>>,
) -> Result<MoeWeightCache<'c>, BackendError> {
    let RankedPolicy { flags, ranked_profile } = policy;
    let built = if env.optimized.is_some() {
        optimized_moe(binding, context, flags, ranked_profile)?
    } else {
        plain_moe(env.execution, binding, context)
    };
    built.map_err(|e| {
        if let Some(dense) = optimized_dense.take() {
            let _ = dense.close();
        }
        load_forward_failure(LoadPhase::MoeWeightCache, e, exhausted("MoE/MTP weight cache initialization failed"))
    })
}

fn plain_moe<'c>(execution: EvaluationExecution, binding: &ModelBinding, context: &'c Context<'_>) -> Cache<'c> {
    match execution {
        EvaluationExecution::Native | EvaluationExecution::ExperimentalWindowed256RetainedGr => {
            MoeWeightCache::new(binding, context)
        }
        EvaluationExecution::ExperimentalResidentMmq => MoeWeightCache::new_mmq(binding, context),
        EvaluationExecution::ExperimentalNativeResidentMmq => MoeWeightCache::new_native_mmq(binding, context),
        EvaluationExecution::ExperimentalNativeIntegerIq3Mmq => {
            MoeWeightCache::new_native_integer_iq3_mmq(binding, context)
        }
        EvaluationExecution::ExperimentalNativeIntegerIq3Windowed256RetainedGr => {
            MoeWeightCache::new_native_integer_iq3_mmq_retained_mtp_kv(binding, context)
        }
    }
}

#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
fn optimized_moe<'c>(
    binding: &ModelBinding,
    context: &'c Context<'_>,
    flags: PolicyFlags,
    ranked_profile: Option<&[u8]>,
) -> Result<Cache<'c>, BackendError> {
    Ok(match ranked_profile {
        Some(bytes) if flags.adaptive_slots => adaptive_moe(binding, context, bytes),
        Some(bytes) if flags.resident_owners => learned_main_moe(binding, context, bytes),
        Some(bytes) if flags.streamed_spill => {
            MoeWeightCache::new_native_integer_iq3_mmq_retained_mtp_kv_shared_tail_profile_mtp_input_spill_floor(
                binding, context, bytes,
            )
        }
        Some(bytes) if flags.queued_owners => {
            MoeWeightCache::new_native_integer_iq3_mmq_retained_mtp_kv_shared_tail_profile_mtp_input(
                binding, context, bytes,
            )
        }
        Some(bytes) => {
            MoeWeightCache::new_native_integer_iq3_mmq_retained_mtp_kv_shared_tail_profile(binding, context, bytes)
        }
        None => MoeWeightCache::new_native_integer_iq3_mmq_retained_mtp_kv_shared_tail_lru(binding, context),
    })
}
#[cfg(not(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64")))]
fn optimized_moe<'c>(
    _: &ModelBinding,
    _: &'c Context<'_>,
    _: PolicyFlags,
    ranked_profile: Option<&[u8]>,
) -> Result<Cache<'c>, BackendError> {
    let _ = &ranked_profile;
    Err(unsupported("optimized CUDA execution requires Linux x86_64"))
}
