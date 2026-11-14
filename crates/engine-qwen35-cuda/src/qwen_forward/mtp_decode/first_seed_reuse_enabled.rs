//! Policy and bounds of an MTP decoder window: whether the first draft seed may be reused, how many draft predictions
//! a window needs, its position limit, and how a cancelled stage maps to a window error. Reuse is on only with the
//! adaptive expert policy and no numerical observer active. The seed already fills slot zero, so the bounds change
//! speculative work only; verification and accepted-prefix limits are unchanged.

#[cfg(all(test, target_arch = "x86_64"))]
use super::batch_gpu;
use super::{Error, MoeWeightCache, MtpWindowError, Result};

// Only the selected adaptive policy, with numerical observer paths unchanged.
pub(super) fn first_seed_reuse_enabled(cache: &MoeWeightCache<'_>) -> bool {
    #[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    if super::super::oracle_capture::enabled()
        || super::super::layer0_mmq_observation::enabled()
        || batch_gpu::collecting()
    {
        return false;
    }
    cache.uses_strata_adaptive_experts()
}

// The genuine target seed already occupies slot zero. This bound changes only
// speculative work; verification and accepted-prefix publication keep their limits.
pub(super) fn needed_draft_predictions(capacity: usize, limit: usize) -> Result<usize> {
    capacity.min(limit).checked_sub(1).ok_or(Error::Overflow)
}

pub(super) fn window_limit(position: u64, depth: usize, remaining: usize) -> Result<usize> {
    let next = position.checked_add(1).ok_or(Error::Overflow)?;
    let available = crate::qwen_forward::contract::serving_cells().checked_sub(next).ok_or(Error::InvalidPosition)?;
    let limit = depth.min(remaining).min(usize::try_from(available).map_err(|_| Error::Overflow)?);
    if limit == 0 { Err(Error::InvalidPosition) } else { Ok(limit) }
}

// Callback cancellation is remembered across a provider call. Translate only
// its exact refusal; numerical/transport errors keep their primary class.
pub(super) fn window_stage_error(error: Error, cancelled: bool) -> MtpWindowError {
    if cancelled && error == Error::Unsupported(super::super::contract::Stage::Executor) {
        MtpWindowError::Cancelled
    } else {
        MtpWindowError::Forward(error)
    }
}
