//! Functions: `first_seed_reuse_enabled`, `needed_draft_predictions`, `window_limit`, `window_stage_error`.
//! Split out of `mtp_decode` to keep its files under the line limit.

use super::{Error, MoeWeightCache, MtpWindowError, Result};
#[cfg(all(test, target_arch = "x86_64"))]
use super::batch_gpu;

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
