//! The plan, the context and the head of one batched MTP window. Separate from `batched_window`, which runs the
//! window, so that what a window is made of reads apart from how it runs.

use super::{
    DenseWeightCache, Error, ModelBinding, MoeWeightCache, MtpInput, MtpWindowError, MtpWindowRequest, MtpWindowSpec,
    OutputStage, Result, TargetStepProduct, TokenId, mtp,
};
#[cfg(all(test, target_arch = "x86_64"))]
use super::batch_gpu;

use crate::qwen_forward::mtp::{MtpCheckpoint, RetainedFirstSeed};

pub(super) type WindowResult<T> = std::result::Result<T, MtpWindowError>;
pub(super) type FirstSeed = Option<RetainedFirstSeed>;

/// The authoritative first prediction of a window and the number of draft steps its depth and the context allow.
pub(super) struct WindowHead {
    pub(super) first: TokenId,
    pub(super) limit: usize,
}

/// The sizing of one batched window, fixed before any draft or canonical mutation.
pub(super) struct BatchedPlan {
    pub(super) first: TokenId,
    pub(super) limit: usize,
    pub(super) reuse_first_seed: bool,
    pub(super) seed_host_charge: usize,
    pub(super) host_remaining: usize,
    pub(super) capacity: usize,
}

impl BatchedPlan {
    /// The frame of the first draft step when first-seed reuse is selected.
    pub(super) fn seed_frame(&self, first_step: bool, input: &MtpInput) -> Option<mtp::MtpFrame> {
        (self.reuse_first_seed && first_step).then(|| input.frame().clone())
    }
}

/// The immutable inputs of one batched window.
pub(super) struct BatchedCtx<'a, 'c, 'd, 'x> {
    pub(super) binding: &'a ModelBinding,
    pub(super) source: &'a TargetStepProduct,
    pub(super) output: &'a OutputStage<'c, 'd>,
    pub(super) dense_cache: &'a DenseWeightCache<'x>,
    pub(super) eos: Option<TokenId>,
    pub(super) remaining: usize,
    pub(super) plan: BatchedPlan,
}

impl<'a, 'c, 'd, 'x> BatchedCtx<'a, 'c, 'd, 'x> {
    pub(super) fn new(
        request: &'a MtpWindowRequest<'a>,
        output: &'a OutputStage<'c, 'd>,
        dense_cache: &'a DenseWeightCache<'x>,
        plan: BatchedPlan,
    ) -> Self {
        let (binding, source, spec) = (request.binding, &request.source, &request.spec);
        Self { binding, source, output, dense_cache, eos: spec.eos, remaining: spec.remaining, plan }
    }

    pub(super) fn check_accepted(&self, accepted: usize, rows: usize) -> WindowResult<()> {
        if accepted == 0 || accepted > rows || accepted > self.plan.capacity || accepted > self.remaining {
            return Err(Error::IdentityMismatch.into());
        }
        Ok(())
    }
}

/// The mutable draft checkpoints, candidates and accepted tokens of one batched window.
pub(super) struct BatchedState {
    pub(super) draft_priors: Vec<MtpCheckpoint>,
    pub(super) candidates: Vec<TokenId>,
    pub(super) tokens: Vec<TokenId>,
}

/// `Some(eos)` when the window is trivially empty: nothing remains, or the authoritative prediction is EOS.
pub(super) fn trivial_window(spec: &MtpWindowSpec, first: TokenId) -> Option<bool> {
    (spec.remaining == 0 || Some(first) == spec.eos).then(|| spec.remaining != 0 && Some(first) == spec.eos)
}

/// Independent actual CPU wave and ephemeral staging coexist. Both are inside the unchanged 512MiB request
/// admission.
pub(super) fn capacity_budget(cache: &MoeWeightCache<'_>, host_remaining: usize) -> Result<usize> {
    if cache.uses_strata_adaptive_experts() {
        host_remaining.checked_sub((48 + 16) * 1024 * 1024).ok_or(Error::InputAllocation)
    } else {
        Ok(host_remaining)
    }
}

/// A closure that forwards the cancellation probe and remembers whether it ever fired.
pub(super) fn observe_cancel<'a>(
    cancelled: &'a mut impl FnMut() -> bool,
    fired: &'a mut bool,
) -> impl FnMut() -> bool + 'a {
    move || {
        let current = cancelled();
        *fired |= current;
        current
    }
}

#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
pub(super) fn poll_before_window(binding: &ModelBinding, cache: &mut MoeWeightCache<'_>) -> Result<()> {
    if cache.uses_strata_adaptive_experts() {
        cache.poll_strata_adaptive(binding, true)?;
    }
    Ok(())
}

#[cfg(not(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64")))]
pub(super) fn poll_before_window(_binding: &ModelBinding, _cache: &mut MoeWeightCache<'_>) -> Result<()> {
    Ok(())
}

/// Adaptive completion polls, the joint-publish test hook and the final cancellation check.
pub(super) fn batched_after_publish(
    binding: &ModelBinding,
    cache: &mut MoeWeightCache<'_>,
    cancelled: &mut impl FnMut() -> bool,
) -> WindowResult<()> {
    #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    if cache.uses_strata_adaptive_experts() {
        cache.poll_strata_adaptive(binding, false)?;
        cache.strata_adaptive_completed_window(binding)?;
    }
    #[cfg(not(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64")))]
    let _ = (binding, &cache);
    #[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    batch_gpu::after_joint_publish();
    if cancelled() {
        return Err(MtpWindowError::Cancelled);
    }
    Ok(())
}

/// The last candidate to extend the draft chain from; `None` when it is the EOS token.
pub(super) fn next_candidate(
    st: &BatchedState,
    eos: Option<TokenId>,
    cancelled: &mut impl FnMut() -> bool,
) -> WindowResult<Option<TokenId>> {
    if cancelled() {
        return Err(MtpWindowError::Cancelled);
    }
    let candidate = *st.candidates.last().ok_or(Error::IdentityMismatch)?;
    Ok((Some(candidate) != eos).then_some(candidate))
}
