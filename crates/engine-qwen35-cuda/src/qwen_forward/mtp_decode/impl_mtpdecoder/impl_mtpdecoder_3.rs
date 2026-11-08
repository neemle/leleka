//! Moved out of the parent module by STRA-338: impl MtpDecoder (3).

#[allow(unused_imports)]
use super::*;

use crate::qwen_forward::mtp::MtpCheckpoint;

type WindowResult<T> = std::result::Result<T, MtpWindowError>;

/// The immutable inputs of one scalar window.
struct ScalarCtx<'a, 'c, 'd, 'x> {
    binding: &'a ModelBinding,
    output: &'a OutputStage<'c, 'd>,
    dense_cache: &'a DenseWeightCache<'x>,
    eos: Option<TokenId>,
    limit: usize,
    source_position: u64,
    first: TokenId,
}

impl ScalarCtx<'_, '_, '_, '_> {
    /// The target position of the next verified token: source + 1 + tokens verified so far.
    fn next_position(&self, verified: usize) -> Result<u64> {
        let offset = u64::try_from(verified).map_err(|_| Error::Overflow)?;
        self.source_position.checked_add(1).and_then(|p| p.checked_add(offset)).ok_or(Error::Overflow)
    }
}

/// The mutable candidate, token and product state of one scalar window.
struct ScalarState {
    draft_priors: Vec<MtpCheckpoint>,
    candidates: Vec<TokenId>,
    tokens: Vec<TokenId>,
    latest: Option<TargetStepProduct>,
}

/// Validate the source and size the window. `Err(eos)` is a trivially empty window (nothing remaining, or the
/// authoritative prediction is already EOS).
fn scalar_start(
    binding: &ModelBinding,
    source: &TargetStepProduct,
    target: &QwenSession<'_>,
    spec: &MtpWindowSpec,
    cancelled: &mut impl FnMut() -> bool,
) -> WindowResult<std::result::Result<(TokenId, u64, usize), bool>> {
    source.mtp_source(binding, target)?;
    let first = source.predicted(target)?;
    let source_position = source.position(target)?.get();
    if cancelled() {
        return Err(MtpWindowError::Cancelled);
    }
    if spec.remaining == 0 {
        return Ok(Err(false));
    }
    if Some(first) == spec.eos {
        return Ok(Err(true));
    }
    let limit = window_limit(source_position, spec.depth, spec.remaining)?;
    Ok(Ok((first, source_position, limit)))
}

fn verified_window(
    tokens: Vec<TokenId>,
    latest: TargetStepProduct,
    eos: bool,
    draft_steps: usize,
) -> MtpVerifiedWindow {
    MtpVerifiedWindow { tokens, latest, eos, draft_steps }
}

fn empty_window(latest: TargetStepProduct, eos: bool) -> MtpVerifiedWindow {
    MtpVerifiedWindow { tokens: Vec::new(), latest, eos, draft_steps: 0 }
}

impl MtpDecoder {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn window_scalar(
        &mut self,
        binding: &ModelBinding,
        source: TargetStepProduct,
        target: &mut QwenSession<'_>,
        output: &OutputStage<'_, '_>,
        mut kar_cache: Option<&mut KarPleCache<'_>>,
        cache: &mut MoeWeightCache<'_>,
        dense_cache: &DenseWeightCache<'_>,
        spec: MtpWindowSpec,
        mut cancelled: impl FnMut() -> bool,
    ) -> WindowResult<MtpVerifiedWindow> {
        let (first, source_position, limit) = match scalar_start(binding, &source, target, &spec, &mut cancelled)? {
            Ok(start) => start,
            Err(eos) => return Ok(empty_window(source, eos)),
        };
        let (target_prior, mut state) = (target.checkpoint()?, self.scalar_state(first, source, limit)?);
        let cx = ScalarCtx { binding, output, dense_cache, eos: spec.eos, limit, source_position, first };
        match self.scalar_body(&cx, target, &mut kar_cache, cache, &mut cancelled, &mut state) {
            Ok((product, eos, draft_steps)) => Ok(verified_window(state.tokens, product, eos, draft_steps)),
            Err(error) => {
                let restore = |cause: Option<Error>| {
                    cause.inspect(|cause| target.note_mtp_failure(cause));
                    target.restore_checkpoint(&target_prior)
                };
                self.scalar_rollback(&state, error, restore)?;
                Err(error)
            }
        }
    }

    fn scalar_state(&mut self, first: TokenId, source: TargetStepProduct, limit: usize) -> Result<ScalarState> {
        let mut draft_priors = reserve(1)?;
        draft_priors.push(self.draft.checkpoint()?);
        let mut candidates = reserve(limit + 1)?;
        candidates.push(first);
        let tokens = reserve(limit)?;
        Ok(ScalarState { draft_priors, candidates, tokens, latest: Some(source) })
    }

    /// Draft chain, rewind to a fresh-epoch checkpoint, then verified catch-up against the real target. A matching
    /// token does not make its speculative residual/KV the actual target residual/KV, so the entire transient chain
    /// is discarded. Rewind increments the draft epoch: the old checkpoint must never be used by failure rollback
    /// after real catch-up starts. If minting fails, the draft is already initial and no catch-up has occurred.
    /// Exactly k real catch-up cells precede the current target product at p+k; the final cell is left for the next
    /// window, and neither rejected cells nor any speculative residual survive into its prefix.
    fn scalar_body(
        &mut self,
        cx: &ScalarCtx<'_, '_, '_, '_>,
        target: &mut QwenSession<'_>,
        kar_cache: &mut Option<&mut KarPleCache<'_>>,
        cache: &mut MoeWeightCache<'_>,
        cancelled: &mut impl FnMut() -> bool,
        st: &mut ScalarState,
    ) -> WindowResult<(TargetStepProduct, bool, usize)> {
        self.scalar_draft_chain(cx, target, cache, cancelled, st)?;
        let draft_steps = st.candidates.len() - 1;
        self.draft.restore(&st.draft_priors[0])?;
        st.draft_priors.clear();
        st.draft_priors.push(self.draft.checkpoint()?);
        let (expected, mut eos) = self.scalar_verify(cx, target, kar_cache, cache, cancelled, st)?;
        if Some(expected) == cx.eos {
            eos = true;
        }
        if cancelled() {
            return Err(MtpWindowError::Cancelled);
        }
        Ok((st.latest.take().ok_or(Error::IdentityMismatch)?, eos, draft_steps))
    }

    /// All draft work is anchored to the original current target prefix.
    /// No source/product accessor from that prefix is used after target advance.
    fn scalar_draft_chain(
        &mut self,
        cx: &ScalarCtx<'_, '_, '_, '_>,
        target: &mut QwenSession<'_>,
        cache: &mut MoeWeightCache<'_>,
        cancelled: &mut impl FnMut() -> bool,
        st: &mut ScalarState,
    ) -> WindowResult<()> {
        let mut previous = None;
        for _ in 0..cx.limit {
            if cancelled() {
                return Err(MtpWindowError::Cancelled);
            }
            let candidate = *st.candidates.last().ok_or(Error::IdentityMismatch)?;
            if Some(candidate) == cx.eos {
                break;
            }
            let input = self.scalar_chain_input(cx, target, cache, previous.as_ref(), st, candidate)?;
            let product =
                mtp::step(cx.binding, StepSessions { target, draft: &mut self.draft }, input, cx.output, cache)?;
            st.candidates.push(product.predicted(cx.binding, target)?);
            previous = Some(product);
        }
        Ok(())
    }

    fn scalar_chain_input(
        &self,
        cx: &ScalarCtx<'_, '_, '_, '_>,
        target: &QwenSession<'_>,
        cache: &MoeWeightCache<'_>,
        previous: Option<&mtp::MtpStepProduct>,
        st: &ScalarState,
        candidate: TokenId,
    ) -> Result<MtpInput> {
        match previous {
            Some(product) => MtpInput::from_previous(cx.binding, target, &self.draft, product, cache),
            None => {
                let latest = st.latest.as_ref().ok_or(Error::IdentityMismatch)?;
                MtpInput::from_target(
                    cx.binding,
                    target,
                    &self.draft,
                    KnownNext { source: latest, next_token: candidate },
                    cache,
                )
            }
        }
    }

    /// The authoritative target prediction controls both acceptance and EOS. A draft-only EOS cannot end a target
    /// generation.
    fn scalar_verify(
        &mut self,
        cx: &ScalarCtx<'_, '_, '_, '_>,
        target: &mut QwenSession<'_>,
        kar_cache: &mut Option<&mut KarPleCache<'_>>,
        cache: &mut MoeWeightCache<'_>,
        cancelled: &mut impl FnMut() -> bool,
        st: &mut ScalarState,
    ) -> WindowResult<(TokenId, bool)> {
        let mut expected = cx.first;
        let mut eos = false;
        for index in 0..cx.limit.min(st.candidates.len()) {
            if cancelled() {
                return Err(MtpWindowError::Cancelled);
            }
            if Some(expected) == cx.eos {
                eos = true;
                break;
            }
            let candidate = st.candidates[index];
            if candidate != expected {
                break;
            }
            expected = self.scalar_accept(cx, target, kar_cache, cache, cancelled, st, expected)?;
            st.tokens.push(candidate);
        }
        Ok((expected, eos))
    }

    /// Rebuild persistent cell i from CURRENT actual target R_i and verified token i+1 before target advancement
    /// invalidates R_i. Do not call warm(): its nested rewind would invalidate this window's fresh-epoch rollback
    /// checkpoint on failure. The new prediction is read while the product is still current.
    #[allow(clippy::too_many_arguments)]
    fn scalar_accept(
        &mut self,
        cx: &ScalarCtx<'_, '_, '_, '_>,
        target: &mut QwenSession<'_>,
        kar_cache: &mut Option<&mut KarPleCache<'_>>,
        cache: &mut MoeWeightCache<'_>,
        cancelled: &mut impl FnMut() -> bool,
        st: &mut ScalarState,
        expected: TokenId,
    ) -> WindowResult<TokenId> {
        let binding = cx.binding;
        let position = cx.next_position(st.tokens.len())?;
        self.scalar_warm(binding, target, cache, cancelled, st, expected)?;
        let position = Position::new(position, crate::qwen_forward::contract::position_dimension())?;
        let (output, dense) = (cx.output, cx.dense_cache);
        let kar = kar_cache.as_deref_mut();
        let product = QwenForward::step_for_mtp_cached(
            binding,
            expected,
            position,
            target,
            output,
            kar,
            Some(cache),
            Some(dense),
        )?;
        let next = product.predicted(target)?;
        st.latest = Some(product);
        Ok(next)
    }

    /// Warm the persistent draft cell from the current target product, then honour cancellation.
    fn scalar_warm(
        &mut self,
        binding: &ModelBinding,
        target: &mut QwenSession<'_>,
        cache: &mut MoeWeightCache<'_>,
        cancelled: &mut impl FnMut() -> bool,
        st: &ScalarState,
        expected: TokenId,
    ) -> WindowResult<()> {
        let latest = st.latest.as_ref().ok_or(Error::IdentityMismatch)?;
        let input = MtpInput::from_target(
            binding,
            target,
            &self.draft,
            KnownNext { source: latest, next_token: expected },
            cache,
        )?;
        mtp::warm_step(binding, target, &mut self.draft, input, cache)?;
        if cancelled() {
            return Err(MtpWindowError::Cancelled);
        }
        Ok(())
    }

    /// Attempt both restores even when sticky CUDA failure prevents target restoration. Never return any tokens
    /// from this branch. The target closure records the forward failure first, then restores the target.
    fn scalar_rollback(
        &mut self,
        st: &ScalarState,
        error: MtpWindowError,
        restore_target: impl FnOnce(Option<Error>) -> Result<()>,
    ) -> Result<()> {
        let cause = if let MtpWindowError::Forward(cause) = error { Some(cause) } else { None };
        let target_restore = restore_target(cause);
        let draft_restore = match st.draft_priors.first() {
            Some(prior) => self.draft.restore(prior),
            // Only reachable if remint failed immediately after rewind:
            // no old-epoch access and the draft is already initial.
            None => Ok(()),
        };
        target_restore?;
        draft_restore
    }
}
