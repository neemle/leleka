//! The scalar MTP window: draft chain, rewind, then verified catch-up one target step at a time.

use super::{
    DenseWeightCache, Error, KnownNext, ModelBinding, MtpDecoder, MtpInput, MtpVerifiedWindow, MtpWindowError,
    MtpWindowRequest, MtpWindowSpec, OutputStage, Position, QwenForward, QwenSession, Result, StepSessions,
    TargetStepProduct, TokenId, WindowOwners, mtp, reserve, window_limit,
};

use crate::qwen_forward::executor::{StepCaches, StepRequest};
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
    /// The authoritative target prediction the next candidate is checked against.
    expected: TokenId,
}

/// The target product and the candidate token the first draft step of a chain is anchored to.
#[derive(Clone, Copy)]
struct DraftAnchor<'a> {
    latest: Option<&'a TargetStepProduct>,
    candidate: TokenId,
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
    let limit = window_limit(source_position, spec.depth, spec.remaining, binding.input_constants().bound_cells())?;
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
    pub(crate) fn window_scalar(
        &mut self,
        request: MtpWindowRequest<'_>,
        mut owners: WindowOwners<'_, '_, '_, '_, '_, '_>,
        mut cancelled: impl FnMut() -> bool,
    ) -> WindowResult<MtpVerifiedWindow> {
        let MtpWindowRequest { binding, source, spec } = request;
        let start = scalar_start(binding, &source, owners.target, &spec, &mut cancelled)?;
        let (first, source_position, limit) = match start {
            Ok(start) => start,
            Err(eos) => return Ok(empty_window(source, eos)),
        };
        let (target_prior, mut state) = (owners.target.checkpoint()?, self.scalar_state(first, source, limit)?);
        let (output, dense_cache) = (owners.output, owners.dense_cache);
        let cx = ScalarCtx { binding, output, dense_cache, eos: spec.eos, limit, source_position };
        match self.scalar_body(&cx, &mut owners, &mut cancelled, &mut state) {
            Ok((product, eos, draft_steps)) => Ok(verified_window(state.tokens, product, eos, draft_steps)),
            Err(error) => {
                let restore = |cause: Option<Error>| {
                    cause.inspect(|cause| owners.target.note_mtp_failure(cause));
                    owners.target.restore_checkpoint(&target_prior)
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
        Ok(ScalarState { draft_priors, candidates, tokens, latest: Some(source), expected: first })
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
        owners: &mut WindowOwners<'_, '_, '_, '_, '_, '_>,
        cancelled: &mut impl FnMut() -> bool,
        st: &mut ScalarState,
    ) -> WindowResult<(TargetStepProduct, bool, usize)> {
        self.scalar_draft_chain(cx, owners, cancelled, st)?;
        let draft_steps = st.candidates.len() - 1;
        self.draft.restore(&st.draft_priors[0])?;
        st.draft_priors.clear();
        st.draft_priors.push(self.draft.checkpoint()?);
        let (expected, mut eos) = self.scalar_verify(cx, owners, cancelled, st)?;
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
        owners: &mut WindowOwners<'_, '_, '_, '_, '_, '_>,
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
            let anchor = DraftAnchor { latest: st.latest.as_ref(), candidate };
            let input = self.scalar_chain_input(cx, owners, previous.as_ref(), anchor)?;
            let sessions = StepSessions { target: &mut *owners.target, draft: &mut self.draft };
            let product = mtp::step(cx.binding, sessions, input, cx.output, owners.cache)?;
            st.candidates.push(product.predicted(cx.binding, owners.target)?);
            previous = Some(product);
        }
        Ok(())
    }

    fn scalar_chain_input(
        &self,
        cx: &ScalarCtx<'_, '_, '_, '_>,
        owners: &WindowOwners<'_, '_, '_, '_, '_, '_>,
        previous: Option<&mtp::MtpStepProduct>,
        anchor: DraftAnchor<'_>,
    ) -> Result<MtpInput> {
        let (target, cache) = (&*owners.target, &*owners.cache);
        match previous {
            Some(product) => MtpInput::from_previous(cx.binding, target, &self.draft, product, cache),
            None => {
                let latest = anchor.latest.ok_or(Error::IdentityMismatch)?;
                let next = KnownNext { source: latest, next_token: anchor.candidate };
                MtpInput::from_target(cx.binding, target, &self.draft, next, cache)
            }
        }
    }

    /// The authoritative target prediction controls both acceptance and EOS. A draft-only EOS cannot end a target
    /// generation.
    fn scalar_verify(
        &mut self,
        cx: &ScalarCtx<'_, '_, '_, '_>,
        owners: &mut WindowOwners<'_, '_, '_, '_, '_, '_>,
        cancelled: &mut impl FnMut() -> bool,
        st: &mut ScalarState,
    ) -> WindowResult<(TokenId, bool)> {
        let mut eos = false;
        for index in 0..cx.limit.min(st.candidates.len()) {
            if cancelled() {
                return Err(MtpWindowError::Cancelled);
            }
            if Some(st.expected) == cx.eos {
                eos = true;
                break;
            }
            let candidate = st.candidates[index];
            if candidate != st.expected {
                break;
            }
            self.scalar_accept(cx, owners, cancelled, st)?;
            st.tokens.push(candidate);
        }
        Ok((st.expected, eos))
    }

    /// Rebuild persistent cell i from CURRENT actual target R_i and verified token i+1 before target advancement
    /// invalidates R_i. Do not call warm(): its nested rewind would invalidate this window's fresh-epoch rollback
    /// checkpoint on failure. The new prediction is read while the product is still current and becomes the next
    /// expected token.
    fn scalar_accept(
        &mut self,
        cx: &ScalarCtx<'_, '_, '_, '_>,
        owners: &mut WindowOwners<'_, '_, '_, '_, '_, '_>,
        cancelled: &mut impl FnMut() -> bool,
        st: &mut ScalarState,
    ) -> WindowResult<()> {
        let binding = cx.binding;
        let position = cx.next_position(st.tokens.len())?;
        self.scalar_warm(binding, owners, cancelled, st)?;
        let position = Position::new(position, crate::qwen_forward::contract::position_dimension())?;
        let request = StepRequest { binding, token: st.expected, position };
        let kar = owners.kar_cache.as_deref_mut();
        let caches = StepCaches { kar, moe: Some(&mut *owners.cache), dense: Some(cx.dense_cache) };
        let product = QwenForward::step_for_mtp_cached(request, owners.target, cx.output, caches)?;
        st.expected = product.predicted(owners.target)?;
        st.latest = Some(product);
        Ok(())
    }

    /// Warm the persistent draft cell from the current target product, then honour cancellation.
    fn scalar_warm(
        &mut self,
        binding: &ModelBinding,
        owners: &mut WindowOwners<'_, '_, '_, '_, '_, '_>,
        cancelled: &mut impl FnMut() -> bool,
        st: &ScalarState,
    ) -> WindowResult<()> {
        let latest = st.latest.as_ref().ok_or(Error::IdentityMismatch)?;
        let next = KnownNext { source: latest, next_token: st.expected };
        let input = MtpInput::from_target(binding, owners.target, &self.draft, next, owners.cache)?;
        mtp::warm_step(binding, owners.target, &mut self.draft, input, owners.cache)?;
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
