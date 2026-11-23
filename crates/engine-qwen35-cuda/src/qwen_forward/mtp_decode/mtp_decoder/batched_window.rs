//! The batched MTP window: draft chain, rewind, then the joint target window (IQ3 integer/native Down policy).

use super::{
    Error, KnownNext, MoeWeightCache, MtpDecoder, MtpInput, MtpVerifiedWindow, MtpWindowError, MtpWindowRequest,
    QwenForward, QwenSession, Result, StepSessions, TargetStepProduct, TokenId, VerificationChunk, VerificationSource,
    WindowCaches, WindowOwners, first_seed_reuse_enabled, mtp, needed_draft_predictions, reserve, window_limit,
    window_stage_error,
};

use super::batched_window_plan::*;
use crate::qwen_forward::mtp::RetainedFirstSeed;

impl MtpDecoder {
    /// Selected only by the existing explicit IQ3 integer/native Down policy.
    /// Draft depth remains configured; target batch capacity is separately
    /// admitted. Only predictions consumed by that capacity are generated/countable.
    pub(in super::super) fn window_batched<'driver>(
        &mut self,
        request: MtpWindowRequest<'_>,
        mut owners: WindowOwners<'_, 'driver, '_, '_, '_, '_>,
        mut cancelled: impl FnMut() -> bool,
    ) -> WindowResult<MtpVerifiedWindow> {
        let plan = match self.batched_plan(&request, owners.target, owners.cache, &mut cancelled)? {
            Ok(plan) => plan,
            Err(eos) => {
                return Ok(MtpVerifiedWindow { tokens: Vec::new(), latest: request.source, eos, draft_steps: 0 });
            }
        };
        let (target_prior, mut st) = (owners.target.checkpoint()?, self.batched_state(&plan)?);
        let cx = BatchedCtx::new(&request, owners.output, owners.dense_cache, plan);
        match self.batched_body(&cx, &mut owners, &mut cancelled, &mut st) {
            Ok((latest, eos, draft_steps)) => Ok(MtpVerifiedWindow { tokens: st.tokens, latest, eos, draft_steps }),
            Err(error) => {
                Err(self.batched_rollback(owners.target, &st, error, |t| t.restore_checkpoint(&target_prior)))
            }
        }
    }

    /// Validate the source and size the window. `Err(eos)` is a trivially empty window.
    fn batched_plan(
        &self,
        request: &MtpWindowRequest<'_>,
        target: &QwenSession<'_>,
        cache: &MoeWeightCache<'_>,
        cancelled: &mut impl FnMut() -> bool,
    ) -> WindowResult<std::result::Result<BatchedPlan, bool>> {
        let MtpWindowRequest { binding, source, spec } = request;
        source.mtp_source(binding, target)?;
        let first = source.predicted(target)?;
        let source_position = source.position(target)?.get();
        if cancelled() {
            return Err(MtpWindowError::Cancelled);
        }
        if let Some(eos) = trivial_window(spec, first) {
            return Ok(Err(eos));
        }
        self.require_batched_admission(cache)?;
        let limit = window_limit(source_position, spec.depth, spec.remaining, binding.input_constants().bound_cells())?;
        Ok(Ok(self.batched_sizing(request, target, cache, WindowHead { first, limit })?))
    }

    fn require_batched_admission(&self, cache: &MoeWeightCache<'_>) -> Result<()> {
        if self.kv_prefill.is_some() || !cache.requires_iq3_mmq_admission() {
            return Err(Error::IdentityMismatch);
        }
        Ok(())
    }

    fn batched_sizing(
        &self,
        request: &MtpWindowRequest<'_>,
        target: &QwenSession<'_>,
        cache: &MoeWeightCache<'_>,
        head: WindowHead,
    ) -> Result<BatchedPlan> {
        let (binding, source, eos) = (request.binding, &request.source, request.spec.eos);
        let WindowHead { first, limit } = head;
        let reuse_first_seed = limit > 1 && first_seed_reuse_enabled(cache);
        let seed_host_charge = if reuse_first_seed { self.draft.first_seed_host_charge()? } else { 0 };
        let host_remaining = self.prefill_host_remaining(512 * 1024 * 1024)?;
        let host_remaining = if reuse_first_seed {
            host_remaining.checked_sub(seed_host_charge).ok_or(Error::InputAllocation)?
        } else {
            host_remaining
        };
        // Pure complete-state admission before any draft/canonical mutation.
        let budget = capacity_budget(cache, host_remaining)?;
        let source = VerificationSource { product: source, eos };
        let capacity = QwenForward::mtp_target_window_capacity(binding, source, target, limit, budget)?;
        Ok(BatchedPlan { first, limit, reuse_first_seed, seed_host_charge, host_remaining, capacity })
    }

    fn batched_state(&mut self, plan: &BatchedPlan) -> Result<BatchedState> {
        let mut draft_priors = reserve(1)?;
        draft_priors.push(self.draft.checkpoint()?);
        let mut candidates = reserve(plan.limit + 1)?;
        candidates.push(plan.first);
        let tokens = reserve(plan.capacity)?;
        Ok(BatchedState { draft_priors, candidates, tokens })
    }

    /// Draft chain, rewind (first-seed restore or fresh warm), then the joint target window.
    fn batched_body<'driver>(
        &mut self,
        cx: &BatchedCtx<'_, '_, '_, '_>,
        owners: &mut WindowOwners<'_, 'driver, '_, '_, '_, '_>,
        cancelled: &mut impl FnMut() -> bool,
        st: &mut BatchedState,
    ) -> WindowResult<(TargetStepProduct, bool, usize)> {
        let (first_seed, draft_steps) = self.batched_draft_chain(cx, owners, cancelled, st)?;
        match first_seed {
            Some(seed) => self.batched_restore_seed(cx, owners.target, st, &seed)?,
            None => self.batched_rewarm(cx, owners, cancelled, st)?,
        }
        if cancelled() {
            return Err(MtpWindowError::Cancelled);
        }
        let product = self.batched_window(cx, owners, cancelled, st)?;
        batched_after_publish(cx.binding, owners.cache, cancelled)?;
        let eos = Some(product.predicted(owners.target)?) == cx.eos;
        Ok((product, eos, draft_steps))
    }

    fn batched_draft_chain(
        &mut self,
        cx: &BatchedCtx<'_, '_, '_, '_>,
        owners: &mut WindowOwners<'_, '_, '_, '_, '_, '_>,
        cancelled: &mut impl FnMut() -> bool,
        st: &mut BatchedState,
    ) -> WindowResult<(FirstSeed, usize)> {
        let (binding, plan) = (cx.binding, &cx.plan);
        let mut previous = None;
        let mut first_seed = None;
        for _ in 0..needed_draft_predictions(plan.capacity, plan.limit)? {
            let Some(candidate) = next_candidate(st, cx.eos, cancelled)? else {
                break;
            };
            let input = self.batched_chain_input(cx, owners, previous.as_ref(), candidate)?;
            let seed_frame = plan.seed_frame(previous.is_none(), &input);
            let sessions = StepSessions { target: &mut *owners.target, draft: &mut self.draft };
            let product = mtp::step(binding, sessions, input, cx.output, owners.cache)?;
            first_seed = self.capture_seed(plan, seed_frame)?.or(first_seed);
            st.candidates.push(product.predicted(binding, owners.target)?);
            previous = Some(product);
        }
        Ok((first_seed, st.candidates.len().checked_sub(1).ok_or(Error::Overflow)?))
    }

    /// Retain the first-seed checkpoint beside its frame when the first draft step asked for reuse.
    fn capture_seed(&self, plan: &BatchedPlan, frame: Option<mtp::MtpFrame>) -> Result<FirstSeed> {
        let checkpoint = |frame| {
            Ok(RetainedFirstSeed { checkpoint: self.draft.checkpoint_first_seed(plan.seed_host_charge)?, frame })
        };
        frame.map(checkpoint).transpose()
    }

    fn batched_chain_input(
        &self,
        cx: &BatchedCtx<'_, '_, '_, '_>,
        owners: &WindowOwners<'_, '_, '_, '_, '_, '_>,
        previous: Option<&mtp::MtpStepProduct>,
        candidate: TokenId,
    ) -> Result<MtpInput> {
        let (target, cache) = (&*owners.target, &*owners.cache);
        match previous {
            Some(product) => MtpInput::from_previous(cx.binding, target, &self.draft, product, cache),
            None => {
                let next = KnownNext { source: cx.source, next_token: candidate };
                MtpInput::from_target(cx.binding, target, &self.draft, next, cache)
            }
        }
    }

    /// Recheck the authoritative target source before coupled restore. The seed is now the actual committed draft;
    /// dropping its extra checkpoint precedes target journal/catchup allocation.
    fn batched_restore_seed(
        &mut self,
        cx: &BatchedCtx<'_, '_, '_, '_>,
        target: &QwenSession<'_>,
        st: &mut BatchedState,
        seed: &RetainedFirstSeed,
    ) -> WindowResult<()> {
        let (binding, source, frame) = (cx.binding, cx.source, &seed.frame);
        source.mtp_source(binding, target)?;
        if source.predicted(target)? != frame.token() || source.position(target)? != frame.position() {
            return Err(Error::IdentityMismatch.into());
        }
        self.draft.restore_first_seed(binding, target, seed, &mut st.draft_priors[0])?;
        Ok(())
    }

    /// Rewind the transient draft chain without a retained first seed: restore, remint and re-warm.
    fn batched_rewarm(
        &mut self,
        cx: &BatchedCtx<'_, '_, '_, '_>,
        owners: &mut WindowOwners<'_, '_, '_, '_, '_, '_>,
        cancelled: &mut impl FnMut() -> bool,
        st: &mut BatchedState,
    ) -> WindowResult<()> {
        let (binding, source) = (cx.binding, cx.source);
        self.draft.restore(&st.draft_priors[0])?;
        st.draft_priors.clear();
        // The old speculative epoch is unusable after rewind. Failure
        // rollback retains only this new checkpoint; no nested warm rewind.
        st.draft_priors.push(self.draft.checkpoint()?);
        if cancelled() {
            return Err(MtpWindowError::Cancelled);
        }
        let next = KnownNext { source, next_token: cx.plan.first };
        let input = MtpInput::from_target(binding, owners.target, &self.draft, next, owners.cache)?;
        mtp::warm_step(binding, owners.target, &mut self.draft, input, owners.cache)?;
        Ok(())
    }

    /// Prepare the joint target window over the accepted candidate prefix, then publish it. Capacity was reserved
    /// before work; accepted IDs/counters are assembled before either owner commits and stay private on error. The
    /// previous refill completes after genuine draft compute but before target window journal allocation,
    /// preserving the shared host cap.
    fn batched_window<'driver>(
        &mut self,
        cx: &BatchedCtx<'_, '_, '_, '_>,
        owners: &mut WindowOwners<'_, 'driver, '_, '_, '_, '_>,
        cancelled: &mut impl FnMut() -> bool,
        st: &mut BatchedState,
    ) -> WindowResult<TargetStepProduct> {
        let (binding, plan) = (cx.binding, &cx.plan);
        let WindowOwners { target, kar_cache, cache, .. } = owners;
        let rows = plan.capacity.min(plan.limit).min(st.candidates.len());
        poll_before_window(binding, cache)?;
        let mut fired = false;
        let (source, eos, output, dense) = (cx.source, cx.eos, cx.output, cx.dense_cache);
        let (kar, proposals, host) = (kar_cache.as_deref_mut(), &st.candidates[..rows], plan.host_remaining);
        let observer = observe_cancel(cancelled, &mut fired);
        let source = VerificationSource { product: source, eos };
        let chunk = VerificationChunk { binding, source, proposals, output, dense_cache: dense, host_remaining: host };
        let prepared = QwenForward::prepare_mtp_target_window(chunk, target, kar, cache, observer);
        let pending = prepared.map_err(|error| window_stage_error(error, fired))?;
        cx.check_accepted(pending.accepted_rows(), rows)?;
        st.tokens.extend_from_slice(&st.candidates[..pending.accepted_rows()]);
        let mut fired = false;
        let observer = observe_cancel(cancelled, &mut fired);
        let caches = WindowCaches { moe: cache, dense: Some(dense) };
        let published = pending.publish_joint_with_gdn_replay(binding, &mut self.draft, caches, observer);
        published.map_err(|error| window_stage_error(error, fired))
    }

    /// Attempt BOTH full restores even when the first is refused by poison. Retain the primary error; never
    /// return private IDs. The target closure restores the target checkpoint.
    fn batched_rollback<'driver>(
        &mut self,
        target: &mut QwenSession<'driver>,
        st: &BatchedState,
        error: MtpWindowError,
        restore_target: impl FnOnce(&mut QwenSession<'driver>) -> Result<()>,
    ) -> MtpWindowError {
        if let MtpWindowError::Forward(cause) = error {
            target.note_mtp_failure(&cause);
        }
        let target_restore = restore_target(target);
        let draft_restore = match st.draft_priors.first() {
            Some(prior) => self.draft.restore(prior),
            None => Ok(()), // remint failed before actual catchup
        };
        if let Err(cause) = target_restore {
            target.note_mtp_failure(&cause);
        }
        #[cfg(test)]
        if target_restore.is_err() || draft_restore.is_err() {
            eprintln!("MTP candidate rollback primary={error:?} target={target_restore:?} draft={draft_restore:?}");
        }
        let _ = draft_restore;
        error
    }
}
