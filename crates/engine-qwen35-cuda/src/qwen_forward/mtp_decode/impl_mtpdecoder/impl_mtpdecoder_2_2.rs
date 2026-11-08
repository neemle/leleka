//! Moved out of the parent module by STRA-338: impl MtpDecoder (2).

#[allow(unused_imports)]
use super::*;

use super::batched_support::*;
use crate::qwen_forward::mtp::MtpCheckpoint;

impl MtpDecoder {
    /// Selected only by the existing explicit IQ3 integer/native Down policy.
    /// Draft depth remains configured; target batch capacity is separately
    /// admitted. Only predictions consumed by that capacity are generated/countable.
    #[allow(clippy::too_many_arguments)]
    pub(in super::super) fn window_batched<'driver>(
        &mut self,
        binding: &ModelBinding,
        source: TargetStepProduct,
        target: &mut QwenSession<'driver>,
        output: &OutputStage<'_, '_>,
        mut kar_cache: Option<&mut KarPleCache<'_>>,
        cache: &mut MoeWeightCache<'driver>,
        dense_cache: &DenseWeightCache<'_>,
        spec: MtpWindowSpec,
        mut cancelled: impl FnMut() -> bool,
    ) -> WindowResult<MtpVerifiedWindow> {
        let plan = match self.batched_plan(binding, &source, target, cache, &spec, &mut cancelled)? {
            Ok(plan) => plan,
            Err(eos) => return Ok(MtpVerifiedWindow { tokens: Vec::new(), latest: source, eos, draft_steps: 0 }),
        };
        let (target_prior, mut st) = (target.checkpoint()?, self.batched_state(&plan)?);
        let cx = BatchedCtx::new(binding, &source, output, dense_cache, &spec, plan);
        match self.batched_body(&cx, target, &mut kar_cache, cache, &mut cancelled, &mut st) {
            Ok((latest, eos, draft_steps)) => Ok(MtpVerifiedWindow { tokens: st.tokens, latest, eos, draft_steps }),
            Err(error) => Err(self.batched_rollback(target, &st, error, |t| t.restore_checkpoint(&target_prior))),
        }
    }

    /// Validate the source and size the window. `Err(eos)` is a trivially empty window.
    fn batched_plan(
        &self,
        binding: &ModelBinding,
        source: &TargetStepProduct,
        target: &QwenSession<'_>,
        cache: &MoeWeightCache<'_>,
        spec: &MtpWindowSpec,
        cancelled: &mut impl FnMut() -> bool,
    ) -> WindowResult<std::result::Result<BatchedPlan, bool>> {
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
        let limit = window_limit(source_position, spec.depth, spec.remaining)?;
        Ok(Ok(self.batched_sizing(binding, source, target, cache, spec.eos, first, limit)?))
    }

    fn require_batched_admission(&self, cache: &MoeWeightCache<'_>) -> Result<()> {
        if self.kv_prefill.is_some() || !cache.requires_iq3_mmq_admission() {
            return Err(Error::IdentityMismatch);
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn batched_sizing(
        &self,
        binding: &ModelBinding,
        source: &TargetStepProduct,
        target: &QwenSession<'_>,
        cache: &MoeWeightCache<'_>,
        eos: Option<TokenId>,
        first: TokenId,
        limit: usize,
    ) -> Result<BatchedPlan> {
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
        target: &mut QwenSession<'driver>,
        kar_cache: &mut Option<&mut KarPleCache<'_>>,
        cache: &mut MoeWeightCache<'driver>,
        cancelled: &mut impl FnMut() -> bool,
        st: &mut BatchedState,
    ) -> WindowResult<(TargetStepProduct, bool, usize)> {
        let (first_seed, draft_steps) = self.batched_draft_chain(cx, target, cache, cancelled, st)?;
        self.batched_rewind(cx, target, cache, cancelled, st, first_seed)?;
        if cancelled() {
            return Err(MtpWindowError::Cancelled);
        }
        let product = self.batched_window(cx, target, kar_cache, cache, cancelled, st)?;
        batched_after_publish(cx.binding, cache, cancelled)?;
        let eos = Some(product.predicted(target)?) == cx.eos;
        Ok((product, eos, draft_steps))
    }

    fn batched_draft_chain(
        &mut self,
        cx: &BatchedCtx<'_, '_, '_, '_>,
        target: &mut QwenSession<'_>,
        cache: &mut MoeWeightCache<'_>,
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
            let input = self.batched_chain_input(cx, target, cache, previous.as_ref(), candidate)?;
            let seed_frame = plan.seed_frame(previous.is_none(), &input);
            let product = mtp::step(binding, StepSessions { target, draft: &mut self.draft }, input, cx.output, cache)?;
            first_seed = self.capture_seed(plan, seed_frame)?.or(first_seed);
            st.candidates.push(product.predicted(binding, target)?);
            previous = Some(product);
        }
        Ok((first_seed, st.candidates.len().checked_sub(1).ok_or(Error::Overflow)?))
    }

    /// Retain the first-seed checkpoint beside its frame when the first draft step asked for reuse.
    fn capture_seed(&self, plan: &BatchedPlan, frame: Option<mtp::MtpFrame>) -> Result<FirstSeed> {
        frame.map(|frame| Ok((self.draft.checkpoint_first_seed(plan.seed_host_charge)?, frame))).transpose()
    }

    fn batched_chain_input(
        &self,
        cx: &BatchedCtx<'_, '_, '_, '_>,
        target: &QwenSession<'_>,
        cache: &MoeWeightCache<'_>,
        previous: Option<&mtp::MtpStepProduct>,
        candidate: TokenId,
    ) -> Result<MtpInput> {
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
        seed: &MtpCheckpoint,
        frame: &mtp::MtpFrame,
    ) -> WindowResult<()> {
        let (binding, source) = (cx.binding, cx.source);
        source.mtp_source(binding, target)?;
        if source.predicted(target)? != frame.token() || source.position(target)? != frame.position() {
            return Err(Error::IdentityMismatch.into());
        }
        self.draft.restore_first_seed(binding, target, frame, seed, &mut st.draft_priors[0])?;
        Ok(())
    }

    /// Rewind the transient draft chain: restore the retained first seed, or restore, remint and re-warm.
    fn batched_rewind(
        &mut self,
        cx: &BatchedCtx<'_, '_, '_, '_>,
        target: &mut QwenSession<'_>,
        cache: &mut MoeWeightCache<'_>,
        cancelled: &mut impl FnMut() -> bool,
        st: &mut BatchedState,
        first_seed: FirstSeed,
    ) -> WindowResult<()> {
        let (binding, source) = (cx.binding, cx.source);
        if let Some((seed, frame)) = first_seed {
            return self.batched_restore_seed(cx, target, st, &seed, &frame);
        }
        self.draft.restore(&st.draft_priors[0])?;
        st.draft_priors.clear();
        // The old speculative epoch is unusable after rewind. Failure
        // rollback retains only this new checkpoint; no nested warm rewind.
        st.draft_priors.push(self.draft.checkpoint()?);
        if cancelled() {
            return Err(MtpWindowError::Cancelled);
        }
        let next = KnownNext { source, next_token: cx.plan.first };
        let input = MtpInput::from_target(binding, target, &self.draft, next, cache)?;
        mtp::warm_step(binding, target, &mut self.draft, input, cache)?;
        Ok(())
    }

    /// Prepare the joint target window over the accepted candidate prefix, then publish it. Capacity was reserved
    /// before work; accepted IDs/counters are assembled before either owner commits and stay private on error. The
    /// previous refill completes after genuine draft compute but before target window journal allocation,
    /// preserving the shared host cap.
    fn batched_window<'driver>(
        &mut self,
        cx: &BatchedCtx<'_, '_, '_, '_>,
        target: &mut QwenSession<'driver>,
        kar_cache: &mut Option<&mut KarPleCache<'_>>,
        cache: &mut MoeWeightCache<'driver>,
        cancelled: &mut impl FnMut() -> bool,
        st: &mut BatchedState,
    ) -> WindowResult<TargetStepProduct> {
        let (binding, plan) = (cx.binding, &cx.plan);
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
