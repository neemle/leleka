//! Methods of `Flow`: `step`, `warm`, `observe`, `matches_state` and 8 more. Defines `CancelledWindow`.
//! Split out of `check_loaded` to keep its files under the line limit.

use super::{
    Chain, Collection, Error, Expected, Flow, MoeWeightCache, MtpDecoder, MtpWindowError, MtpWindowSpec,
    PostcommitCancellation, Prefix, QwenForward, Refs, ResetReplaySnapshot, Result, Stage, TRANSACTION_CAP,
    TargetStepProduct, TokenId, VOCAB, different_token, mtp, observe, row_matches,
};
// used only with some cargo features of this crate
#[allow(unused_imports)]
use super::{
    AssertUnwindSafe, DenseWeightCache, Dimension, DraftHeadOwners, Driver, InheritedKarArchive, KarPleCache,
    ModelBinding, MtpInput, MtpSession, MtpVerifiedWindow, MtpWindowRequest, OutputStage, PathBuf, Position,
    PrefillStepProduct, Qwen4ExpArtifact, QwenSession, Rc, ReadyMtpChunk, RefCell, Shared, StepSessions,
    VerificationChunk, VerificationSource, VerifiedGgufFile, WindowCaches, WindowOwners, collection, flow,
};
use crate::qwen_forward::mtp::KnownNext;

/// What the cancelled T3 window is compared with: the reference tokens, the two accepted row expectations and the tail
/// product the cancelled publication must drop.
struct CancelledWindow<'a> {
    refs: &'a Refs,
    expected0: &'a Expected,
    expected1: &'a Expected,
    expected_tail: Expected,
}

impl<'ctx> Flow<'_, 'ctx, '_, '_, '_, '_> {
    pub(super) fn step(&mut self, token: TokenId, position: u64) -> Result<TargetStepProduct> {
        let native = self.cache_slot.as_mut().unwrap();
        self.shared.step(&mut self.target, native, (token, position))
    }
    pub(super) fn warm(&mut self, draft: &mut MtpDecoder, source: &TargetStepProduct, token: TokenId) -> Result<()> {
        let native = self.cache_slot.as_mut().unwrap();
        draft.warm_retained(self.shared.binding, &mut self.target, KnownNext { source, next_token: token }, native)
    }
    pub(super) fn observe(&self, source: &TargetStepProduct) -> Expected {
        observe(self.shared.binding, &self.target, self.shared.output, source)
    }
    pub(super) fn matches_state(&self, expected: &ResetReplaySnapshot) -> bool {
        self.target.test_reset_replay_snapshot(self.shared.binding).unwrap().numeric_eq(expected)
    }
    pub(super) fn reset_to_fresh(&mut self) {
        QwenForward::reset(&mut self.target).unwrap();
        let ok = self.matches_state(&self.fresh);
        self.report.check(ok);
    }
    /// The scalar seed and the first two rows with the draft warmed over them.
    pub(super) fn reference_prefix(&mut self) -> Prefix {
        let (zero, binding) = (self.zero, self.shared.binding);
        let source = self.step(zero, 0).expect("scalar seed refused");
        let seed_expected = self.observe(&source);
        let seed = source.predicted(&self.target).unwrap();
        let mut draft = MtpDecoder::new(binding).unwrap();
        self.warm(&mut draft, &source, seed).expect("actual seed draft warm refused");
        let row0 = self.step(seed, 1).expect("scalar row0 refused");
        let expected0 = self.observe(&row0);
        let next = row0.predicted(&self.target).unwrap();
        self.warm(&mut draft, &row0, next).expect("actual row0 draft warm refused");
        let row1 = self.step(next, 2).expect("scalar row1 refused");
        let expected1 = self.observe(&row1);
        let expected_draft = draft.test_chunk_snapshot();
        let true_next = row1.predicted(&self.target).unwrap();
        let wrong = different_token(&[seed, next, true_next]);
        let tokens = (seed, next, wrong, true_next);
        Prefix { source, row0, row1, draft, seed_expected, expected0, expected1, expected_draft, tokens }
    }
    /// The continuation and the rejected-tail reference after a restore; every scalar product is then released.
    pub(super) fn reference_tail(&mut self, prefix: Prefix) -> Chain {
        let Prefix { source, row0, row1, mut draft, seed_expected, expected0, expected1, expected_draft, tokens } =
            prefix;
        let (seed, next, wrong, true_next) = tokens;
        let prior = self.target.checkpoint().unwrap();
        self.warm(&mut draft, &row1, true_next).expect("continuation draft warm refused");
        let continued = self.step(true_next, 3).expect("scalar continuation refused");
        let expected_continued = self.observe(&continued);
        let continued_draft = draft.test_chunk_snapshot();
        self.target.restore_checkpoint(&prior).unwrap();
        let tail = self.step(wrong, 3).expect("scalar rejected-tail reference refused");
        let expected_tail = self.observe(&tail);
        drop(tail);
        drop(continued);
        drop(row1);
        drop(row0);
        drop(source);
        drop(prior);
        drop(draft);
        self.shared.output.test_reset_replay_record(false).unwrap();
        let refs = Refs { seed, next, wrong, true_next, expected_draft, continued_draft };
        Chain { refs, seed_expected, expected0, expected1, expected_tail, expected_continued }
    }
    /// Closes the legacy cache, opens the explicit candidate cache and proves its seed identical to the scalar seed.
    pub(super) fn candidate_seed(&mut self, seed_expected: Expected) -> TargetStepProduct {
        let old = self.cache_slot.take().unwrap();
        self.report.check(old.close().is_ok());
        *self.cache_slot = Some(
            MoeWeightCache::new_native_integer_iq3_mmq(self.shared.binding, self.context.as_ref())
                .expect("explicit candidate cache refused"),
        );
        self.reset_to_fresh();
        self.shared.output.test_reset_replay_record(true).unwrap();
        let zero = self.zero;
        let source = self.step(zero, 0).expect("candidate seed refused");
        let seed_actual = self.observe(&source);
        self.report.check(
            seed_actual.logits == seed_expected.logits
                && seed_actual.residual == seed_expected.residual
                && seed_actual.state.numeric_eq(&seed_expected.state),
        );
        self.report.words += VOCAB + 10240;
        drop(seed_actual);
        drop(seed_expected);
        self.shared.output.test_reset_replay_record(false).unwrap();
        source
    }
    /// Refuse T4 and actual authoritative EOS before producer mutation.
    pub(super) fn refuse_windows(
        &mut self,
        source: &TargetStepProduct,
        refs: &Refs,
        decoder: &MtpDecoder,
        (target_before, draft_before): (&ResetReplaySnapshot, &mtp::MtpChunkNumericSnapshot),
    ) {
        let candidate = self.cache_slot.as_mut().unwrap();
        let four = [refs.seed, refs.next, refs.wrong, self.zero];
        let too_many = prepare_window!(self, candidate, (source, &four, None));
        self.report.check(matches!(too_many, Err(Error::InputAllocation)));
        drop(too_many);
        self.report.guards += 1;
        let at_eos = prepare_window!(self, candidate, (source, &[refs.seed], Some(refs.seed)));
        self.report.check(matches!(at_eos, Err(Error::IdentityMismatch)));
        drop(at_eos);
        self.report.guards += 1;
        let unchanged = self.matches_state(target_before) && decoder.test_chunk_eq(draft_before);
        self.report.check(unchanged);
    }
    /// ONE actual completed T3 transaction. Cancellation is at the private
    /// draft stage boundary after one real causal warm, before joint publish.
    pub(super) fn cancelled_publish(
        &mut self,
        source: &TargetStepProduct,
        window: CancelledWindow<'_>,
        decoder: &mut MtpDecoder,
        (target_before, draft_before): (&ResetReplaySnapshot, &mtp::MtpChunkNumericSnapshot),
    ) {
        let CancelledWindow { refs, expected0, expected1, expected_tail } = window;
        let collection = Collection::begin(3).unwrap();
        let candidate = self.cache_slot.as_mut().unwrap();
        let proposals = [refs.seed, refs.next, refs.wrong];
        let pending = prepare_window!(self, candidate, (source, &proposals, None)).expect("real T3 target refused");
        self.report.check(pending.accepted_rows() == 2);
        let rows = collection.finish().unwrap();
        self.report.check(row_matches(&rows[0], expected0));
        self.report.check(row_matches(&rows[1], expected1));
        self.report.check(row_matches(&rows[2], &expected_tail));
        self.report.words += 3 * (VOCAB + 10240);
        drop(rows);
        drop(expected_tail);
        let mut phase_calls = 0;
        let cancelled = pending.publish_joint(self.shared.binding, &mut decoder.draft, candidate, || {
            phase_calls += 1;
            phase_calls == 3
        });
        self.report.check(matches!(cancelled, Err(Error::Unsupported(Stage::Executor))) && phase_calls == 3);
        self.report.guards += 1;
        let unchanged = self.matches_state(target_before) && decoder.test_chunk_eq(draft_before);
        self.report.check(unchanged);
    }
    /// The first decoder warmed over the seed, the T4/EOS refusals, the cancelled T3 transaction and the restore.
    pub(super) fn first_window(
        &mut self,
        source: &TargetStepProduct,
        (refs, expected0, expected1): (&Refs, &Expected, &Expected),
        expected_tail: Expected,
    ) -> (MtpDecoder, ResetReplaySnapshot, mtp::MtpChunkNumericSnapshot) {
        let binding = self.shared.binding;
        let mut decoder = MtpDecoder::new(binding).unwrap();
        self.warm(&mut decoder, source, refs.seed).unwrap();
        let target_before = self.target.test_reset_replay_snapshot(binding).unwrap();
        let draft_before = decoder.test_chunk_snapshot();
        let target_prior = self.target.checkpoint().unwrap();
        let draft_prior = decoder.draft.checkpoint().unwrap();
        self.refuse_windows(source, refs, &decoder, (&target_before, &draft_before));
        let before = (&target_before, &draft_before);
        let window = CancelledWindow { refs, expected0, expected1, expected_tail };
        self.cancelled_publish(source, window, &mut decoder, before);
        self.report.check(self.target.restore_checkpoint(&target_prior).is_ok());
        self.report.check(decoder.draft.restore(&draft_prior).is_ok());
        drop(target_prior);
        drop(draft_prior);
        (decoder, target_before, draft_before)
    }
    /// The old product was invalidated by real rollback. Reset and recompute
    /// the seed; never relabel that product as a fresh origin. Existing caller publishes a real prefix, then its
    /// existing cancellation check fires from this exact event. No guessed global callback ordinal.
    pub(super) fn automatic_cancel(
        &mut self,
        source: TargetStepProduct,
        expected0: &Expected,
        target_before: &ResetReplaySnapshot,
    ) {
        drop(source);
        self.reset_to_fresh();
        let zero = self.zero;
        let source = self.step(zero, 0).expect("recovery seed refused");
        let mut decoder = MtpDecoder::new(self.shared.binding).unwrap();
        let automatic_draft_before = decoder.test_chunk_snapshot();
        let event = PostcommitCancellation::arm().unwrap();
        let collection = Collection::begin(1).unwrap();
        let spec = MtpWindowSpec::new(4, 1, None).unwrap();
        let candidate = self.cache_slot.as_mut().unwrap();
        let cancelled =
            self.shared.window(&mut decoder, (&mut self.target, candidate), (source, spec), || event.cancelled());
        self.report.check(event.cancelled() && matches!(cancelled, Err(MtpWindowError::Cancelled)));
        drop(cancelled);
        let actual = collection.finish().unwrap();
        self.report.check(row_matches(&actual[0], expected0));
        self.report.words += VOCAB + 10240;
        self.report.guards += 1;
        let unchanged = self.matches_state(target_before) && decoder.test_chunk_eq(&automatic_draft_before);
        self.report.check(unchanged);
        drop((actual, event, automatic_draft_before, decoder));
    }
}
