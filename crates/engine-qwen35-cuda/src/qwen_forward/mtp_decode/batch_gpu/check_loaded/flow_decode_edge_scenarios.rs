//! Methods of `Flow`: `eos_prefix`, `max_one`, `idle_window`, `no_advance`. Functions: `check_loaded`.
//! Split out of `check_loaded` to keep its files under the line limit.

use super::{
    Chain, Collection, Expected, Flow, MoeWeightCache, MtpDecoder, MtpWindowSpec, QwenForward, Rc, Refs, Report,
    ResetReplaySnapshot, Shared, TRANSACTION_CAP, TargetStepProduct, TokenId, VOCAB, admit_binding, mtp, row_matches,
};
// used only with some cargo features of this crate
#[allow(unused_imports)]
use super::{
    AssertUnwindSafe, DenseWeightCache, Dimension, DraftHeadOwners, Driver, Error, InheritedKarArchive, KarPleCache,
    KnownNext, ModelBinding, MtpInput, MtpSession, MtpVerifiedWindow, MtpWindowRequest, OutputStage, PathBuf, Position,
    PrefillStepProduct, Qwen4ExpArtifact, QwenSession, ReadyMtpChunk, RefCell, Result, Stage, StepSessions,
    VerificationChunk, VerificationSource, VerifiedGgufFile, WindowCaches, WindowOwners, collection, flow,
};

impl<'ctx> Flow<'_, 'ctx, '_, '_, '_, '_> {
    /// Automatic full restore invalidates the consumed source. Recover via
    /// genuine reset/forward, never a clone/remint of that stale capability; then verify a SomeEOS prefix.
    pub(super) fn eos_prefix(
        &mut self,
        refs: &Refs,
        (expected0, expected1): (Expected, Expected),
        (target_before, draft_before): (ResetReplaySnapshot, mtp::MtpChunkNumericSnapshot),
    ) -> (MtpDecoder, TargetStepProduct) {
        let binding = self.shared.binding;
        self.reset_to_fresh();
        let zero = self.zero;
        let source = self.step(zero, 0).expect("automatic caller cancellation recovery refused");
        let mut decoder = MtpDecoder::new(binding).unwrap();
        self.warm(&mut decoder, &source, refs.seed).unwrap();
        let candidate = self.cache_slot.as_mut().unwrap();
        let proposals = [refs.seed, refs.next, refs.wrong];
        let pending = prepare_window!(self, candidate, (&source, &proposals, Some(refs.wrong)))
            .expect("SomeEOS accepted prefix refused");
        self.report.check(pending.accepted_rows() == 2);
        let latest =
            pending.publish_joint(binding, &mut decoder.draft, candidate, || false).expect("real jointprefix refused");
        let state_ok = self.matches_state(&expected1.state);
        self.report.check(state_ok);
        self.report.check(decoder.test_chunk_eq(&refs.expected_draft));
        let (_, _, streams, _) = latest.mtp_source(binding, &self.target).unwrap();
        self.report.check(
            latest.predicted(&self.target).unwrap() == expected1.head
                && streams.iter().map(|v| v.to_bits()).eq(expected1.residual.iter().copied()),
        );
        drop((expected0, expected1, target_before, draft_before));
        (decoder, latest)
    }
    /// Actual wired caller: remaining=1 must not consume more than one true
    /// target token; this also exercises speculative rewind + head-free catchup.
    pub(super) fn max_one(
        &mut self,
        refs: &Refs,
        expected_continued: Expected,
        decoder: &mut MtpDecoder,
        latest: TargetStepProduct,
    ) -> TargetStepProduct {
        let collection = Collection::begin(1).unwrap();
        let spec = MtpWindowSpec::new(4, 1, None).unwrap();
        let candidate = self.cache_slot.as_mut().unwrap();
        let window = self
            .shared
            .window(decoder, (&mut self.target, candidate), (latest, spec), || false)
            .expect("actual max1 decoder caller refused");
        let observed = collection.finish().unwrap();
        self.report.check(row_matches(&observed[0], &expected_continued));
        let (tokens, latest, stopped) = window.into_parts();
        self.report.check(tokens == vec![refs.true_next] && !stopped);
        let state_ok = self.matches_state(&expected_continued.state);
        self.report.check(state_ok);
        self.report.check(decoder.test_chunk_eq(&refs.continued_draft));
        self.report.words += VOCAB + 10240;
        drop(observed);
        drop(expected_continued);
        latest
    }
    /// A window with nothing to advance (`remaining` zero or an authoritative EOS) does no draft work and returns
    /// the same genuine committed source.
    pub(super) fn idle_window(
        &mut self,
        decoder: &mut MtpDecoder,
        latest: TargetStepProduct,
        (remaining, eos, stopped_expected): (usize, Option<TokenId>, bool),
    ) -> TargetStepProduct {
        let spec = MtpWindowSpec::new(4, remaining, eos).unwrap();
        let candidate = self.cache_slot.as_mut().unwrap();
        let window = self.shared.window(decoder, (&mut self.target, candidate), (latest, spec), || false).unwrap();
        self.report.check(window.tokens().is_empty() && window.draft_steps() == 0);
        let (_, latest, stopped) = window.into_parts();
        self.report.check(stopped == stopped_expected);
        self.report.guards += 1;
        latest
    }
    /// Zero remaining and authoritative EOS require no advance, draft work or publication.
    pub(super) fn no_advance(&mut self, mut decoder: MtpDecoder, latest: TargetStepProduct) {
        let before = self.target.test_reset_replay_snapshot(self.shared.binding).unwrap();
        let draft_before = decoder.test_chunk_snapshot();
        let latest = self.idle_window(&mut decoder, latest, (0, None, false));
        let eos = latest.predicted(&self.target).unwrap();
        let latest = self.idle_window(&mut decoder, latest, (4, Some(eos), true));
        let unchanged = self.matches_state(&before) && decoder.test_chunk_eq(&draft_before);
        self.report.check(unchanged);
        drop(latest);
        drop(decoder);
        drop(before);
        drop(draft_before);
        self.reset_to_fresh();
    }
}

pub(in super::super) fn check_loaded<'ctx>(
    shared: Shared<'_, '_, '_, '_, '_>,
    context: &'ctx Rc<leleka_cuda_driver::Context<'ctx>>,
    cache_slot: &mut Option<MoeWeightCache<'ctx>>,
) -> Report {
    admit_binding(shared.binding);
    let mut flow = Flow::open(shared, context, cache_slot);
    let prefix = flow.reference_prefix();
    let Chain { refs, seed_expected, expected0, expected1, expected_tail, expected_continued } =
        flow.reference_tail(prefix);
    let source = flow.candidate_seed(seed_expected);
    let (first_decoder, target_before, draft_before) =
        flow.first_window(&source, (&refs, &expected0, &expected1), expected_tail);
    flow.automatic_cancel(source, &expected0, &target_before);
    let (mut decoder, latest) = flow.eos_prefix(&refs, (expected0, expected1), (target_before, draft_before));
    let latest = flow.max_one(&refs, expected_continued, &mut decoder, latest);
    flow.no_advance(decoder, latest);
    drop(first_decoder);
    flow.report
}
