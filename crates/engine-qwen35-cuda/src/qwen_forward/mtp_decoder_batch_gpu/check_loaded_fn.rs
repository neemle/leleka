//! Moved out of the parent module by STRA-338: fn check_loaded (one body per phase of the authentic boundary).

#[allow(unused_imports)]
use super::*;
use crate::qwen_forward::mtp_decode::MtpVerifiedWindow;

fn position_at(position: u64) -> Position {
    Position::new(position, crate::qwen_forward::contract::position_dimension()).unwrap()
}

/// The window preparation of one flow against the candidate cache. The prepared window borrows the target session
/// alone, so the call is spelled out where the session and the report must stay separately borrowable.
macro_rules! prepare_window {
    ($flow:expr, $candidate:expr, ($source:expr, $proposals:expr, $eos:expr)) => {
        QwenForward::prepare_mtp_target_window(
            $flow.shared.binding,
            $source,
            $proposals,
            $eos,
            &mut $flow.target,
            $flow.shared.output,
            Some(&mut *$flow.shared.kar),
            $candidate,
            $flow.shared.dense,
            TRANSACTION_CAP,
            || false,
        )
    };
}
/// Ten complete snapshots + transaction peak and draft copies stay below
/// this explicit host cap; production transaction remains exactly512MiB.
fn admit_binding(binding: &ModelBinding) {
    assert!(ROW_CAP.checked_mul(10).unwrap() + TRANSACTION_CAP + 4 * 1024 * 1024 <= SNAPSHOT_CAP);
    assert_eq!(binding.layer_count(), 48);
    let disposition = binding.ordered_layers().iter().fold((0, 0), |(g, q), d| match d.kind() {
        crate::model_binding::qwen4exp_input::BoundLayerKind::Gdn => (g + 1, q),
        crate::model_binding::qwen4exp_input::BoundLayerKind::Qsa => (g, q + 1),
    });
    assert_eq!(disposition, (36, 12));
}

/// The loan of the loaded stages every scalar step, window preparation and decoder window runs against.
struct Shared<'a, 'o, 'p, 'k, 'd> {
    binding: &'a ModelBinding,
    output: &'a OutputStage<'o, 'p>,
    dense: &'a DenseWeightCache<'d>,
    kar: &'a mut KarPleCache<'k>,
}

impl Shared<'_, '_, '_, '_, '_> {
    fn step<'ctx>(
        &mut self,
        target: &mut QwenSession<'ctx>,
        native: &mut MoeWeightCache<'ctx>,
        (token, position): (TokenId, u64),
    ) -> Result<TargetStepProduct> {
        QwenForward::step_for_mtp_cached(
            self.binding,
            token,
            position_at(position),
            target,
            self.output,
            Some(&mut *self.kar),
            Some(native),
            Some(self.dense),
        )
    }
    fn window<'ctx>(
        &mut self,
        decoder: &mut MtpDecoder,
        (target, cache): (&mut QwenSession<'ctx>, &mut MoeWeightCache<'ctx>),
        (source, spec): (TargetStepProduct, MtpWindowSpec),
        cancelled: impl FnMut() -> bool,
    ) -> std::result::Result<MtpVerifiedWindow, MtpWindowError> {
        decoder.window(
            self.binding,
            source,
            target,
            self.output,
            Some(&mut *self.kar),
            cache,
            self.dense,
            spec,
            cancelled,
        )
    }
}

/// The tokens and draft snapshots every later phase compares against.
struct Refs {
    seed: TokenId,
    next: TokenId,
    wrong: TokenId,
    true_next: TokenId,
    expected_draft: mtp::MtpChunkNumericSnapshot,
    continued_draft: mtp::MtpChunkNumericSnapshot,
}
/// The scalar references; the single-use ones are consumed (and dropped) by the phase that last needs them.
struct Chain {
    refs: Refs,
    seed_expected: Expected,
    expected0: Expected,
    expected1: Expected,
    expected_tail: Expected,
    expected_continued: Expected,
}
/// The actual scalar seed, first and second rows and the draft warmed over them.
struct Prefix {
    source: TargetStepProduct,
    row0: TargetStepProduct,
    row1: TargetStepProduct,
    draft: MtpDecoder,
    seed_expected: Expected,
    expected0: Expected,
    expected1: Expected,
    expected_draft: mtp::MtpChunkNumericSnapshot,
    tokens: (TokenId, TokenId, TokenId, TokenId),
}
struct Flow<'a, 'ctx, 'o, 'p, 'k, 'd> {
    shared: Shared<'a, 'o, 'p, 'k, 'd>,
    context: &'ctx Rc<leleka_cuda_driver::Context<'ctx>>,
    cache_slot: &'a mut Option<MoeWeightCache<'ctx>>,
    target: QwenSession<'ctx>,
    report: Report,
    fresh: ResetReplaySnapshot,
    zero: TokenId,
}

impl<'a, 'ctx, 'o, 'p, 'k, 'd> Flow<'a, 'ctx, 'o, 'p, 'k, 'd> {
    fn open(
        shared: Shared<'a, 'o, 'p, 'k, 'd>,
        context: &'ctx Rc<leleka_cuda_driver::Context<'ctx>>,
        cache_slot: &'a mut Option<MoeWeightCache<'ctx>>,
    ) -> Self {
        let binding = shared.binding;
        let zero = TokenId::new(0, Dimension::new(VOCAB as u64).unwrap()).unwrap();
        let target = QwenSession::for_binding_on_shared_device(binding, Rc::clone(context));
        let fresh = target.test_reset_replay_snapshot(binding).unwrap();
        let mut report = Report::default();
        report.predicates.try_reserve_exact(40).unwrap();
        shared.output.test_reset_replay_record(true).unwrap();
        Self { shared, context, cache_slot, target, report, fresh, zero }
    }
}

impl<'ctx> Flow<'_, 'ctx, '_, '_, '_, '_> {
    fn step(&mut self, token: TokenId, position: u64) -> Result<TargetStepProduct> {
        let native = self.cache_slot.as_mut().unwrap();
        self.shared.step(&mut self.target, native, (token, position))
    }
    fn warm(&mut self, draft: &mut MtpDecoder, source: &TargetStepProduct, token: TokenId) -> Result<()> {
        let native = self.cache_slot.as_mut().unwrap();
        draft.warm_retained(self.shared.binding, &mut self.target, source, token, native)
    }
    fn observe(&self, source: &TargetStepProduct) -> Expected {
        observe(self.shared.binding, &self.target, self.shared.output, source)
    }
    fn matches_state(&self, expected: &ResetReplaySnapshot) -> bool {
        self.target.test_reset_replay_snapshot(self.shared.binding).unwrap().numeric_eq(expected)
    }
    fn reset_to_fresh(&mut self) {
        QwenForward::reset(&mut self.target).unwrap();
        let ok = self.matches_state(&self.fresh);
        self.report.check(ok);
    }
    /// The scalar seed and the first two rows with the draft warmed over them.
    fn reference_prefix(&mut self) -> Prefix {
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
    fn reference_tail(&mut self, prefix: Prefix) -> Chain {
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
    fn candidate_seed(&mut self, seed_expected: Expected) -> TargetStepProduct {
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
    fn refuse_windows(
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
    fn cancelled_publish(
        &mut self,
        source: &TargetStepProduct,
        (refs, expected0, expected1): (&Refs, &Expected, &Expected),
        expected_tail: Expected,
        decoder: &mut MtpDecoder,
        (target_before, draft_before): (&ResetReplaySnapshot, &mtp::MtpChunkNumericSnapshot),
    ) {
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
    fn first_window(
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
        self.cancelled_publish(source, (refs, expected0, expected1), expected_tail, &mut decoder, before);
        self.report.check(self.target.restore_checkpoint(&target_prior).is_ok());
        self.report.check(decoder.draft.restore(&draft_prior).is_ok());
        drop(target_prior);
        drop(draft_prior);
        (decoder, target_before, draft_before)
    }
    /// The old product was invalidated by real rollback. Reset and recompute
    /// the seed; never relabel that product as a fresh origin. Existing caller publishes a real prefix, then its
    /// existing cancellation check fires from this exact event. No guessed global callback ordinal.
    fn automatic_cancel(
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
    /// Automatic full restore invalidates the consumed source. Recover via
    /// genuine reset/forward, never a clone/remint of that stale capability; then verify a SomeEOS prefix.
    fn eos_prefix(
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
    fn max_one(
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
    fn idle_window(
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
    fn no_advance(&mut self, mut decoder: MtpDecoder, latest: TargetStepProduct) {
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

pub(super) fn check_loaded<'ctx>(
    binding: &ModelBinding,
    context: &'ctx Rc<leleka_cuda_driver::Context<'ctx>>,
    output: &OutputStage<'_, '_>,
    kar: &mut KarPleCache<'_>,
    cache_slot: &mut Option<MoeWeightCache<'ctx>>,
    dense: &DenseWeightCache<'_>,
) -> Report {
    admit_binding(binding);
    let mut flow = Flow::open(Shared { binding, output, dense, kar }, context, cache_slot);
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
