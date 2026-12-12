//! Disposable, real-owner numerical observation. Never an actor publication gate.
//! Forced inputs are public IDs; no expected model tensors or invented state.
use super::combined_changed_boundary_proof::rig::Owners;
use super::{
    AtomicBool, EvaluationExecution, FinishReason, Generation, GenerationSink, ModelBinding, MtpContinuation, Shared,
    SystemClock, Tokenizer, generate_mtp_resume, platform_activity,
};
#[cfg(feature = "preview-path")]
use super::{
    DenseWeightCache, Dimension, KarPleCache, MoeWeightCache, MtpDecoder, OutputStage, QwenSession, TargetStepProduct,
    TokenId,
};
use crate::qwen_forward::mtp::KnownNext;
use crate::qwen_forward::mtp_decode::DraftHeadOwners;
use crate::qwen_forward::{mtp::PrefixDraftSnapshot, session::ResetReplaySnapshot};

const PREFIX: [u32; 3] = [0, 1, 0];
const COMPLETE: [u32; 5] = [0, 1, 0, 1, 0];
const HOST_LIMIT: usize = 1024 * 1024 * 1024;
// Two full target snapshots + their live sessions, complete draft windows,
// residual/logit observations and bounded metadata. Actual fixed corpus uses
// only four draft cells; this conservatively charges the full 32768-cell window.
const SNAPSHOT_BOUND: usize = 36 * (786432 + 30720) * 4
    + 9 * 10240 * 4
    + 12 * (2 * 2048 * 5 + (128 + 384 + 128) * 4)
    + 2 * 32768 * 1024
    + 2 * 10240 * 4
    + 248320 * 4
    + 65536;

struct ObservedPrefix {
    target: ResetReplaySnapshot,
    draft: PrefixDraftSnapshot,
    residual: Box<[u32]>,
    logits: Box<[u32]>,
    greedy: u32,
}

fn observe(
    binding: &ModelBinding,
    session: &QwenSession<'_>,
    output: &OutputStage<'_, '_>,
    continuation: &MtpContinuation,
) -> ObservedPrefix {
    assert!(continuation.tokens == COMPLETE, "actual target committed IDs differ");
    let target = session.test_reset_replay_snapshot(binding).expect("actual complete target state observation refused");
    assert!(target.has_prefix(5, [1, 0]), "target position/predecessors differ");
    let draft = continuation
        .decoder
        .test_prefix_snapshot(binding, session, &continuation.product, &continuation.tokens)
        .expect("actual complete draft state observation refused");
    assert!(draft.has_prefix(4, 0), "draft known-next edge metadata differs");
    let residual = continuation
        .product
        .test_prefix_residual(binding, session)
        .expect("actual current residual observation refused");
    let greedy = continuation.product.predicted(session).expect("actual greedy origin refused").get();
    // Executor captures ONLY the target's actual full finite logits. Draft
    // mtp_greedy never writes this observation; no reconstructed logits.
    let logits = output.test_reset_replay_take_logits().expect("actual complete target logits observation missing");
    assert_eq!(residual.len(), 10240);
    assert_eq!(logits.len(), 248320);
    assert_observation_charge(&target, &draft, residual.len(), logits.len());
    ObservedPrefix { target, draft, residual, logits, greedy }
}

fn assert_observation_charge(
    target: &ResetReplaySnapshot,
    draft: &PrefixDraftSnapshot,
    residual_words: usize,
    logit_words: usize,
) {
    let charge = target
        .retained_bytes()
        .and_then(|n| n.checked_add(draft.retained_bytes()?))
        .and_then(|n| n.checked_add(residual_words.checked_mul(4)?))
        .and_then(|n| n.checked_add(logit_words.checked_mul(4)?))
        .expect("observation charge overflow");
    assert!(charge <= SNAPSHOT_BOUND, "observation exceeds declared host bound");
}

struct Inputs<'a, 'ctx, 'driver> {
    binding: &'a ModelBinding,
    output: &'a OutputStage<'ctx, 'driver>,
    kar: &'a mut KarPleCache<'ctx>,
    moe: &'a mut MoeWeightCache<'ctx>,
    dense: &'a DenseWeightCache<'ctx>,
    tokenizer: &'a Tokenizer,
    shared: Shared,
    cancel: AtomicBool,
    eos: u32,
}
/// The target steps of the reference, each warming the draft on the known next ID; returns the final product.
fn reference_pass<'ctx, 'driver>(
    run: &mut Generation<'_, 'ctx, 'driver, SystemClock>,
    decoder: &mut MtpDecoder,
    vocabulary: Dimension,
) -> TargetStepProduct {
    let mut latest = None;
    for (position, &token) in COMPLETE.iter().enumerate() {
        let product = match run.target_step(token, position) {
            Ok(product) => product,
            Err(_) => panic!("reference full target step failed"),
        };
        if let Some(&next) = COMPLETE.get(position + 1) {
            let next = TokenId::new(u64::from(next), vocabulary).expect("reference known-next refused");
            let edge = KnownNext { source: &product, next_token: next };
            decoder
                .warm(run.binding, run.session, edge, DraftHeadOwners { output: run.output, cache: run.moe_cache })
                .expect("reference actual full draft step failed");
        }
        latest = Some(product);
    }
    latest.expect("reference full final product absent")
}

impl<'a, 'ctx, 'driver> Inputs<'a, 'ctx, 'driver> {
    /// The genuine generator over the borrowed owners, forced to the MTP path.
    fn generation<'g>(
        &'g mut self,
        session: &'g mut QwenSession<'ctx>,
        sink: &'g GenerationSink,
    ) -> Generation<'g, 'ctx, 'driver, SystemClock> {
        Generation {
            measurement: None,
            execution: EvaluationExecution::Native,
            binding: self.binding,
            output: self.output,
            kar_cache: Some(&mut *self.kar),
            moe_cache: &mut *self.moe,
            dense_cache: self.dense,
            session,
            tokenizer: self.tokenizer,
            sink,
            cancel: &self.cancel,
            shared: &self.shared,
            context_tokens: 128,
            eos: self.eos,
            mtp: true,
            clock: SystemClock,
        }
    }

    fn reference(&mut self, session: &mut QwenSession<'ctx>) -> MtpContinuation {
        let binding = self.binding;
        let (sink, stream) = GenerationSink::bounded_channel(16).expect("reference queue refused");
        let mut run = self.generation(session, &sink);
        let vocabulary = Dimension::new(248320).expect("reference vocabulary refused");
        let mut decoder = MtpDecoder::new(binding).expect("reference draft refused");
        let product = reference_pass(&mut run, &mut decoder, vocabulary);
        drop(stream);
        decoder
            .validate_resume(binding, run.session, &product, &COMPLETE)
            .expect("reference actual complete source validation refused");
        MtpContinuation { decoder, product, tokens: COMPLETE.to_vec() }
    }

    fn advance(
        &mut self,
        session: &mut QwenSession<'ctx>,
        prompt: &[u32],
        prior: Option<MtpContinuation>,
        expected_reuse: u64,
    ) -> MtpContinuation {
        let (sink, stream) = GenerationSink::bounded_channel(16).expect("numeric observation queue refused");
        let mut pending = None;
        let result = generate_mtp_resume(self.generation(session, &sink), prompt, 1, prior, &mut pending);
        let usage = match result {
            Ok((FinishReason::Length | FinishReason::Stop, usage)) => usage,
            _ => panic!("genuine forced-input generation failed"),
        };
        assert_eq!(usage.input_tokens, prompt.len() as u64);
        assert_eq!(usage.reused_input_tokens, expected_reuse);
        // No consumer closes transport while the genuine generator publishes.
        drop(stream);
        let continuation = pending.expect("fully validated mathematical continuation missing");
        assert!(continuation.tokens == prompt, "emitted unconsumed prediction entered prefix key");
        continuation
    }
}

/// The loaded owners match the proof's expectations and both sessions are fresh.
fn assert_loaded_preconditions(binding: &ModelBinding, sessions: [&QwenSession<'_>; 2]) {
    assert!(SNAPSHOT_BOUND.checked_mul(4).is_some_and(|n| n <= HOST_LIMIT));
    assert_eq!(binding.layer_count(), 48);
    assert!(binding.kar_ple_binding().is_some());
    assert!(binding.mtp_weights().is_ok());
    for session in sessions {
        assert!(
            session
                .test_reset_replay_snapshot(binding)
                .expect("fresh actual session observation refused")
                .has_prefix(0, [-1, -1])
        );
    }
}

/// The reference: the full head, nonresident QSA, five forced IDs in one pass on the fresh session.
fn reference_observation<'ctx>(
    inputs: &mut Inputs<'_, 'ctx, '_>,
    resumed_session: &QwenSession<'ctx>,
    fresh_session: &mut QwenSession<'ctx>,
) -> ObservedPrefix {
    let (binding, output) = (inputs.binding, inputs.output);
    output.test_reset_replay_record(true).expect("actual logit observation refused");
    crate::qwen_forward::qsa_index::combined_qsa_observer::reset_counts();
    let fresh =
        crate::qwen_forward::qsa_index::combined_qsa_observer::without_residency(|| inputs.reference(fresh_session));
    let expected = observe(binding, fresh_session, output, &fresh);
    assert_eq!(
        crate::qwen_forward::qsa_index::combined_qsa_observer::counts(),
        (60, 0),
        "reference did not execute all original nonresident QSA selections"
    );
    assert!(
        fresh.decoder.validate_resume(binding, resumed_session, &fresh.product, &fresh.tokens).is_err(),
        "reference source must refuse rival session"
    );
    expected
}

/// The candidate: three forced IDs, then the complete five reusing the retained three.
fn candidate_observation<'ctx>(
    inputs: &mut Inputs<'_, 'ctx, '_>,
    resumed_session: &mut QwenSession<'ctx>,
    fresh_session: &QwenSession<'ctx>,
) -> ObservedPrefix {
    let (binding, output) = (inputs.binding, inputs.output);
    let prefix = inputs.advance(resumed_session, &PREFIX, None, 0);
    let resumed = inputs.advance(resumed_session, &COMPLETE, Some(prefix), 3);
    let actual = observe(binding, resumed_session, output, &resumed);
    assert_eq!(
        crate::qwen_forward::qsa_index::combined_qsa_observer::counts(),
        (60, 60),
        "candidate did not execute all resident QSA selections"
    );
    let (reload, append, reuse) = crate::qwen_forward::qsa_index::combined_qsa_observer::actions();
    assert_eq!(reload, 12, "candidate must reload exactly one actual fresh state per QSA layer");
    assert_eq!(append + reuse, 48, "candidate incremental QSA action coverage differs");
    assert!(append >= 12, "candidate never published completed pooled block row");
    assert!(resumed.decoder.validate_resume(binding, resumed_session, &resumed.product, &resumed.tokens).is_ok());
    assert!(
        resumed.decoder.validate_resume(binding, fresh_session, &resumed.product, &resumed.tokens).is_err(),
        "retained source must refuse rival session"
    );
    actual
}

/// The resumed and the fresh session a prefix comparison runs on.
pub(super) struct PrefixSessions<'a, 'ctx> {
    pub(super) resumed: &'a mut QwenSession<'ctx>,
    pub(super) fresh: &'a mut QwenSession<'ctx>,
}

/// Borrow already loaded real owners; no file opening, model replacement or
/// GPU scheduling here. Root/SDET alone select and execute an ignored GPU test.
/// Actual actor terminal_admit remains Stop-only; this test deliberately
/// consumes a validated mathematical pending continuation independently.
pub(super) fn check_on_loaded<'ctx>(
    binding: &ModelBinding,
    owners: &mut Owners<'ctx>,
    tokenizer: &Tokenizer,
    eos: u32,
    sessions: PrefixSessions<'_, 'ctx>,
) {
    let Owners { output, kar, moe, dense } = owners;
    let output = &*output;
    let dense = &*dense;
    let PrefixSessions { resumed: resumed_session, fresh: fresh_session } = sessions;
    assert_loaded_preconditions(binding, [&*resumed_session, &*fresh_session]);
    let shared =
        Shared { ready: true.into(), shutdown: false.into(), active: None.into(), activity: platform_activity() };
    let mut inputs =
        Inputs { binding, output, kar, moe, dense, tokenizer, shared, cancel: AtomicBool::new(false), eos };
    let expected = reference_observation(&mut inputs, resumed_session, fresh_session);
    let actual = candidate_observation(&mut inputs, resumed_session, fresh_session);
    assert!(expected.target.numeric_eq(&actual.target), "complete target numerical state differs");
    assert!(expected.draft.numeric_eq(&actual.draft), "complete active draft numerical state differs");
    assert!(expected.residual == actual.residual, "current target residual bits differ");
    assert!(expected.logits == actual.logits, "full actual target logits bits differ");
    assert_eq!(expected.greedy, actual.greedy, "actual current greedy differs");
    output.test_reset_replay_record(false).expect("actual logit observation cleanup refused");
    eprintln!(
        "combined numeric PASS reference=full_head_nonresident_FIRST candidate=resident_headfree3+2_vs_5 reused=3 \
         target_layers=48 gdn=36 qsa=12 draft_cells=4 logits=248320 exact_bits=true"
    );
}
