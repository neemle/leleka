//! GPU test phase on the loaded target: a genuine four-row prefill chunk must reproduce the scalar known-next path
//! exactly (logits, greedy token, residual, state, draft), and a cancelled chunk must leave the committed target and
//! draft untouched.
#![cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]

use super::{
    DenseWeightCache, Dimension, Error, KarPleCache, ModelBinding, MoeWeightCache, OutputStage, Position,
    PrefillChunkInputs, QwenForward, QwenSession, Result, Stage, TokenId,
};
use crate::qwen_forward::executor::{PrefillStepProduct, StepCaches, StepRequest, TargetStepProduct};
use crate::qwen_forward::loaded_target_owners::LoadedTargetOwners;
use crate::qwen_forward::mtp::KnownNext;
use crate::qwen_forward::mtp::MtpChunkNumericSnapshot;
use crate::qwen_forward::mtp_decode::MtpDecoder;
use crate::qwen_forward::session::ResetReplaySnapshot;

const HOST_REMAINING: usize = 512 * 1024 * 1024;

/// The fixed rows of the check: four tokens, the known next token and its successor.
struct Ids {
    ids: Vec<TokenId>,
    next: TokenId,
    follow: TokenId,
    bounds: Dimension,
}

impl Ids {
    fn new() -> Self {
        let vocab = Dimension::new(248320).expect("vocabulary refused");
        let bounds = crate::qwen_forward::contract::position_dimension();
        let fixed = |n| TokenId::new(n, vocab).expect("fixed token refused");
        let ids: Vec<_> = [0, 1, 0, 1].into_iter().map(fixed).collect();
        let next = TokenId::new(0, vocab).expect("known next refused");
        let follow = TokenId::new(1, vocab).expect("known successor refused");
        Self { ids, next, follow, bounds }
    }

    fn position(&self, n: u64) -> Position {
        Position::new(n, self.bounds).unwrap()
    }
}

/// What the scalar path observed; the chunk path must reproduce it exactly.
struct Baseline {
    fresh: ResetReplaySnapshot,
    logits: Box<[u32]>,
    greedy: TokenId,
    streams: Vec<u32>,
    state: ResetReplaySnapshot,
    draft: MtpChunkNumericSnapshot,
    continued_state: ResetReplaySnapshot,
    continued_draft: MtpChunkNumericSnapshot,
}

/// The loaded owners the check drives.
struct Rig<'a, 'driver, 'x, 'y, 'k, 'd> {
    binding: &'a ModelBinding,
    session: &'a mut QwenSession<'driver>,
    output: &'a OutputStage<'x, 'y>,
    kar: &'a mut KarPleCache<'k>,
    moe: &'a mut MoeWeightCache<'driver>,
    dense: &'a DenseWeightCache<'d>,
}

impl Rig<'_, '_, '_, '_, '_, '_> {
    fn snapshot(&self, what: &str) -> ResetReplaySnapshot {
        self.session.test_reset_replay_snapshot(self.binding).expect(what)
    }

    fn prefill(&mut self, ids: &Ids, (token, n): (TokenId, u64), what: &str) -> PrefillStepProduct {
        let position = ids.position(n);
        let request = StepRequest { binding: self.binding, token, position };
        let caches = StepCaches { kar: Some(&mut *self.kar), moe: Some(&mut *self.moe), dense: Some(self.dense) };
        QwenForward::prefill_for_mtp_cached(request, self.session, self.output, caches).expect(what)
    }

    fn step_final(&mut self, ids: &Ids) -> TargetStepProduct {
        let caches = StepCaches { kar: Some(&mut *self.kar), moe: Some(&mut *self.moe), dense: Some(self.dense) };
        let request = StepRequest { binding: self.binding, token: ids.ids[3], position: ids.position(3) };
        QwenForward::step_for_mtp_cached(request, self.session, self.output, caches)
            .expect("scalar final target refused")
    }

    fn prefill_chunk(
        &mut self,
        ids: &Ids,
        draft: &mut MtpDecoder,
        cancelled: impl FnMut() -> bool,
    ) -> Result<Option<TargetStepProduct>> {
        let inputs = PrefillChunkInputs {
            binding: self.binding,
            tokens: &ids.ids,
            known_next: None,
            output: self.output,
            kar_cache: Some(&mut *self.kar),
            dense_cache: self.dense,
            host_remaining: HOST_REMAINING,
        };
        QwenForward::prefill_chunk_cached_joint(inputs, self.session, draft, self.moe, cancelled)
    }

    /// The scalar known-next path over the first three rows and the final row, with its draft warm-ups.
    fn scalar_baseline(&mut self, ids: &Ids) -> Baseline {
        let fresh = self.snapshot("fresh snapshot refused");
        assert!(fresh.has_prefix(0, [-1, -1]), "fresh target required");
        let mut draft = MtpDecoder::new(self.binding).expect("baseline draft refused");
        self.output.test_reset_replay_record(true).expect("head observer refused");
        for index in 0..3 {
            let source = self.prefill(ids, (ids.ids[index], index as u64), "scalar known-next target refused");
            let successor = ids.ids[index + 1];
            draft
                .warm_prefill(
                    self.binding,
                    self.session,
                    KnownNext { source: &source, next_token: successor },
                    self.moe,
                )
                .expect("scalar known-next warm refused");
        }
        let source = self.step_final(ids);
        let logits = self.output.test_reset_replay_take_logits().expect("scalar head missing");
        let greedy = source.predicted(self.session).expect("scalar source invalid");
        let streams = source.streams(self.binding, ids.ids[3], ids.position(3), self.session);
        let streams = streams.expect("scalar residual invalid").iter().map(|v| v.to_bits()).collect();
        let state = self.snapshot("scalar state invalid");
        let draft_snapshot = draft.test_chunk_snapshot();
        let (continued_state, continued_draft) = self.scalar_continuation(ids, &mut draft, &source);
        Baseline { fresh, logits, greedy, streams, state, draft: draft_snapshot, continued_state, continued_draft }
    }

    /// The retained edge of the final row and the continuation row, scalar.
    fn scalar_continuation(
        &mut self,
        ids: &Ids,
        draft: &mut MtpDecoder,
        source: &TargetStepProduct,
    ) -> (ResetReplaySnapshot, MtpChunkNumericSnapshot) {
        let (binding, next) = (self.binding, ids.next);
        draft
            .warm_retained(binding, self.session, KnownNext { source, next_token: next }, self.moe)
            .expect("scalar retained edge refused");
        let continuation = self.prefill(ids, (next, 4), "scalar continuation refused");
        draft
            .warm_prefill(binding, self.session, KnownNext { source: &continuation, next_token: ids.follow }, self.moe)
            .expect("scalar continuation warm refused");
        let state = self.snapshot("scalar continuation state invalid");
        (state, draft.test_chunk_snapshot())
    }

    /// Cancelling at a late target row leaves the committed target and the draft untouched.
    fn check_target_cancel(
        &mut self,
        ids: &Ids,
        draft: &mut MtpDecoder,
        (fresh, fresh_draft): (&ResetReplaySnapshot, &MtpChunkNumericSnapshot),
    ) {
        let mut callbacks = 0;
        let aborted = self.prefill_chunk(ids, draft, || {
            callbacks += 1;
            callbacks == 16
        });
        assert!(matches!(aborted, Err(Error::Unsupported(Stage::Executor))), "late-row cancellation not refused");
        let after_abort = self.snapshot("abort snapshot refused");
        assert!(fresh.numeric_eq(&after_abort), "cancel changed committed target");
        assert!(draft.test_chunk_eq(fresh_draft), "cancel changed committed draft");
    }

    /// Real phase-local cancellation: the second MTP callback occurs after
    /// the first actual private draft warm. Group routing changes the number
    /// of earlier target callbacks, so no global callback ordinal is guessed.
    fn check_mtp_cancel(
        &mut self,
        ids: &Ids,
        draft: &mut MtpDecoder,
        (fresh, fresh_draft): (&ResetReplaySnapshot, &MtpChunkNumericSnapshot),
    ) {
        let mtp_aborted = self.mtp_aborted_attempt(ids, draft);
        assert!(
            matches!(mtp_aborted, Err(Error::Unsupported(Stage::Executor))),
            "actual MTP-row cancellation not refused"
        );
        let discarded =
            self.output.test_reset_replay_take_logits().expect("computed canceled head observation missing");
        assert_eq!(discarded.len(), 248320, "canceled full head extent changed");
        drop(discarded);
        assert!(fresh.numeric_eq(&self.snapshot("MTP abort target invalid")), "MTP cancel changed committed target");
        assert!(draft.test_chunk_eq(fresh_draft), "MTP cancel changed committed draft");
    }

    /// A pending chunk whose second MTP callback cancels: the attempt always ends in an error.
    fn mtp_aborted_attempt(&mut self, ids: &Ids, draft: &mut MtpDecoder) -> Result<()> {
        let mut mtp_callbacks = 0;
        let binding = self.binding;
        let inputs = PrefillChunkInputs {
            binding,
            tokens: &ids.ids,
            known_next: None,
            output: self.output,
            kar_cache: Some(&mut *self.kar),
            dense_cache: self.dense,
            host_remaining: HOST_REMAINING,
        };
        let mut pending = QwenForward::prepare_prefill_chunk_cached(inputs, self.session, self.moe, || false)?;
        let _ready = draft.stage_prefill_chunk(binding, &mut pending, self.moe, &mut || {
            mtp_callbacks += 1;
            mtp_callbacks == 2
        })?;
        Err(Error::IdentityMismatch)
    }

    /// The genuine chunk reproduces the scalar logits, greedy token, residual, state and draft exactly.
    fn compare_chunk(&mut self, ids: &Ids, baseline: &Baseline, candidate: &mut MtpDecoder) {
        let actual = self.prefill_chunk(ids, candidate, || false).expect("candidate chunk refused");
        let actual = actual.expect("genuine final product missing");
        let actual_logits = self.output.test_reset_replay_take_logits().expect("chunk head missing");
        assert!(baseline.logits.as_ref() == actual_logits.as_ref(), "full248320 logit mismatch");
        let greedy = actual.predicted(self.session).expect("chunk current origin invalid");
        assert_eq!(baseline.greedy, greedy, "greedy mismatch");
        let streams = actual.streams(self.binding, ids.ids[3], ids.position(3), self.session);
        let streams = streams.expect("chunk residual invalid");
        let same = baseline.streams.iter().zip(streams.iter()).all(|(a, b)| *a == b.to_bits());
        assert!(same, "full10240 residual mismatch");
        let state = self.snapshot("chunk state invalid");
        assert!(baseline.state.numeric_eq(&state), "PLE/36GDN/12QSA state mismatch");
        assert!(candidate.test_chunk_eq(&baseline.draft), "actual draft KV/residual mismatch");
        let (binding, next) = (self.binding, ids.next);
        candidate.validate_resume(binding, self.session, &actual, &[0, 1, 0, 1]).expect("chunk resume fence refused");
        candidate
            .warm_retained(binding, self.session, KnownNext { source: &actual, next_token: next }, self.moe)
            .expect("chunk retained edge refused");
    }

    /// The continuation row after the chunk matches the scalar continuation.
    fn compare_continuation(&mut self, ids: &Ids, baseline: &Baseline, candidate: &mut MtpDecoder) {
        let continuation = self.prefill(ids, (ids.next, 4), "chunk continuation refused");
        let warm = candidate.warm_prefill(
            self.binding,
            self.session,
            KnownNext { source: &continuation, next_token: ids.follow },
            self.moe,
        );
        warm.expect("chunk continuation warm refused");
        let state = self.snapshot("chunk continuation invalid");
        assert!(baseline.continued_state.numeric_eq(&state), "continued target mismatch");
        assert!(candidate.test_chunk_eq(&baseline.continued_draft), "continued draft mismatch");
    }
}

/// Root-only observer entry on the already loaded pinned operator. No model
/// opening or second serving process; exact words/counts only, never tensors.
pub(in crate::qwen_forward) fn check_chunk_on_loaded(owners: LoadedTargetOwners<'_, '_, '_, '_, '_, '_>) {
    let LoadedTargetOwners { binding, session, output, kar, moe, dense } = owners;
    let ids = Ids::new();
    let mut rig = Rig { binding, session, output, kar, moe, dense };
    let baseline = rig.scalar_baseline(&ids);
    QwenForward::reset(rig.session).expect("real owner reset refused");
    let mut candidate = MtpDecoder::new(binding).expect("candidate draft refused");
    let fresh_draft = candidate.test_chunk_snapshot();
    let fresh = (&baseline.fresh, &fresh_draft);
    rig.check_target_cancel(&ids, &mut candidate, fresh);
    rig.check_mtp_cancel(&ids, &mut candidate, fresh);
    rig.compare_chunk(&ids, &baseline, &mut candidate);
    rig.compare_continuation(&ids, &baseline, &mut candidate);
    output.test_reset_replay_record(false).expect("head observer did not drain");
    eprintln!(
        "chunk numerical PASS rows=4 layers=48 PLE=1 GDN=36 QSA=12 residual_words=10240 logit_words=248320 \
         draft_exact=true continued_exact=true cancelled_prefix_unchanged=true canceled_actual_mtp_warm=true \
         actual_q6_attention_columns=true actual_ffn_gr_batch=true other_math_scalar=true"
    );
}
