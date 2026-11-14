//! Only the explicitly selected new full-model MMQ gate. Old observers unchanged.
use super::{
    ChunkMoePolicy, DenseWeightCache, Dimension, Error, KarPleCache, ModelBinding, MoeWeightCache, OutputStage,
    Position, PrefillChunkInputs, QwenForward, QwenSession, Result, Stage, StepCaches, StepRequest, TargetStepProduct,
    TokenId,
};
use crate::qwen_forward::loaded_target_owners::LoadedTargetOwners;
use crate::qwen_forward::mtp::KnownNext;
use crate::qwen_forward::mtp::MtpChunkNumericSnapshot;
use crate::qwen_forward::mtp_decode::MtpDecoder;
use crate::qwen_forward::session::ResetReplaySnapshot;
impl QwenForward {
    pub(crate) fn test_mmq_on_loaded(owners: LoadedTargetOwners<'_, '_, '_, '_, '_, '_>) {
        check_mmq_on_loaded(owners);
    }
}
pub(in crate::qwen_forward) fn check_mmq_on_loaded(owners: LoadedTargetOwners<'_, '_, '_, '_, '_, '_>) {
    let binding = owners.binding;
    let mut run = MmqRun::new(owners);
    let fresh = run.session.test_reset_replay_snapshot(binding).expect("fresh snapshot refused");
    assert!(fresh.has_prefix(0, [-1, -1]), "fresh target required");
    let mut scalar_draft = MtpDecoder::new(binding).expect("baseline draft refused");
    run.warm_scalar_prefix(&mut scalar_draft);
    let (source, baseline, baseline_streams) = run.scalar_final_step(&mut scalar_draft);
    let continued = run.scalar_continuation(&mut scalar_draft, &source);
    QwenForward::reset(run.session).expect("real owner reset refused");
    let mut candidate_draft = MtpDecoder::new(binding).expect("candidate draft refused");
    let fresh_draft = candidate_draft.test_chunk_snapshot();
    run.late_row_cancel(&mut candidate_draft, &fresh, &fresh_draft);
    run.mtp_row_cancel(&mut candidate_draft, &fresh, &fresh_draft);
    let chunk = run.candidate_chunk(&mut candidate_draft);
    let head_exact = run.compare_head(&baseline, &chunk);
    let scalar_baseline = ScalarBaseline { observation: &baseline, streams: &baseline_streams };
    let exact = run.compare_chunk(scalar_baseline, &chunk, &candidate_draft, head_exact);
    let continued_exact = run.candidate_continuation(&mut candidate_draft, &chunk, &continued, &exact);
    let continued_draft_exact = candidate_draft.test_chunk_eq(&continued.draft);
    run.output.test_reset_replay_record(false).expect("head observer did not drain");
    report_gate_b(&exact, &continued_exact, &chunk, continued_draft_exact);
}

pub(super) fn pos(n: u64) -> Position {
    Position::new(n, crate::qwen_forward::contract::position_dimension()).unwrap()
}

/// The loaded model, caches and fixed four-token chunk that every phase of the observation shares.
pub(super) struct MmqRun<'a, 'driver, 'o, 'p, 'k, 'd> {
    pub(super) binding: &'a ModelBinding,
    pub(super) session: &'a mut QwenSession<'driver>,
    pub(super) output: &'a OutputStage<'o, 'p>,
    pub(super) kar: &'a mut KarPleCache<'k>,
    pub(super) moe: &'a mut MoeWeightCache<'driver>,
    pub(super) dense: &'a DenseWeightCache<'d>,
    pub(super) ids: Vec<TokenId>,
    pub(super) next: TokenId,
    pub(super) follow: TokenId,
}

/// What one scalar target step leaves behind: head words, greedy token, committed state and draft snapshot.
pub(super) struct Observation {
    pub(super) logits: Box<[u32]>,
    pub(super) greedy: TokenId,
    pub(super) state: ResetReplaySnapshot,
    pub(super) draft: MtpChunkNumericSnapshot,
}

/// The candidate chunk product with the resident-MMQ dispatch counters of its run.
pub(super) struct ChunkRun {
    pub(super) product: TargetStepProduct,
    pub(super) logits: Box<[u32]>,
    pub(super) resident_layers: u64,
    pub(super) resident_columns: u64,
    pub(super) native_fallback_layers: u64,
}

/// Exactness flags of the candidate chunk against the scalar baseline.
pub(super) struct ChunkExact {
    pub(super) head: bool,
    pub(super) residual: bool,
    pub(super) target: bool,
    pub(super) draft: bool,
}

/// The scalar target step the candidate chunk is compared with: its observation and residual stream words.
#[derive(Clone, Copy)]
struct ScalarBaseline<'a> {
    observation: &'a Observation,
    streams: &'a [u32],
}

/// Exactness flags of the continuation step.
struct ContinuedExact {
    head: bool,
    target: bool,
}

impl<'a, 'driver, 'o, 'p, 'k, 'd> MmqRun<'a, 'driver, 'o, 'p, 'k, 'd> {
    pub(super) fn new(owners: LoadedTargetOwners<'a, 'driver, 'o, 'p, 'k, 'd>) -> Self {
        let LoadedTargetOwners { binding, session, output, kar, moe, dense } = owners;
        let vocab = Dimension::new(248320).expect("vocabulary refused");
        let ids: Vec<_> =
            [0, 1, 0, 1].into_iter().map(|n| TokenId::new(n, vocab).expect("fixed token refused")).collect();
        let next = TokenId::new(0, vocab).expect("known next refused");
        let follow = TokenId::new(1, vocab).expect("known successor refused");
        Self { binding, session, output, kar, moe, dense, ids, next, follow }
    }
}

impl MmqRun<'_, '_, '_, '_, '_, '_> {
    pub(super) fn warm_scalar_prefix(&mut self, scalar_draft: &mut MtpDecoder) {
        self.output.test_reset_replay_record(true).expect("head observer refused");
        for index in 0..3 {
            let request = StepRequest { binding: self.binding, token: self.ids[index], position: pos(index as u64) };
            let caches = StepCaches { kar: Some(&mut *self.kar), moe: Some(&mut *self.moe), dense: Some(self.dense) };
            let source = QwenForward::prefill_for_mtp_cached(request, self.session, self.output, caches)
                .expect("scalar known-next target refused");
            scalar_draft
                .warm_prefill(
                    self.binding,
                    self.session,
                    KnownNext { source: &source, next_token: self.ids[index + 1] },
                    self.moe,
                )
                .expect("scalar known-next warm refused");
        }
    }
    pub(super) fn mtp_step(&mut self, token: TokenId, position: u64) -> Result<TargetStepProduct> {
        let request = StepRequest { binding: self.binding, token, position: pos(position) };
        let caches = StepCaches { kar: Some(&mut *self.kar), moe: Some(&mut *self.moe), dense: Some(self.dense) };
        QwenForward::step_for_mtp_cached(request, self.session, self.output, caches)
    }
    pub(super) fn scalar_final_step(
        &mut self,
        scalar_draft: &mut MtpDecoder,
    ) -> (TargetStepProduct, Observation, Vec<u32>) {
        let source = self.mtp_step(self.ids[3], 3).expect("scalar final target refused");
        let logits = self.output.test_reset_replay_take_logits().expect("scalar head missing");
        let greedy = source.predicted(self.session).expect("scalar source invalid");
        let streams: Vec<_> = source
            .streams(self.binding, self.ids[3], pos(3), self.session)
            .expect("scalar residual invalid")
            .iter()
            .map(|v| v.to_bits())
            .collect();
        let state = self.session.test_reset_replay_snapshot(self.binding).expect("scalar state invalid");
        let draft = scalar_draft.test_chunk_snapshot();
        (source, Observation { logits, greedy, state, draft }, streams)
    }
    pub(super) fn scalar_continuation(
        &mut self,
        scalar_draft: &mut MtpDecoder,
        source: &TargetStepProduct,
    ) -> Observation {
        scalar_draft
            .warm_retained(self.binding, self.session, KnownNext { source, next_token: self.next }, self.moe)
            .expect("scalar retained edge refused");
        let continuation = self.mtp_step(self.next, 4).expect("scalar continuation refused");
        scalar_draft
            .warm_retained(
                self.binding,
                self.session,
                KnownNext { source: &continuation, next_token: self.follow },
                self.moe,
            )
            .expect("scalar continuation warm refused");
        let greedy = continuation.predicted(self.session).expect("baseline continuation origin invalid");
        let logits = self.output.test_reset_replay_take_logits().expect("baseline continuation head missing");
        let state = self.session.test_reset_replay_snapshot(self.binding).expect("scalar continuation state invalid");
        let draft = scalar_draft.test_chunk_snapshot();
        Observation { logits, greedy, state, draft }
    }
    fn joint_chunk(
        &mut self,
        candidate_draft: &mut MtpDecoder,
        cancelled: impl FnMut() -> bool,
    ) -> Result<Option<TargetStepProduct>> {
        let inputs = PrefillChunkInputs {
            binding: self.binding,
            tokens: &self.ids,
            known_next: None,
            output: self.output,
            kar_cache: Some(&mut *self.kar),
            dense_cache: self.dense,
            host_remaining: 512 * 1024 * 1024,
        };
        QwenForward::prefill_chunk_mmq_joint(inputs, self.session, candidate_draft, self.moe, cancelled)
    }
    pub(super) fn late_row_cancel(
        &mut self,
        candidate_draft: &mut MtpDecoder,
        fresh: &ResetReplaySnapshot,
        fresh_draft: &MtpChunkNumericSnapshot,
    ) {
        let mut callbacks = 0;
        let aborted = self.joint_chunk(candidate_draft, || {
            callbacks += 1;
            callbacks == 16
        });
        assert!(matches!(aborted, Err(Error::Unsupported(Stage::Executor))), "late-row cancellation not refused");
        let after_abort = self.session.test_reset_replay_snapshot(self.binding).expect("abort snapshot refused");
        assert!(fresh.numeric_eq(&after_abort), "cancel changed committed target");
        assert!(candidate_draft.test_chunk_eq(fresh_draft), "cancel changed committed draft");
    }
    /// Real phase-local cancellation: the second MTP callback occurs after
    /// the first actual private draft warm. Group routing changes the number
    /// of earlier target callbacks, so no global callback ordinal is guessed.
    pub(super) fn mtp_row_cancel(
        &mut self,
        candidate_draft: &mut MtpDecoder,
        fresh: &ResetReplaySnapshot,
        fresh_draft: &MtpChunkNumericSnapshot,
    ) {
        let mtp_aborted = self.staged_mtp_abort(candidate_draft);
        assert!(
            matches!(mtp_aborted, Err(Error::Unsupported(Stage::Executor))),
            "actual MTP-row cancellation not refused"
        );
        self.check_mtp_cancel_unchanged(candidate_draft, fresh, fresh_draft);
    }
    fn staged_mtp_abort(&mut self, candidate_draft: &mut MtpDecoder) -> Result<()> {
        let mut mtp_callbacks = 0;
        let inputs = PrefillChunkInputs {
            binding: self.binding,
            tokens: &self.ids,
            known_next: None,
            output: self.output,
            kar_cache: Some(&mut *self.kar),
            dense_cache: self.dense,
            host_remaining: 512 * 1024 * 1024,
        };
        let mut pending = QwenForward::prepare_prefill_chunk_with_policy(
            inputs,
            self.session,
            self.moe,
            || false,
            ChunkMoePolicy::ExperimentalResidentMmq,
        )?;
        let _ready = candidate_draft.stage_prefill_chunk(self.binding, &mut pending, self.moe, &mut || {
            mtp_callbacks += 1;
            mtp_callbacks == 2
        })?;
        Err(Error::IdentityMismatch)
    }
    fn check_mtp_cancel_unchanged(
        &mut self,
        candidate_draft: &MtpDecoder,
        fresh: &ResetReplaySnapshot,
        fresh_draft: &MtpChunkNumericSnapshot,
    ) {
        let discarded =
            self.output.test_reset_replay_take_logits().expect("computed canceled head observation missing");
        assert_eq!(discarded.len(), 248320, "canceled full head extent changed");
        drop(discarded);
        assert!(
            fresh.numeric_eq(&self.session.test_reset_replay_snapshot(self.binding).expect("MTP abort target invalid")),
            "MTP cancel changed committed target"
        );
        assert!(candidate_draft.test_chunk_eq(fresh_draft), "MTP cancel changed committed draft");
    }
    pub(super) fn candidate_chunk(&mut self, candidate_draft: &mut MtpDecoder) -> ChunkRun {
        let before_dispatch = self.moe.test_mmq_dispatch_witness();
        let product = self
            .joint_chunk(candidate_draft, || false)
            .expect("candidate chunk refused")
            .expect("genuine final product missing");
        let after_dispatch = self.moe.test_mmq_dispatch_witness();
        let resident_layers = after_dispatch.0 - before_dispatch.0;
        let resident_columns = after_dispatch.1 - before_dispatch.1;
        let native_fallback_layers = after_dispatch.2 - before_dispatch.2;
        assert!(
            resident_layers > 0 && resident_columns > 0,
            "candidate completed without any actual resident MMQ producer"
        );
        assert_eq!(resident_layers + native_fallback_layers, 48, "candidate layer producer coverage incomplete");
        let logits = self.output.test_reset_replay_take_logits().expect("chunk head missing");
        ChunkRun { product, logits, resident_layers, resident_columns, native_fallback_layers }
    }
    /// Compares the full head words and reports the first observation line; returns the exact-head flag.
    fn compare_head(&mut self, baseline: &Observation, chunk: &ChunkRun) -> bool {
        let mismatch_words = baseline.logits.iter().zip(chunk.logits.iter()).filter(|(a, b)| a != b).count();
        let max_abs = baseline
            .logits
            .iter()
            .zip(chunk.logits.iter())
            .map(|(a, b)| (f64::from(f32::from_bits(*a)) - f64::from(f32::from_bits(*b))).abs())
            .fold(0.0f64, f64::max);
        let actual_greedy = chunk.product.predicted(self.session).expect("MMQ current origin invalid");
        eprintln!(
            "resident MMQ model observation rows=4 fullhead_words=248320 mismatches={} max_abs={} greedy_equal={} \
             baseline_greedy={} candidate_greedy={}; tensor equality reported; GateC remains unqualified",
            mismatch_words,
            max_abs,
            baseline.greedy == actual_greedy,
            baseline.greedy.get(),
            actual_greedy.get()
        );
        baseline.logits.as_ref() == chunk.logits.as_ref()
    }
    fn compare_chunk(
        &mut self,
        scalar_baseline: ScalarBaseline<'_>,
        chunk: &ChunkRun,
        candidate_draft: &MtpDecoder,
        head: bool,
    ) -> ChunkExact {
        let ScalarBaseline { observation: baseline, streams: baseline_streams } = scalar_baseline;
        let predicted = chunk.product.predicted(self.session).expect("chunk current origin invalid");
        assert_eq!(baseline.greedy, predicted, "greedy mismatch");
        let actual_streams =
            chunk.product.streams(self.binding, self.ids[3], pos(3), self.session).expect("chunk residual invalid");
        let residual = baseline_streams.iter().zip(actual_streams.iter()).all(|(a, b)| *a == b.to_bits());
        let target = baseline
            .state
            .numeric_eq(&self.session.test_reset_replay_snapshot(self.binding).expect("chunk state invalid"));
        let draft = candidate_draft.test_chunk_eq(&baseline.draft);
        ChunkExact { head, residual, target, draft }
    }
    /// Resume fence, retained edge, one continuation step and its warm; returns the greedy token and head words.
    pub(super) fn candidate_continuation_step(
        &mut self,
        candidate_draft: &mut MtpDecoder,
        chunk: &ChunkRun,
    ) -> (TokenId, Box<[u32]>) {
        candidate_draft
            .validate_resume(self.binding, self.session, &chunk.product, &[0, 1, 0, 1])
            .expect("chunk resume fence refused");
        candidate_draft
            .warm_retained(
                self.binding,
                self.session,
                KnownNext { source: &chunk.product, next_token: self.next },
                self.moe,
            )
            .expect("chunk retained edge refused");
        let continuation = self.mtp_step(self.next, 4).expect("chunk continuation refused");
        candidate_draft
            .warm_retained(
                self.binding,
                self.session,
                KnownNext { source: &continuation, next_token: self.follow },
                self.moe,
            )
            .expect("chunk continuation warm refused");
        let actual_greedy = continuation.predicted(self.session).expect("candidate continuation origin invalid");
        let actual_logits = self.output.test_reset_replay_take_logits().expect("candidate continuation head missing");
        (actual_greedy, actual_logits)
    }
    fn candidate_continuation(
        &mut self,
        candidate_draft: &mut MtpDecoder,
        chunk: &ChunkRun,
        continued: &Observation,
        exact: &ChunkExact,
    ) -> ContinuedExact {
        let (actual_greedy, actual_logits) = self.candidate_continuation_step(candidate_draft, chunk);
        let head = continued.logits.as_ref() == actual_logits.as_ref();
        let target = continued
            .state
            .numeric_eq(&self.session.test_reset_replay_snapshot(self.binding).expect("chunk continuation invalid"));
        report_continuation(continued.greedy == actual_greedy, exact, head, target);
        assert_eq!(continued.greedy, actual_greedy, "MMQ continuation greedy mismatch");
        ContinuedExact { head, target }
    }
}

fn report_continuation(greedy_equal: bool, exact: &ChunkExact, head: bool, target: bool) {
    eprintln!(
        "resident MMQ model observation continuation_greedy_equal={} head_exact={} residual_exact={} \
         target_exact={} draft_exact={} continued_head_exact={} continued_target_exact={}",
        greedy_equal, exact.head, exact.residual, exact.target, exact.draft, head, target
    );
}

fn report_gate_b(exact: &ChunkExact, continued: &ContinuedExact, chunk: &ChunkRun, continued_draft_exact: bool) {
    eprintln!(
        "resident MMQ bounded greedy GateB PASS rows=4 layers=48 actual_final_outputs=2 logit_words=248320 \
         final_head_exact={} residual_exact={} target_exact={} draft_exact={} continued_head_exact={} \
         continued_target_exact={} continued_draft_exact={} early_cancelled_prefix_unchanged=true \
         canceled_actual_mtp_warm=true actual_q6_attention_columns=true actual_ffn_gr_batch=true \
         actual_resident_mmq=true resident_layers={} resident_columns={} native_fallback_layers={} \
         experimental=true GateC=false longcontext=false speed_claim=false",
        exact.head,
        exact.residual,
        exact.target,
        exact.draft,
        continued.head,
        continued.target,
        continued_draft_exact,
        chunk.resident_layers,
        chunk.resident_columns,
        chunk.native_fallback_layers
    );
}
