//! Separate native-certified activation model observer. Original failed observer unchanged.
use super::mmq_evaluation::{ChunkExact, ChunkRun, MmqRun, Observation, pos};
use super::*;
use crate::qwen_forward::mtp_decode::MtpDecoder;

#[derive(Debug)]
pub(crate) struct HeadObservation {
    pub(crate) words: usize,
    pub(crate) different: usize,
    pub(crate) max_abs: f64,
    pub(crate) baseline_greedy: u32,
    pub(crate) candidate_greedy: u32,
}
impl HeadObservation {
    fn new(baseline: &[u32], candidate: &[u32], a: TokenId, b: TokenId) -> Self {
        assert_eq!(baseline.len(), 248320, "baseline full head extent changed");
        assert_eq!(candidate.len(), 248320, "candidate full head extent changed");
        assert!(baseline.iter().chain(candidate).all(|v| f32::from_bits(*v).is_finite()), "nonfinite full head");
        Self {
            words: baseline.len(),
            different: baseline.iter().zip(candidate).filter(|(a, b)| a != b).count(),
            max_abs: baseline
                .iter()
                .zip(candidate)
                .map(|(a, b)| (f64::from(f32::from_bits(*a)) - f64::from(f32::from_bits(*b))).abs())
                .fold(0.0, f64::max),
            baseline_greedy: a.get(),
            candidate_greedy: b.get(),
        }
    }
}
#[derive(Debug)]
pub(crate) struct NativeMmqReport {
    pub(crate) final_head: HeadObservation,
    pub(crate) continuation_head: HeadObservation,
    pub(crate) head_exact: bool,
    pub(crate) residual_exact: bool,
    pub(crate) target_exact: bool,
    pub(crate) draft_exact: bool,
    pub(crate) continued_head_exact: bool,
    pub(crate) continued_target_exact: bool,
    pub(crate) continued_draft_exact: bool,
    pub(crate) resident_layers: u64,
    pub(crate) resident_columns: u64,
    pub(crate) native_fallback_layers: u64,
}
impl QwenForward {
    pub(crate) fn test_native_mmq_on_loaded<'driver>(
        binding: &ModelBinding,
        session: &mut QwenSession<'driver>,
        output: &OutputStage<'_, '_>,
        kar: &mut KarPleCache<'_>,
        moe: &mut MoeWeightCache<'driver>,
        dense: &DenseWeightCache<'_>,
    ) -> NativeMmqReport {
        check_native_mmq_on_loaded(binding, session, output, kar, moe, dense)
    }
}
pub(in crate::qwen_forward) fn check_native_mmq_on_loaded<'driver>(
    binding: &ModelBinding,
    session: &mut QwenSession<'driver>,
    output: &OutputStage<'_, '_>,
    kar: &mut KarPleCache<'_>,
    moe: &mut MoeWeightCache<'driver>,
    dense: &DenseWeightCache<'_>,
) -> NativeMmqReport {
    let mut run = MmqRun::new(binding, session, output, kar, moe, dense);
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
    let (exact, actual_greedy) = run.native_exactness(&baseline, &baseline_streams, &chunk, &candidate_draft);
    let after = run.native_continuation(&mut candidate_draft, &chunk, &continued);
    run.output.test_reset_replay_record(false).expect("head observer did not drain");
    NativeMmqReport {
        final_head: HeadObservation::new(&baseline.logits, &chunk.logits, baseline.greedy, actual_greedy),
        continuation_head: HeadObservation::new(&continued.logits, &after.logits, continued.greedy, after.greedy),
        head_exact: exact.head,
        residual_exact: exact.residual,
        target_exact: exact.target,
        draft_exact: exact.draft,
        continued_head_exact: after.head,
        continued_target_exact: after.target,
        continued_draft_exact: after.draft,
        resident_layers: chunk.resident_layers,
        resident_columns: chunk.resident_columns,
        native_fallback_layers: chunk.native_fallback_layers,
    }
}

/// What the continuation step after the candidate chunk observed.
struct NativeContinued {
    logits: Box<[u32]>,
    greedy: TokenId,
    head: bool,
    target: bool,
    draft: bool,
}

impl MmqRun<'_, '_, '_, '_, '_, '_> {
    /// Exactness of the candidate chunk against the scalar baseline, and the candidate's greedy token.
    fn native_exactness(
        &mut self,
        baseline: &Observation,
        baseline_streams: &[u32],
        chunk: &ChunkRun,
        candidate_draft: &MtpDecoder,
    ) -> (ChunkExact, TokenId) {
        let actual_greedy = chunk.product.predicted(self.session).expect("MMQ current origin invalid");
        let head = baseline.logits.as_ref() == chunk.logits.as_ref();
        let actual_streams =
            chunk.product.streams(self.binding, self.ids[3], pos(3), self.session).expect("chunk residual invalid");
        let residual = baseline_streams.iter().zip(actual_streams.iter()).all(|(a, b)| *a == b.to_bits());
        let target = baseline
            .state
            .numeric_eq(&self.session.test_reset_replay_snapshot(self.binding).expect("chunk state invalid"));
        let draft = candidate_draft.test_chunk_eq(&baseline.draft);
        (ChunkExact { head, residual, target, draft }, actual_greedy)
    }
    fn native_continuation(
        &mut self,
        candidate_draft: &mut MtpDecoder,
        chunk: &ChunkRun,
        continued: &Observation,
    ) -> NativeContinued {
        candidate_draft
            .validate_resume(self.binding, self.session, &chunk.product, &[0, 1, 0, 1])
            .expect("chunk resume fence refused");
        candidate_draft
            .warm_retained(self.binding, self.session, &chunk.product, self.next, self.moe)
            .expect("chunk retained edge refused");
        let continuation = self.mtp_step(self.next, 4).expect("chunk continuation refused");
        candidate_draft
            .warm_retained(self.binding, self.session, &continuation, self.follow, self.moe)
            .expect("chunk continuation warm refused");
        let greedy = continuation.predicted(self.session).expect("candidate continuation origin invalid");
        let logits = self.output.test_reset_replay_take_logits().expect("candidate continuation head missing");
        let head = continued.logits.as_ref() == logits.as_ref();
        let target = continued
            .state
            .numeric_eq(&self.session.test_reset_replay_snapshot(self.binding).expect("chunk continuation invalid"));
        let draft = candidate_draft.test_chunk_eq(&continued.draft);
        NativeContinued { logits, greedy, head, target, draft }
    }
}
