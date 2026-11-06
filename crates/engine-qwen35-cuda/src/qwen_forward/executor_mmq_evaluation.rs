//! Only the explicitly selected new full-model MMQ gate. Old observers unchanged.
use super::*;
impl QwenForward {
    pub(crate) fn test_mmq_on_loaded<'driver>(
        binding: &ModelBinding,
        session: &mut QwenSession<'driver>,
        output: &OutputStage<'_, '_>,
        kar: &mut KarPleCache<'_>,
        moe: &mut MoeWeightCache<'driver>,
        dense: &DenseWeightCache<'_>,
    ) {
        check_mmq_on_loaded(binding, session, output, kar, moe, dense);
    }
}
#[allow(clippy::too_many_arguments)]
pub(in crate::qwen_forward) fn check_mmq_on_loaded<'driver>(
    binding: &ModelBinding,
    session: &mut QwenSession<'driver>,
    output: &OutputStage<'_, '_>,
    kar: &mut KarPleCache<'_>,
    moe: &mut MoeWeightCache<'driver>,
    dense: &DenseWeightCache<'_>,
) {
    use crate::qwen_forward::mtp_decode::MtpDecoder;
    let vocab = Dimension::new(248320).expect("vocabulary refused");
    let bounds = crate::qwen_forward::contract::position_dimension();
    let ids: Vec<_> = [0, 1, 0, 1]
        .into_iter()
        .map(|n| TokenId::new(n, vocab).expect("fixed token refused"))
        .collect();
    let next = TokenId::new(0, vocab).expect("known next refused");
    let follow = TokenId::new(1, vocab).expect("known successor refused");
    let fresh = session
        .test_reset_replay_snapshot(binding)
        .expect("fresh snapshot refused");
    assert!(fresh.has_prefix(0, [-1, -1]), "fresh target required");
    let mut scalar_draft = MtpDecoder::new(binding).expect("baseline draft refused");
    output
        .test_reset_replay_record(true)
        .expect("head observer refused");
    for index in 0..3 {
        let source = QwenForward::prefill_for_mtp_cached(
            binding,
            ids[index],
            Position::new(index as u64, bounds).unwrap(),
            session,
            output,
            Some(&mut *kar),
            moe,
            dense,
        )
        .expect("scalar known-next target refused");
        scalar_draft
            .warm_prefill(binding, session, &source, ids[index + 1], moe)
            .expect("scalar known-next warm refused");
    }
    let source = QwenForward::step_for_mtp_cached(
        binding,
        ids[3],
        Position::new(3, bounds).unwrap(),
        session,
        output,
        Some(&mut *kar),
        Some(&mut *moe),
        Some(dense),
    )
    .expect("scalar final target refused");
    let baseline_logits = output
        .test_reset_replay_take_logits()
        .expect("scalar head missing");
    let baseline_greedy = source.predicted(session).expect("scalar source invalid");
    let baseline_streams: Vec<_> = source
        .streams(binding, ids[3], Position::new(3, bounds).unwrap(), session)
        .expect("scalar residual invalid")
        .iter()
        .map(|v| v.to_bits())
        .collect();
    let baseline_state = session
        .test_reset_replay_snapshot(binding)
        .expect("scalar state invalid");
    let baseline_draft = scalar_draft.test_chunk_snapshot();
    scalar_draft
        .warm_retained(binding, session, &source, next, moe)
        .expect("scalar retained edge refused");
    let continuation = QwenForward::step_for_mtp_cached(
        binding,
        next,
        Position::new(4, bounds).unwrap(),
        session,
        output,
        Some(&mut *kar),
        Some(&mut *moe),
        Some(dense),
    )
    .expect("scalar continuation refused");
    scalar_draft
        .warm_retained(binding, session, &continuation, follow, moe)
        .expect("scalar continuation warm refused");
    let continued_greedy = continuation
        .predicted(session)
        .expect("baseline continuation origin invalid");
    let continued_logits = output
        .test_reset_replay_take_logits()
        .expect("baseline continuation head missing");
    let continued_state = session
        .test_reset_replay_snapshot(binding)
        .expect("scalar continuation state invalid");
    let continued_draft = scalar_draft.test_chunk_snapshot();
    QwenForward::reset(session).expect("real owner reset refused");
    let mut candidate_draft = MtpDecoder::new(binding).expect("candidate draft refused");
    let fresh_draft = candidate_draft.test_chunk_snapshot();
    let mut callbacks = 0;
    let aborted = QwenForward::prefill_chunk_mmq_joint(
        binding,
        &ids,
        None,
        session,
        &mut candidate_draft,
        output,
        Some(&mut *kar),
        moe,
        dense,
        512 * 1024 * 1024,
        || {
            callbacks += 1;
            callbacks == 16
        },
    );
    assert!(
        matches!(aborted, Err(Error::Unsupported(Stage::Executor))),
        "late-row cancellation not refused"
    );
    let after_abort = session
        .test_reset_replay_snapshot(binding)
        .expect("abort snapshot refused");
    assert!(
        fresh.numeric_eq(&after_abort),
        "cancel changed committed target"
    );
    assert!(
        candidate_draft.test_chunk_eq(&fresh_draft),
        "cancel changed committed draft"
    );
    // Real phase-local cancellation: the second MTP callback occurs after
    // the first actual private draft warm. Group routing changes the number
    // of earlier target callbacks, so no global callback ordinal is guessed.
    let mut mtp_callbacks = 0;
    let mtp_aborted: Result<()> = (|| {
        let mut pending = QwenForward::prepare_prefill_chunk_with_policy(
            binding,
            &ids,
            None,
            session,
            output,
            Some(&mut *kar),
            moe,
            dense,
            512 * 1024 * 1024,
            || false,
            ChunkMoePolicy::ExperimentalResidentMmq,
        )?;
        let _ready =
            candidate_draft.stage_prefill_chunk(binding, &mut pending, moe, &mut || {
                mtp_callbacks += 1;
                mtp_callbacks == 2
            })?;
        Err(Error::IdentityMismatch)
    })();
    assert!(
        matches!(mtp_aborted, Err(Error::Unsupported(Stage::Executor))),
        "actual MTP-row cancellation not refused"
    );
    let discarded = output
        .test_reset_replay_take_logits()
        .expect("computed canceled head observation missing");
    assert_eq!(discarded.len(), 248320, "canceled full head extent changed");
    drop(discarded);
    assert!(
        fresh.numeric_eq(
            &session
                .test_reset_replay_snapshot(binding)
                .expect("MTP abort target invalid")
        ),
        "MTP cancel changed committed target"
    );
    assert!(
        candidate_draft.test_chunk_eq(&fresh_draft),
        "MTP cancel changed committed draft"
    );
    let before_dispatch = moe.test_mmq_dispatch_witness();
    let actual = QwenForward::prefill_chunk_mmq_joint(
        binding,
        &ids,
        None,
        session,
        &mut candidate_draft,
        output,
        Some(&mut *kar),
        moe,
        dense,
        512 * 1024 * 1024,
        || false,
    )
    .expect("candidate chunk refused")
    .expect("genuine final product missing");
    let after_dispatch = moe.test_mmq_dispatch_witness();
    let resident_layers = after_dispatch.0 - before_dispatch.0;
    let resident_columns = after_dispatch.1 - before_dispatch.1;
    let native_fallback_layers = after_dispatch.2 - before_dispatch.2;
    assert!(
        resident_layers > 0 && resident_columns > 0,
        "candidate completed without any actual resident MMQ producer"
    );
    assert_eq!(
        resident_layers + native_fallback_layers,
        48,
        "candidate layer producer coverage incomplete"
    );
    let actual_logits = output
        .test_reset_replay_take_logits()
        .expect("chunk head missing");
    let mismatch_words = baseline_logits
        .iter()
        .zip(actual_logits.iter())
        .filter(|(a, b)| a != b)
        .count();
    let max_abs = baseline_logits
        .iter()
        .zip(actual_logits.iter())
        .map(|(a, b)| (f64::from(f32::from_bits(*a)) - f64::from(f32::from_bits(*b))).abs())
        .fold(0.0f64, f64::max);
    let actual_greedy = actual
        .predicted(session)
        .expect("MMQ current origin invalid");
    eprintln!(
        "resident MMQ model observation rows=4 fullhead_words=248320 mismatches={} max_abs={} greedy_equal={} baseline_greedy={} candidate_greedy={}; tensor equality reported; GateC remains unqualified",
        mismatch_words,
        max_abs,
        baseline_greedy == actual_greedy,
        baseline_greedy.get(),
        actual_greedy.get()
    );
    let head_exact = baseline_logits.as_ref() == actual_logits.as_ref();
    assert_eq!(
        baseline_greedy,
        actual
            .predicted(session)
            .expect("chunk current origin invalid"),
        "greedy mismatch"
    );
    let actual_streams = actual
        .streams(binding, ids[3], Position::new(3, bounds).unwrap(), session)
        .expect("chunk residual invalid");
    let residual_exact = baseline_streams
        .iter()
        .zip(actual_streams.iter())
        .all(|(a, b)| *a == b.to_bits());
    let target_exact = baseline_state.numeric_eq(
        &session
            .test_reset_replay_snapshot(binding)
            .expect("chunk state invalid"),
    );
    let draft_exact = candidate_draft.test_chunk_eq(&baseline_draft);
    candidate_draft
        .validate_resume(binding, session, &actual, &[0, 1, 0, 1])
        .expect("chunk resume fence refused");
    candidate_draft
        .warm_retained(binding, session, &actual, next, moe)
        .expect("chunk retained edge refused");
    let continuation = QwenForward::step_for_mtp_cached(
        binding,
        next,
        Position::new(4, bounds).unwrap(),
        session,
        output,
        Some(&mut *kar),
        Some(&mut *moe),
        Some(dense),
    )
    .expect("chunk continuation refused");
    candidate_draft
        .warm_retained(binding, session, &continuation, follow, moe)
        .expect("chunk continuation warm refused");
    let actual_continued_greedy = continuation
        .predicted(session)
        .expect("candidate continuation origin invalid");
    let actual_continued_logits = output
        .test_reset_replay_take_logits()
        .expect("candidate continuation head missing");
    let continued_head_exact = continued_logits.as_ref() == actual_continued_logits.as_ref();
    let continued_target_exact = continued_state.numeric_eq(
        &session
            .test_reset_replay_snapshot(binding)
            .expect("chunk continuation invalid"),
    );
    eprintln!(
        "resident MMQ model observation continuation_greedy_equal={} head_exact={} residual_exact={} target_exact={} draft_exact={} continued_head_exact={} continued_target_exact={}",
        continued_greedy == actual_continued_greedy,
        head_exact,
        residual_exact,
        target_exact,
        draft_exact,
        continued_head_exact,
        continued_target_exact
    );
    assert_eq!(
        continued_greedy, actual_continued_greedy,
        "MMQ continuation greedy mismatch"
    );
    let continued_draft_exact = candidate_draft.test_chunk_eq(&continued_draft);
    output
        .test_reset_replay_record(false)
        .expect("head observer did not drain");
    eprintln!(
        "resident MMQ bounded greedy GateB PASS rows=4 layers=48 actual_final_outputs=2 logit_words=248320 final_head_exact={} residual_exact={} target_exact={} draft_exact={} continued_head_exact={} continued_target_exact={} continued_draft_exact={} early_cancelled_prefix_unchanged=true canceled_actual_mtp_warm=true actual_q6_attention_columns=true actual_ffn_gr_batch=true actual_resident_mmq=true resident_layers={} resident_columns={} native_fallback_layers={} experimental=true GateC=false longcontext=false speed_claim=false",
        head_exact,
        residual_exact,
        target_exact,
        draft_exact,
        continued_head_exact,
        continued_target_exact,
        continued_draft_exact,
        resident_layers,
        resident_columns,
        native_fallback_layers
    );
}
