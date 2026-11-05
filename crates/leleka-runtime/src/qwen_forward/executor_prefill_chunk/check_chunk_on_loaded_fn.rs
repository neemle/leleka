//! Moved out of the parent module by STRA-338: fn check_chunk_on_loaded.

#[allow(unused_imports)]
use super::*;


/// Root-only observer entry on the already loaded pinned operator. No model
/// opening or second serving process; exact words/counts only, never tensors.
#[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
#[allow(clippy::too_many_arguments)]
pub(in crate::qwen_forward) fn check_chunk_on_loaded<'driver>(
    binding: &ModelBinding,
    session: &mut QwenSession<'driver>,
    output: &OutputStage<'_, '_>,
    kar: &mut KarPleCache<'_>,
    moe: &mut MoeWeightCache<'driver>,
    dense: &DenseWeightCache<'_>,
) {
    use super::super::super::mtp_decode::MtpDecoder;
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
    let continuation = QwenForward::prefill_for_mtp_cached(
        binding,
        next,
        Position::new(4, bounds).unwrap(),
        session,
        output,
        Some(&mut *kar),
        moe,
        dense,
    )
    .expect("scalar continuation refused");
    scalar_draft
        .warm_prefill(binding, session, &continuation, follow, moe)
        .expect("scalar continuation warm refused");
    let continued_state = session
        .test_reset_replay_snapshot(binding)
        .expect("scalar continuation state invalid");
    let continued_draft = scalar_draft.test_chunk_snapshot();
    QwenForward::reset(session).expect("real owner reset refused");
    let mut candidate_draft = MtpDecoder::new(binding).expect("candidate draft refused");
    let fresh_draft = candidate_draft.test_chunk_snapshot();
    let mut callbacks = 0;
    let aborted = QwenForward::prefill_chunk_cached_joint(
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
        let mut pending = QwenForward::prepare_prefill_chunk_cached(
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
    let actual = QwenForward::prefill_chunk_cached_joint(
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
    let actual_logits = output
        .test_reset_replay_take_logits()
        .expect("chunk head missing");
    assert!(
        baseline_logits.as_ref() == actual_logits.as_ref(),
        "full248320 logit mismatch"
    );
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
    assert!(
        baseline_streams
            .iter()
            .zip(actual_streams.iter())
            .all(|(a, b)| *a == b.to_bits()),
        "full10240 residual mismatch"
    );
    assert!(
        baseline_state.numeric_eq(
            &session
                .test_reset_replay_snapshot(binding)
                .expect("chunk state invalid")
        ),
        "PLE/36GDN/12QSA state mismatch"
    );
    assert!(
        candidate_draft.test_chunk_eq(&baseline_draft),
        "actual draft KV/residual mismatch"
    );
    candidate_draft
        .validate_resume(binding, session, &actual, &[0, 1, 0, 1])
        .expect("chunk resume fence refused");
    candidate_draft
        .warm_retained(binding, session, &actual, next, moe)
        .expect("chunk retained edge refused");
    let continuation = QwenForward::prefill_for_mtp_cached(
        binding,
        next,
        Position::new(4, bounds).unwrap(),
        session,
        output,
        Some(&mut *kar),
        moe,
        dense,
    )
    .expect("chunk continuation refused");
    candidate_draft
        .warm_prefill(binding, session, &continuation, follow, moe)
        .expect("chunk continuation warm refused");
    assert!(
        continued_state.numeric_eq(
            &session
                .test_reset_replay_snapshot(binding)
                .expect("chunk continuation invalid")
        ),
        "continued target mismatch"
    );
    assert!(
        candidate_draft.test_chunk_eq(&continued_draft),
        "continued draft mismatch"
    );
    output
        .test_reset_replay_record(false)
        .expect("head observer did not drain");
    eprintln!(
        "chunk numerical PASS rows=4 layers=48 PLE=1 GDN=36 QSA=12 residual_words=10240 logit_words=248320 draft_exact=true continued_exact=true cancelled_prefix_unchanged=true canceled_actual_mtp_warm=true actual_q6_attention_columns=true actual_ffn_gr_batch=true other_math_scalar=true"
    );
}
