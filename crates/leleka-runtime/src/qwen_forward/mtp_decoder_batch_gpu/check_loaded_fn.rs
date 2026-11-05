//! Moved out of the parent module by STRA-338: fn check_loaded.

#[allow(unused_imports)]
use super::*;


#[allow(clippy::too_many_arguments)]
pub(super) fn check_loaded<'ctx>(
    binding: &ModelBinding,
    context: &'ctx Rc<leleka_cuda_driver::Context<'ctx>>,
    output: &OutputStage<'_, '_>,
    kar: &mut KarPleCache<'_>,
    cache_slot: &mut Option<MoeWeightCache<'ctx>>,
    dense: &DenseWeightCache<'_>,
) -> Report {
    // Ten complete snapshots + transaction peak and draft copies stay below
    // this explicit host cap; production transaction remains exactly512MiB.
    assert!(ROW_CAP.checked_mul(10).unwrap() + TRANSACTION_CAP + 4 * 1024 * 1024 <= SNAPSHOT_CAP);
    assert_eq!(binding.layer_count(), 48);
    let disposition = binding
        .ordered_layers()
        .iter()
        .fold((0, 0), |(g, q), d| match d.kind() {
            crate::model_binding::qwen4exp_input::BoundLayerKind::Gdn => (g + 1, q),
            crate::model_binding::qwen4exp_input::BoundLayerKind::Qsa => (g, q + 1),
        });
    assert_eq!(disposition, (36, 12));
    let bounds = crate::qwen_forward::contract::position_dimension();
    let vocab = Dimension::new(VOCAB as u64).unwrap();
    let zero = TokenId::new(0, vocab).unwrap();
    let mut target = QwenSession::for_binding_on_shared_device(binding, Rc::clone(context));
    let fresh = target.test_reset_replay_snapshot(binding).unwrap();
    let mut report = Report::default();
    report.predicates.try_reserve_exact(40).unwrap();
    output.test_reset_replay_record(true).unwrap();
    let native = cache_slot.as_mut().unwrap();
    let source = QwenForward::step_for_mtp_cached(
        binding,
        zero,
        Position::new(0, bounds).unwrap(),
        &mut target,
        output,
        Some(&mut *kar),
        Some(&mut *native),
        Some(dense),
    )
    .expect("scalar seed refused");
    let seed_expected = observe(binding, &target, output, &source);
    let seed = source.predicted(&target).unwrap();
    let mut draft = MtpDecoder::new(binding).unwrap();
    draft
        .warm_retained(binding, &mut target, &source, seed, native)
        .expect("actual seed draft warm refused");
    let row0 = QwenForward::step_for_mtp_cached(
        binding,
        seed,
        Position::new(1, bounds).unwrap(),
        &mut target,
        output,
        Some(&mut *kar),
        Some(&mut *native),
        Some(dense),
    )
    .expect("scalar row0 refused");
    let expected0 = observe(binding, &target, output, &row0);
    let next = row0.predicted(&target).unwrap();
    draft
        .warm_retained(binding, &mut target, &row0, next, native)
        .expect("actual row0 draft warm refused");
    let row1 = QwenForward::step_for_mtp_cached(
        binding,
        next,
        Position::new(2, bounds).unwrap(),
        &mut target,
        output,
        Some(&mut *kar),
        Some(&mut *native),
        Some(dense),
    )
    .expect("scalar row1 refused");
    let expected1 = observe(binding, &target, output, &row1);
    let expected_draft = draft.test_chunk_snapshot();
    let true_next = row1.predicted(&target).unwrap();
    let wrong = different_token(&[seed, next, true_next]);
    let prior = target.checkpoint().unwrap();
    draft
        .warm_retained(binding, &mut target, &row1, true_next, native)
        .expect("continuation draft warm refused");
    let continued = QwenForward::step_for_mtp_cached(
        binding,
        true_next,
        Position::new(3, bounds).unwrap(),
        &mut target,
        output,
        Some(&mut *kar),
        Some(&mut *native),
        Some(dense),
    )
    .expect("scalar continuation refused");
    let expected_continued = observe(binding, &target, output, &continued);
    let continued_draft = draft.test_chunk_snapshot();
    target.restore_checkpoint(&prior).unwrap();
    let tail = QwenForward::step_for_mtp_cached(
        binding,
        wrong,
        Position::new(3, bounds).unwrap(),
        &mut target,
        output,
        Some(&mut *kar),
        Some(&mut *native),
        Some(dense),
    )
    .expect("scalar rejected-tail reference refused");
    let expected_tail = observe(binding, &target, output, &tail);
    drop(tail);
    drop(continued);
    drop(row1);
    drop(row0);
    drop(source);
    drop(prior);
    drop(draft);
    output.test_reset_replay_record(false).unwrap();
    let old = cache_slot.take().unwrap();
    report.check(old.close().is_ok());
    *cache_slot = Some(
        MoeWeightCache::new_native_integer_iq3_mmq(binding, context.as_ref())
            .expect("explicit candidate cache refused"),
    );
    let candidate = cache_slot.as_mut().unwrap();
    QwenForward::reset(&mut target).unwrap();
    report.check(
        target
            .test_reset_replay_snapshot(binding)
            .unwrap()
            .numeric_eq(&fresh),
    );
    output.test_reset_replay_record(true).unwrap();
    let source = QwenForward::step_for_mtp_cached(
        binding,
        zero,
        Position::new(0, bounds).unwrap(),
        &mut target,
        output,
        Some(&mut *kar),
        Some(&mut *candidate),
        Some(dense),
    )
    .expect("candidate seed refused");
    let seed_actual = observe(binding, &target, output, &source);
    report.check(
        seed_actual.logits == seed_expected.logits
            && seed_actual.residual == seed_expected.residual
            && seed_actual.state.numeric_eq(&seed_expected.state),
    );
    report.words += VOCAB + 10240;
    drop(seed_actual);
    drop(seed_expected);
    output.test_reset_replay_record(false).unwrap();
    let mut decoder = MtpDecoder::new(binding).unwrap();
    decoder
        .warm_retained(binding, &mut target, &source, seed, candidate)
        .unwrap();
    let target_before = target.test_reset_replay_snapshot(binding).unwrap();
    let draft_before = decoder.test_chunk_snapshot();
    let target_prior = target.checkpoint().unwrap();
    let draft_prior = decoder.draft.checkpoint().unwrap();
    // Refuse T4 and actual authoritative EOS before producer mutation.
    let too_many = QwenForward::prepare_mtp_target_window(
        binding,
        &source,
        &[seed, next, wrong, zero],
        None,
        &mut target,
        output,
        Some(&mut *kar),
        candidate,
        dense,
        TRANSACTION_CAP,
        || false,
    );
    report.check(matches!(too_many, Err(Error::InputAllocation)));
    drop(too_many);
    report.guards += 1;
    let at_eos = QwenForward::prepare_mtp_target_window(
        binding,
        &source,
        &[seed],
        Some(seed),
        &mut target,
        output,
        Some(&mut *kar),
        candidate,
        dense,
        TRANSACTION_CAP,
        || false,
    );
    report.check(matches!(at_eos, Err(Error::IdentityMismatch)));
    drop(at_eos);
    report.guards += 1;
    report.check(
        target
            .test_reset_replay_snapshot(binding)
            .unwrap()
            .numeric_eq(&target_before)
            && decoder.test_chunk_eq(&draft_before),
    );
    // ONE actual completed T3 transaction. Cancellation is at the private
    // draft stage boundary after one real causal warm, before joint publish.
    let collection = Collection::begin(3).unwrap();
    let pending = QwenForward::prepare_mtp_target_window(
        binding,
        &source,
        &[seed, next, wrong],
        None,
        &mut target,
        output,
        Some(&mut *kar),
        candidate,
        dense,
        TRANSACTION_CAP,
        || false,
    )
    .expect("real T3 target refused");
    report.check(pending.accepted_rows() == 2);
    let rows = collection.finish().unwrap();
    report.check(row_matches(&rows[0], &expected0));
    report.check(row_matches(&rows[1], &expected1));
    report.check(row_matches(&rows[2], &expected_tail));
    report.words += 3 * (VOCAB + 10240);
    drop(rows);
    drop(expected_tail);
    let mut phase_calls = 0;
    let cancelled = pending.publish_joint(binding, &mut decoder.draft, candidate, || {
        phase_calls += 1;
        phase_calls == 3
    });
    report.check(matches!(cancelled, Err(Error::Unsupported(Stage::Executor))) && phase_calls == 3);
    report.guards += 1;
    report.check(
        target
            .test_reset_replay_snapshot(binding)
            .unwrap()
            .numeric_eq(&target_before)
            && decoder.test_chunk_eq(&draft_before),
    );
    report.check(target.restore_checkpoint(&target_prior).is_ok());
    report.check(decoder.draft.restore(&draft_prior).is_ok());
    drop(target_prior);
    drop(draft_prior);
    // The old product was invalidated by real rollback. Reset and recompute
    // the seed; never relabel that product as a fresh origin.
    drop(source);
    QwenForward::reset(&mut target).unwrap();
    report.check(
        target
            .test_reset_replay_snapshot(binding)
            .unwrap()
            .numeric_eq(&fresh),
    );
    let source = QwenForward::step_for_mtp_cached(
        binding,
        zero,
        Position::new(0, bounds).unwrap(),
        &mut target,
        output,
        Some(&mut *kar),
        Some(&mut *candidate),
        Some(dense),
    )
    .expect("recovery seed refused");
    let mut decoder = MtpDecoder::new(binding).unwrap();
    let automatic_draft_before = decoder.test_chunk_snapshot();
    let event = PostcommitCancellation::arm().unwrap();
    let collection = Collection::begin(1).unwrap();
    // Existing caller publishes a real prefix, then its existing cancellation
    // check fires from this exact event. No guessed global callback ordinal.
    let cancelled = decoder.window(
        binding,
        source,
        &mut target,
        output,
        Some(&mut *kar),
        candidate,
        dense,
        MtpWindowSpec::new(4, 1, None).unwrap(),
        || event.cancelled(),
    );
    report.check(event.cancelled() && matches!(cancelled, Err(MtpWindowError::Cancelled)));
    drop(cancelled);
    let actual = collection.finish().unwrap();
    report.check(row_matches(&actual[0], &expected0));
    report.words += VOCAB + 10240;
    report.guards += 1;
    report.check(
        target
            .test_reset_replay_snapshot(binding)
            .unwrap()
            .numeric_eq(&target_before)
            && decoder.test_chunk_eq(&automatic_draft_before),
    );
    drop(actual);
    drop(event);
    drop(automatic_draft_before);
    drop(decoder);
    // Automatic full restore invalidates the consumed source. Recover via
    // genuine reset/forward, never a clone/remint of that stale capability.
    QwenForward::reset(&mut target).unwrap();
    report.check(
        target
            .test_reset_replay_snapshot(binding)
            .unwrap()
            .numeric_eq(&fresh),
    );
    let source = QwenForward::step_for_mtp_cached(
        binding,
        zero,
        Position::new(0, bounds).unwrap(),
        &mut target,
        output,
        Some(&mut *kar),
        Some(&mut *candidate),
        Some(dense),
    )
    .expect("automatic caller cancellation recovery refused");
    let mut decoder = MtpDecoder::new(binding).unwrap();
    decoder
        .warm_retained(binding, &mut target, &source, seed, candidate)
        .unwrap();
    let pending = QwenForward::prepare_mtp_target_window(
        binding,
        &source,
        &[seed, next, wrong],
        Some(wrong),
        &mut target,
        output,
        Some(&mut *kar),
        candidate,
        dense,
        TRANSACTION_CAP,
        || false,
    )
    .expect("SomeEOS accepted prefix refused");
    report.check(pending.accepted_rows() == 2);
    let latest = pending
        .publish_joint(binding, &mut decoder.draft, candidate, || false)
        .expect("real jointprefix refused");
    report.check(
        target
            .test_reset_replay_snapshot(binding)
            .unwrap()
            .numeric_eq(&expected1.state),
    );
    report.check(decoder.test_chunk_eq(&expected_draft));
    let (_, _, streams, _) = latest.mtp_source(binding, &target).unwrap();
    report.check(
        latest.predicted(&target).unwrap() == expected1.head
            && streams
                .iter()
                .map(|v| v.to_bits())
                .eq(expected1.residual.iter().copied()),
    );
    drop(expected0);
    drop(expected1);
    drop(target_before);
    drop(draft_before);
    // Actual wired caller: remaining=1 must not consume more than one true
    // target token; this also exercises speculative rewind + head-free catchup.
    let collection = Collection::begin(1).unwrap();
    let window = decoder
        .window(
            binding,
            latest,
            &mut target,
            output,
            Some(&mut *kar),
            candidate,
            dense,
            MtpWindowSpec::new(4, 1, None).unwrap(),
            || false,
        )
        .expect("actual max1 decoder caller refused");
    let observed = collection.finish().unwrap();
    report.check(row_matches(&observed[0], &expected_continued));
    let (tokens, latest, stopped) = window.into_parts();
    report.check(tokens == vec![true_next] && !stopped);
    report.check(
        target
            .test_reset_replay_snapshot(binding)
            .unwrap()
            .numeric_eq(&expected_continued.state),
    );
    report.check(decoder.test_chunk_eq(&continued_draft));
    report.words += VOCAB + 10240;
    drop(observed);
    drop(expected_continued);
    // Zero remaining and authoritative EOS require no advance, draft work or
    // publication. They return the same genuine committed source.
    let before = target.test_reset_replay_snapshot(binding).unwrap();
    let draft_before = decoder.test_chunk_snapshot();
    let window = decoder
        .window(
            binding,
            latest,
            &mut target,
            output,
            Some(&mut *kar),
            candidate,
            dense,
            MtpWindowSpec::new(4, 0, None).unwrap(),
            || false,
        )
        .unwrap();
    report.check(window.tokens().is_empty() && window.draft_steps() == 0);
    let (_, latest, stopped) = window.into_parts();
    report.check(!stopped);
    report.guards += 1;
    let eos = latest.predicted(&target).unwrap();
    let window = decoder
        .window(
            binding,
            latest,
            &mut target,
            output,
            Some(&mut *kar),
            candidate,
            dense,
            MtpWindowSpec::new(4, 4, Some(eos)).unwrap(),
            || false,
        )
        .unwrap();
    report.check(window.tokens().is_empty() && window.draft_steps() == 0);
    let (_, latest, stopped) = window.into_parts();
    report.check(stopped);
    report.guards += 1;
    report.check(
        target
            .test_reset_replay_snapshot(binding)
            .unwrap()
            .numeric_eq(&before)
            && decoder.test_chunk_eq(&draft_before),
    );
    drop(latest);
    drop(decoder);
    drop(before);
    drop(draft_before);
    QwenForward::reset(&mut target).unwrap();
    report.check(
        target
            .test_reset_replay_snapshot(binding)
            .unwrap()
            .numeric_eq(&fresh),
    );
    report
}
