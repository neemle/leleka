//! Changed MicroWindow boundary observer. No model loading or serving switch.
//! The returned report owns only counts/booleans; its assertions belong AFTER
//! the caller has closed all actual GPU owners and checked allocated_bytes=0.
use super::*;
use crate::qwen_forward::mtp_decode::MtpDecoder;
use std::{cell::Cell, rc::Rc};

pub(super) enum BoundaryPlan {
    FullMicro2,
    FirstLayer,
    CancelFirstLayerAt193 {
        observed: Rc<Cell<Option<(usize, usize)>>>,
        cancelled: Rc<Cell<bool>>,
    },
}

struct PartialReport {
    rows: usize,
    finite_words: usize,
    journal: Vec<(u32, usize, usize)>,
    mtp_refused: bool,
    publication_refused: bool,
    target_unchanged: bool,
    draft_unchanged: bool,
}

pub(crate) struct WindowProofReport {
    logit_words: usize,
    logit_differences: usize,
    residual_words: usize,
    residual_differences: usize,
    greedy_equal: bool,
    target_equal: bool,
    draft_equal: bool,
    continued_target_equal: bool,
    continued_draft_equal: bool,
    full_journal: Vec<(u32, usize, usize)>,
    partials: Vec<PartialReport>,
    cancel_observation: Option<(usize, usize)>,
    cancelled: bool,
    cancel_target_unchanged: bool,
    cancel_draft_unchanged: bool,
    checkpoint_usable: bool,
    healthy: bool,
}

impl WindowProofReport {
    /// The root-owned wrapper calls this only AFTER closing its actual
    /// caches/output/session/context and verifying actual zero allocations.
    pub(crate) fn assert_success_and_print(self) {
        assert_eq!(self.logit_words, 248320);
        assert_eq!(self.residual_words, 10240);
        assert_eq!(self.logit_differences, 0);
        assert_eq!(self.residual_differences, 0);
        assert!(self.greedy_equal && self.target_equal && self.draft_equal);
        assert!(self.continued_target_equal && self.continued_draft_equal);
        assert_eq!(self.full_journal.len(), 96);
        let (pairs, tail) = self.full_journal.as_chunks::<2>();
        assert!(tail.is_empty());
        for (layer, pair) in pairs.iter().enumerate() {
            assert_eq!(pair, &[(layer as u32, 0, 2), (layer as u32, 2, 4)]);
        }
        assert_eq!(self.partials.len(), 3);
        for (p, expected) in self.partials.iter().zip([65, 193, 256]) {
            assert_eq!(p.rows, expected);
            assert_eq!(p.finite_words, expected * 10240);
            assert_eq!(p.journal.len(), expected.div_ceil(64));
            for (index, entry) in p.journal.iter().enumerate() {
                assert_eq!(*entry, (0, index * 64, ((index + 1) * 64).min(expected)));
            }
            assert!(p.mtp_refused && p.publication_refused);
            assert!(p.target_unchanged && p.draft_unchanged);
        }
        assert_eq!(self.cancel_observation, Some((193, 192)));
        assert!(self.cancelled && self.cancel_target_unchanged && self.cancel_draft_unchanged);
        assert!(self.checkpoint_usable && self.healthy);
        eprintln!(
            "window boundary PASS A_rows=4 A_layers=48 micro=2 full_head_words=248320 residual_words=10240 target_draft_continuation_exact=true B_rows=65,193,256 B_layers=1 B_real_finite_words=5263360 B_micro=64 B_incomplete_publish_and_mtp_refused=true C_rows=256 C_cancel_global_row=193 C_completed_rows=192 target_draft_checkpoint_unchanged=true whole256_full48_numeric=false long_context_quality=false speed_claim=false"
        );
    }
}

impl QwenForward {
    pub(crate) fn test_window_boundaries_on_loaded<'driver>(
        binding: &ModelBinding,
        session: &mut QwenSession<'driver>,
        output: &OutputStage<'_, '_>,
        kar: &mut KarPleCache<'_>,
        moe: &mut MoeWeightCache<'driver>,
        dense: &DenseWeightCache<'_>,
    ) -> Result<WindowProofReport> {
        // Early errors still return to the root-owned cleanup envelope.
        let result = run(binding, session, output, kar, moe, dense);
        if result.is_ok() {
            output.test_reset_replay_record(false)?;
        }
        result
    }
}

fn owned_journal(txn: &QwenChunkTxn<'_, '_>) -> Result<Vec<(u32, usize, usize)>> {
    let mut result = Vec::new();
    result
        .try_reserve_exact(txn.test_window_journal().len())
        .map_err(|_| Error::InputAllocation)?;
    result.extend_from_slice(txn.test_window_journal());
    Ok(result)
}
fn tokens(count: usize, vocab: Dimension) -> Result<Vec<TokenId>> {
    let mut result = Vec::new();
    result
        .try_reserve_exact(count)
        .map_err(|_| Error::InputAllocation)?;
    for index in 0..count {
        result.push(TokenId::new((index % 2) as u64, vocab)?);
    }
    Ok(result)
}

fn run<'driver>(
    binding: &ModelBinding,
    session: &mut QwenSession<'driver>,
    output: &OutputStage<'_, '_>,
    kar: &mut KarPleCache<'_>,
    moe: &mut MoeWeightCache<'driver>,
    dense: &DenseWeightCache<'_>,
) -> Result<WindowProofReport> {
    let vocab = Dimension::new(248320)?;
    let bounds = crate::qwen_forward::contract::position_dimension();
    let ids = tokens(4, vocab)?;
    let next = TokenId::new(0, vocab)?;
    let follow = TokenId::new(1, vocab)?;
    if !session
        .test_reset_replay_snapshot(binding)?
        .has_prefix(0, [-1, -1])
    {
        return Err(Error::IdentityMismatch);
    }
    output.test_reset_replay_record(true)?;

    // A: unchanged actual Native4 target/draft path FIRST. The new candidate
    // changes only the sealed window size; no retrospective baseline policy.
    let mut baseline_draft = MtpDecoder::new(binding)?;
    let baseline = QwenForward::prefill_chunk_cached_joint(
        binding,
        &ids,
        None,
        session,
        &mut baseline_draft,
        output,
        Some(&mut *kar),
        moe,
        dense,
        512 * 1024 * 1024,
        || false,
    )?
    .ok_or(Error::IdentityMismatch)?;
    let baseline_logits = output.test_reset_replay_take_logits()?;
    let baseline_greedy = baseline.predicted(session)?;
    let baseline_stream = baseline.streams(binding, ids[3], Position::new(3, bounds)?, session)?;
    let mut baseline_bits = Vec::new();
    baseline_bits
        .try_reserve_exact(baseline_stream.len())
        .map_err(|_| Error::InputAllocation)?;
    baseline_bits.extend(baseline_stream.iter().map(|v| v.to_bits()));
    let baseline_target = session.test_reset_replay_snapshot(binding)?;
    let baseline_mtp = baseline_draft.test_chunk_snapshot();
    baseline_draft.warm_retained(binding, session, &baseline, next, moe)?;
    let continuation = QwenForward::prefill_for_mtp_cached(
        binding,
        next,
        Position::new(4, bounds)?,
        session,
        output,
        Some(&mut *kar),
        moe,
        dense,
    )?;
    baseline_draft.warm_prefill(binding, session, &continuation, follow, moe)?;
    let continued_target = session.test_reset_replay_snapshot(binding)?;
    let continued_mtp = baseline_draft.test_chunk_snapshot();
    drop(continuation);
    drop(baseline);
    drop(baseline_draft);
    QwenForward::reset(session)?;

    let mut candidate_draft = MtpDecoder::new(binding)?;
    let (candidate, full_journal) = {
        let mut txn = QwenForward::prepare_prefill_chunk_with_policy_windowed(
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
            ChunkMoePolicy::ExperimentalRetainedGr,
            true,
            Some(BoundaryPlan::FullMicro2),
        )?;
        let journal = owned_journal(&txn)?;
        let ready = candidate_draft.stage_prefill_chunk(binding, &mut txn, moe, || false)?;
        let source = txn
            .publish_joint(ready)?
            .into_target_product()
            .ok_or(Error::IdentityMismatch)?;
        (source, journal)
    };
    let candidate_logits = output.test_reset_replay_take_logits()?;
    let logit_words = candidate_logits.len();
    let logit_differences = if baseline_logits.len() == candidate_logits.len() {
        baseline_logits
            .iter()
            .zip(candidate_logits.iter())
            .filter(|(a, b)| a != b)
            .count()
    } else {
        usize::MAX
    };
    let actual_stream = candidate.streams(binding, ids[3], Position::new(3, bounds)?, session)?;
    let residual_words = actual_stream.len();
    let residual_differences = if baseline_bits.len() == actual_stream.len() {
        baseline_bits
            .iter()
            .zip(actual_stream.iter())
            .filter(|(a, b)| **a != b.to_bits())
            .count()
    } else {
        usize::MAX
    };
    let greedy_equal = baseline_greedy == candidate.predicted(session)?;
    let target_equal = baseline_target.numeric_eq(&session.test_reset_replay_snapshot(binding)?);
    let draft_equal = candidate_draft.test_chunk_eq(&baseline_mtp);
    candidate_draft.validate_resume(binding, session, &candidate, &[0, 1, 0, 1])?;
    candidate_draft.warm_retained(binding, session, &candidate, next, moe)?;
    let continuation = QwenForward::prefill_for_mtp_cached(
        binding,
        next,
        Position::new(4, bounds)?,
        session,
        output,
        Some(&mut *kar),
        moe,
        dense,
    )?;
    candidate_draft.warm_prefill(binding, session, &continuation, follow, moe)?;
    let continued_target_equal =
        continued_target.numeric_eq(&session.test_reset_replay_snapshot(binding)?);
    let continued_draft_equal = candidate_draft.test_chunk_eq(&continued_mtp);
    drop(continuation);
    drop(candidate);
    drop(candidate_draft);
    drop(baseline_logits);
    drop(candidate_logits);
    drop(baseline_target);
    drop(baseline_mtp);
    drop(continued_target);
    drop(continued_mtp);

    // B: genuine65/193/256 row inputs and real first-layer outputs, not a
    // metadata-only fabricated completion. No finish/head/MTP publication.
    let mut partials = Vec::new();
    partials
        .try_reserve_exact(3)
        .map_err(|_| Error::InputAllocation)?;
    for count in [65, 193, 256] {
        QwenForward::reset(session)?;
        let fresh = session.test_reset_replay_snapshot(binding)?;
        let actual_ids = tokens(count, vocab)?;
        let mut draft = MtpDecoder::new(binding)?;
        let original_draft = draft.test_chunk_snapshot();
        let (finite_words, journal, publication_refused, mtp_refused) = {
            let mut txn = QwenForward::prepare_prefill_chunk_with_policy_windowed(
                binding,
                &actual_ids,
                Some(next),
                session,
                output,
                Some(&mut *kar),
                moe,
                dense,
                512 * 1024 * 1024,
                || false,
                ChunkMoePolicy::ExperimentalRetainedGr,
                true,
                Some(BoundaryPlan::FirstLayer),
            )?;
            let finite_words = txn.test_partial_words();
            let journal = owned_journal(&txn)?;
            let publication_refused = txn.test_publication_preflight_refused();
            let mtp_refused = matches!(
                draft.stage_prefill_chunk(binding, &mut txn, moe, || false),
                Err(Error::IdentityMismatch)
            );
            (finite_words, journal, publication_refused, mtp_refused)
        };
        partials.push(PartialReport {
            rows: count,
            finite_words,
            journal,
            publication_refused,
            mtp_refused,
            target_unchanged: fresh.numeric_eq(&session.test_reset_replay_snapshot(binding)?),
            draft_unchanged: draft.test_chunk_eq(&original_draft),
        });
    }

    // C: exactly256 real rows, cancellation when the actual fourth-window
    // attention producer reaches globalposition193. Original committed state
    // and a genuine checkpoint remain untouched; no fake draft branch warm.
    QwenForward::reset(session)?;
    let checkpoint = session.checkpoint()?;
    let fresh = session.test_reset_replay_snapshot(binding)?;
    let draft = MtpDecoder::new(binding)?;
    let original_draft = draft.test_chunk_snapshot();
    let actual_ids = tokens(256, vocab)?;
    let observation = Rc::new(Cell::new(None));
    let cancellation = Rc::new(Cell::new(false));
    let cancelled = matches!(
        QwenForward::prepare_prefill_chunk_with_policy_windowed(
            binding,
            &actual_ids,
            Some(next),
            session,
            output,
            Some(&mut *kar),
            moe,
            dense,
            512 * 1024 * 1024,
            || cancellation.get(),
            ChunkMoePolicy::ExperimentalRetainedGr,
            true,
            Some(BoundaryPlan::CancelFirstLayerAt193 {
                observed: Rc::clone(&observation),
                cancelled: Rc::clone(&cancellation),
            }),
        ),
        Err(Error::Unsupported(Stage::Executor))
    );
    let cancel_target_unchanged = fresh.numeric_eq(&session.test_reset_replay_snapshot(binding)?);
    let cancel_draft_unchanged = draft.test_chunk_eq(&original_draft);
    session.restore_checkpoint(&checkpoint)?;
    let checkpoint_usable = fresh.numeric_eq(&session.test_reset_replay_snapshot(binding)?);
    let context = session.mtp_context()?;
    moe.validate(binding, context)?;
    dense.validate(binding)?;
    let healthy = !context.is_poisoned();
    Ok(WindowProofReport {
        logit_words,
        logit_differences,
        residual_words,
        residual_differences,
        greedy_equal,
        target_equal,
        draft_equal,
        continued_target_equal,
        continued_draft_equal,
        full_journal,
        partials,
        cancel_observation: observation.get(),
        cancelled,
        cancel_target_unchanged,
        cancel_draft_unchanged,
        checkpoint_usable,
        healthy,
    })
}
