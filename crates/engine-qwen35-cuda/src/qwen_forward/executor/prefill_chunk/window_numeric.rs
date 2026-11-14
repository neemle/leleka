//! Changed MicroWindow boundary observer. No model loading or serving switch.
//! The returned report owns only counts/booleans; its assertions belong AFTER
//! the caller has closed all actual GPU owners and checked allocated_bytes=0.
use super::{
    AttentionHandoff, BindingIdentity, BoundLayerKind, ChunkMoePolicy, DenseWeightCache, Dimension, Error, GdnStage,
    GrRead, GrStage, InjectedResidual, InputStage, KarPleCache, LayerEntry, LayerId, MicroEnv, ModelBinding,
    MoeExpertStage, MoeRouteStage, MoeWeightCache, OutputStage, Position, PrefillChunkInputs, PrefillChunkPlan,
    QsaAttentionStage, QsaIndexStage, QsaPrepareRequest, QwenChunkTxn, QwenForward, QwenSession, QwenStepTxn, Result,
    Stage, StepCaches, StepPurpose, StepRequest, TargetStepOrigin, TargetStepProduct, TokenId, VerificationChunk,
    VerificationSource, WindowCaches, qwen_forward,
};
use crate::qwen_forward::loaded_target_owners::LoadedTargetOwners;
use crate::qwen_forward::mtp_decode::MtpDecoder;
use std::{cell::Cell, rc::Rc};

pub(super) enum BoundaryPlan {
    FullMicro2,
    FirstLayer,
    CancelFirstLayerAt193 { observed: Rc<Cell<Option<(usize, usize)>>>, cancelled: Rc<Cell<bool>> },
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
    fn assert_candidate(&self) {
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
    }

    fn assert_partials(&self) {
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
    }

    /// The root-owned wrapper calls this only AFTER closing its actual
    /// caches/output/session/context and verifying actual zero allocations.
    pub(crate) fn assert_success_and_print(self) {
        self.assert_candidate();
        self.assert_partials();
        assert_eq!(self.cancel_observation, Some((193, 192)));
        assert!(self.cancelled && self.cancel_target_unchanged && self.cancel_draft_unchanged);
        assert!(self.checkpoint_usable && self.healthy);
        eprintln!(
            "{}",
            concat!(
                "window boundary PASS A_rows=4 A_layers=48 micro=2 full_head_words=248320 ",
                "residual_words=10240 target_draft_continuation_exact=true B_rows=65,193,256 B_layers=1 ",
                "B_real_finite_words=5263360 B_micro=64 B_incomplete_publish_and_mtp_refused=true ",
                "C_rows=256 C_cancel_global_row=193 C_completed_rows=192 ",
                "target_draft_checkpoint_unchanged=true whole256_full48_numeric=false ",
                "long_context_quality=false speed_claim=false"
            )
        );
    }
}

impl QwenForward {
    pub(crate) fn test_window_boundaries_on_loaded(
        owners: LoadedTargetOwners<'_, '_, '_, '_, '_, '_>,
    ) -> Result<WindowProofReport> {
        let LoadedTargetOwners { binding, session, output, kar, moe, dense } = owners;
        // Early errors still return to the root-owned cleanup envelope.
        let result = run(binding, session, ProofDevices { output, kar, moe, dense });
        if result.is_ok() {
            output.test_reset_replay_record(false)?;
        }
        result
    }
}

fn owned_journal(txn: &QwenChunkTxn<'_, '_>) -> Result<Vec<(u32, usize, usize)>> {
    let mut result = Vec::new();
    result.try_reserve_exact(txn.test_window_journal().len()).map_err(|_| Error::InputAllocation)?;
    result.extend_from_slice(txn.test_window_journal());
    Ok(result)
}
fn tokens(count: usize, vocab: Dimension) -> Result<Vec<TokenId>> {
    let mut result = Vec::new();
    result.try_reserve_exact(count).map_err(|_| Error::InputAllocation)?;
    for index in 0..count {
        result.push(TokenId::new((index % 2) as u64, vocab)?);
    }
    Ok(result)
}

mod proof;
use proof::{CancelReport, CandidateReport, Proof, ProofDevices};

fn run<'driver>(
    binding: &ModelBinding,
    session: &mut QwenSession<'driver>,
    devices: ProofDevices<'_, '_, '_, '_, 'driver, '_>,
) -> Result<WindowProofReport> {
    let mut proof = Proof::open(binding, session, devices)?;
    // A: unchanged actual Native4 target/draft path FIRST. The new candidate
    // changes only the sealed window size; no retrospective baseline policy.
    let baseline = proof.baseline()?;
    let candidate = proof.candidate(&baseline)?;
    drop(baseline);
    // B: genuine65/193/256 row inputs and real first-layer outputs, not a
    // metadata-only fabricated completion. No finish/head/MTP publication.
    let partials = proof.partials()?;
    let cancel = proof.cancellation()?;
    Ok(window_report(candidate, partials, cancel))
}

fn window_report(candidate: CandidateReport, partials: Vec<PartialReport>, cancel: CancelReport) -> WindowProofReport {
    WindowProofReport {
        logit_words: candidate.logit_words,
        logit_differences: candidate.logit_differences,
        residual_words: candidate.residual_words,
        residual_differences: candidate.residual_differences,
        greedy_equal: candidate.greedy_equal,
        target_equal: candidate.target_equal,
        draft_equal: candidate.draft_equal,
        continued_target_equal: candidate.continued_target_equal,
        continued_draft_equal: candidate.continued_draft_equal,
        full_journal: candidate.full_journal,
        partials,
        cancel_observation: cancel.observation,
        cancelled: cancel.cancelled,
        cancel_target_unchanged: cancel.target_unchanged,
        cancel_draft_unchanged: cancel.draft_unchanged,
        checkpoint_usable: cancel.checkpoint_usable,
        healthy: cancel.healthy,
    }
}
