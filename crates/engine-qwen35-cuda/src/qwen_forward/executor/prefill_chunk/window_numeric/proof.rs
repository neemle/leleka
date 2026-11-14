//! The phases of the window boundary observer: the unchanged Native4 baseline measured first, the windowed candidate
//! under the retained-GR policy compared with it, and the cancellation phase.

use super::{
    BoundaryPlan, Cell, ChunkMoePolicy, DenseWeightCache, Dimension, Error, KarPleCache, ModelBinding, MoeWeightCache,
    MtpDecoder, OutputStage, PartialReport, Position, PrefillChunkInputs, PrefillChunkPlan, QwenChunkTxn, QwenForward,
    QwenSession, Rc, Result, Stage, StepCaches, StepRequest, TargetStepProduct, TokenId, owned_journal, tokens,
};
use crate::qwen_forward::mtp::KnownNext;
use crate::qwen_forward::mtp::MtpChunkNumericSnapshot;
use crate::qwen_forward::session::ResetReplaySnapshot;

const HOST_BUDGET: usize = 512 * 1024 * 1024;

type Journal = Vec<(u32, usize, usize)>;

/// The unchanged Native4 target/draft path, measured first.
pub(super) struct Baseline {
    logits: Box<[u32]>,
    greedy: TokenId,
    bits: Vec<u32>,
    target: ResetReplaySnapshot,
    mtp: MtpChunkNumericSnapshot,
    continued_target: ResetReplaySnapshot,
    continued_mtp: MtpChunkNumericSnapshot,
}

/// The windowed candidate compared against the baseline.
pub(super) struct CandidateReport {
    pub(super) logit_words: usize,
    pub(super) logit_differences: usize,
    pub(super) residual_words: usize,
    pub(super) residual_differences: usize,
    pub(super) greedy_equal: bool,
    pub(super) target_equal: bool,
    pub(super) draft_equal: bool,
    pub(super) continued_target_equal: bool,
    pub(super) continued_draft_equal: bool,
    pub(super) full_journal: Journal,
}

/// The cancellation phase of the proof.
pub(super) struct CancelReport {
    pub(super) observation: Option<(usize, usize)>,
    pub(super) cancelled: bool,
    pub(super) target_unchanged: bool,
    pub(super) draft_unchanged: bool,
    pub(super) checkpoint_usable: bool,
    pub(super) healthy: bool,
}

/// What the first-layer partial window observed before its publication was refused.
struct FirstLayer {
    finite_words: usize,
    journal: Journal,
    publication_refused: bool,
    mtp_refused: bool,
}

fn count_differences<A, B>(a: &[A], b: &[B], same: impl Fn(&A, &B) -> bool) -> usize {
    if a.len() == b.len() { a.iter().zip(b).filter(|(x, y)| !same(x, y)).count() } else { usize::MAX }
}

/// The output head and the weight caches the proof drives, borrowed from the loaded target owners.
pub(super) struct ProofDevices<'a, 'o, 'p, 'k, 'driver, 'd> {
    pub(super) output: &'a OutputStage<'o, 'p>,
    pub(super) kar: &'a mut KarPleCache<'k>,
    pub(super) moe: &'a mut MoeWeightCache<'driver>,
    pub(super) dense: &'a DenseWeightCache<'d>,
}

/// The rows of one windowed prefill chunk: the model they run on, their tokens and the known next token.
#[derive(Clone, Copy)]
struct ChunkRequest<'a> {
    binding: &'a ModelBinding,
    ids: &'a [TokenId],
    known_next: Option<TokenId>,
}

/// The windowed prefill transaction under the experimental retained-GR policy. The transaction borrows only the
/// session; every other owner is reborrowed for this call alone.
fn prepare_txn<'s, 'driver>(
    request: ChunkRequest<'_>,
    session: &'s mut QwenSession<'driver>,
    devices: &mut ProofDevices<'_, '_, '_, '_, 'driver, '_>,
    boundary: BoundaryPlan,
    cancelled: impl FnMut() -> bool,
) -> Result<QwenChunkTxn<'s, 'driver>> {
    let inputs = PrefillChunkInputs {
        binding: request.binding,
        tokens: request.ids,
        known_next: request.known_next,
        output: devices.output,
        kar_cache: Some(&mut *devices.kar),
        dense_cache: devices.dense,
        host_remaining: HOST_BUDGET,
    };
    let plan = PrefillChunkPlan::new(ChunkMoePolicy::ExperimentalRetainedGr, true).with_boundary(Some(boundary));
    QwenForward::prefill_chunk_planned(inputs, session, &mut *devices.moe, cancelled, plan)
}

/// The loaded owners and fixed tokens every proof phase works on.
pub(super) struct Proof<'a, 'driver, 'k, 'o, 'p, 'd> {
    pub(super) binding: &'a ModelBinding,
    pub(super) session: &'a mut QwenSession<'driver>,
    pub(super) devices: ProofDevices<'a, 'o, 'p, 'k, 'driver, 'd>,
    pub(super) vocab: Dimension,
    pub(super) bounds: Dimension,
    pub(super) ids: Vec<TokenId>,
    pub(super) next: TokenId,
    pub(super) follow: TokenId,
}

impl<'a, 'driver, 'k, 'o, 'p, 'd> Proof<'a, 'driver, 'k, 'o, 'p, 'd> {
    /// The fixed tokens and the fresh-session check, then the output replay recorder on.
    pub(super) fn open(
        binding: &'a ModelBinding,
        session: &'a mut QwenSession<'driver>,
        devices: ProofDevices<'a, 'o, 'p, 'k, 'driver, 'd>,
    ) -> Result<Self> {
        let vocab = Dimension::new(248320)?;
        let bounds = crate::qwen_forward::contract::position_dimension();
        let ids = tokens(4, vocab)?;
        let (next, follow) = (TokenId::new(0, vocab)?, TokenId::new(1, vocab)?);
        if !session.test_reset_replay_snapshot(binding)?.has_prefix(0, [-1, -1]) {
            return Err(Error::IdentityMismatch);
        }
        devices.output.test_reset_replay_record(true)?;
        Ok(Self { binding, session, devices, vocab, bounds, ids, next, follow })
    }
}

impl<'driver> Proof<'_, 'driver, '_, '_, '_, '_> {
    fn snapshot(&self) -> Result<ResetReplaySnapshot> {
        self.session.test_reset_replay_snapshot(self.binding)
    }

    fn snapshots(&self, draft: &MtpDecoder) -> Result<(ResetReplaySnapshot, MtpChunkNumericSnapshot)> {
        Ok((self.snapshot()?, draft.test_chunk_snapshot()))
    }

    /// A: unchanged actual Native4 target/draft path FIRST. The new candidate changes only the sealed window
    /// size; no retrospective baseline policy.
    pub(super) fn baseline(&mut self) -> Result<Baseline> {
        let mut draft = MtpDecoder::new(self.binding)?;
        let product = self.baseline_prefill(&mut draft)?;
        let (logits, greedy, bits) = self.baseline_outputs(&product)?;
        let (target, mtp) = self.snapshots(&draft)?;
        draft.warm_retained(
            self.binding,
            self.session,
            KnownNext { source: &product, next_token: self.next },
            self.devices.moe,
        )?;
        self.continuation(&mut draft)?;
        let (continued_target, continued_mtp) = self.snapshots(&draft)?;
        drop(product);
        drop(draft);
        QwenForward::reset(self.session)?;
        Ok(Baseline { logits, greedy, bits, target, mtp, continued_target, continued_mtp })
    }

    fn baseline_prefill(&mut self, draft: &mut MtpDecoder) -> Result<TargetStepProduct> {
        let inputs = PrefillChunkInputs {
            binding: self.binding,
            tokens: &self.ids,
            known_next: None,
            output: self.devices.output,
            kar_cache: Some(&mut *self.devices.kar),
            dense_cache: self.devices.dense,
            host_remaining: HOST_BUDGET,
        };
        QwenForward::prefill_chunk_cached_joint(inputs, self.session, draft, self.devices.moe, || false)?
            .ok_or(Error::IdentityMismatch)
    }

    fn baseline_outputs(&self, product: &TargetStepProduct) -> Result<(Box<[u32]>, TokenId, Vec<u32>)> {
        let logits = self.devices.output.test_reset_replay_take_logits()?;
        let greedy = product.predicted(self.session)?;
        let stream = product.streams(self.binding, self.ids[3], Position::new(3, self.bounds)?, self.session)?;
        let mut bits = Vec::new();
        bits.try_reserve_exact(stream.len()).map_err(|_| Error::InputAllocation)?;
        bits.extend(stream.iter().map(|v| v.to_bits()));
        Ok((logits, greedy, bits))
    }

    /// The continuation row after the window: one more actual prefill step, then the draft warm.
    fn continuation(&mut self, draft: &mut MtpDecoder) -> Result<()> {
        let position = Position::new(4, self.bounds)?;
        let request = StepRequest { binding: self.binding, token: self.next, position };
        let caches = StepCaches {
            kar: Some(&mut *self.devices.kar),
            moe: Some(&mut *self.devices.moe),
            dense: Some(self.devices.dense),
        };
        let step = QwenForward::prefill_for_mtp_cached(request, self.session, self.devices.output, caches)?;
        draft.warm_prefill(
            self.binding,
            self.session,
            KnownNext { source: &step, next_token: self.follow },
            self.devices.moe,
        )?;
        Ok(())
    }

    pub(super) fn candidate(&mut self, base: &Baseline) -> Result<CandidateReport> {
        let mut draft = MtpDecoder::new(self.binding)?;
        let (product, full_journal) = self.stage_full_micro(&mut draft)?;
        let logits = self.devices.output.test_reset_replay_take_logits()?;
        let position = Position::new(3, self.bounds)?;
        let stream = product.streams(self.binding, self.ids[3], position, self.session)?;
        let logit_differences = count_differences(&base.logits, &logits, |a, b| a == b);
        let residual_differences = count_differences(&base.bits, &stream, |a, b| *a == b.to_bits());
        let greedy_equal = base.greedy == product.predicted(self.session)?;
        let target_equal = base.target.numeric_eq(&self.snapshot()?);
        let draft_equal = draft.test_chunk_eq(&base.mtp);
        let (continued_target_equal, continued_draft_equal) =
            self.candidate_continuation(base, &mut draft, &product)?;
        Ok(CandidateReport {
            logit_words: logits.len(),
            logit_differences,
            residual_words: stream.len(),
            residual_differences,
            greedy_equal,
            target_equal,
            draft_equal,
            continued_target_equal,
            continued_draft_equal,
            full_journal,
        })
    }

    fn candidate_continuation(
        &mut self,
        base: &Baseline,
        draft: &mut MtpDecoder,
        product: &TargetStepProduct,
    ) -> Result<(bool, bool)> {
        draft.validate_resume(self.binding, self.session, product, &[0, 1, 0, 1])?;
        draft.warm_retained(
            self.binding,
            self.session,
            KnownNext { source: product, next_token: self.next },
            self.devices.moe,
        )?;
        self.continuation(draft)?;
        let target_equal = base.continued_target.numeric_eq(&self.snapshot()?);
        Ok((target_equal, draft.test_chunk_eq(&base.continued_mtp)))
    }

    fn stage_full_micro(&mut self, draft: &mut MtpDecoder) -> Result<(TargetStepProduct, Journal)> {
        let binding = self.binding;
        let plan = BoundaryPlan::FullMicro2;
        let request = ChunkRequest { binding, ids: &self.ids, known_next: None };
        let mut txn = prepare_txn(request, self.session, &mut self.devices, plan, || false)?;
        let journal = owned_journal(&txn)?;
        let ready = draft.stage_prefill_chunk(binding, &mut txn, self.devices.moe, || false)?;
        let source = txn.publish_joint(ready)?.into_target_product().ok_or(Error::IdentityMismatch)?;
        Ok((source, journal))
    }

    pub(super) fn partials(&mut self) -> Result<Vec<PartialReport>> {
        let mut partials = Vec::new();
        partials.try_reserve_exact(3).map_err(|_| Error::InputAllocation)?;
        for count in [65, 193, 256] {
            partials.push(self.partial(count)?);
        }
        Ok(partials)
    }

    fn partial(&mut self, count: usize) -> Result<PartialReport> {
        QwenForward::reset(self.session)?;
        let fresh = self.snapshot()?;
        let actual_ids = tokens(count, self.vocab)?;
        let mut draft = MtpDecoder::new(self.binding)?;
        let original_draft = draft.test_chunk_snapshot();
        let staged = self.stage_first_layer(&actual_ids, &mut draft)?;
        let target_unchanged = fresh.numeric_eq(&self.snapshot()?);
        let draft_unchanged = draft.test_chunk_eq(&original_draft);
        let FirstLayer { finite_words, journal, publication_refused, mtp_refused } = staged;
        Ok(PartialReport {
            rows: count,
            finite_words,
            journal,
            publication_refused,
            mtp_refused,
            target_unchanged,
            draft_unchanged,
        })
    }

    fn stage_first_layer(&mut self, ids: &[TokenId], draft: &mut MtpDecoder) -> Result<FirstLayer> {
        let binding = self.binding;
        let plan = BoundaryPlan::FirstLayer;
        let request = ChunkRequest { binding, ids, known_next: Some(self.next) };
        let mut txn = prepare_txn(request, self.session, &mut self.devices, plan, || false)?;
        let finite_words = txn.test_partial_words();
        let journal = owned_journal(&txn)?;
        let publication_refused = txn.test_publication_preflight_refused();
        let staged = draft.stage_prefill_chunk(binding, &mut txn, self.devices.moe, || false);
        let mtp_refused = matches!(staged, Err(Error::IdentityMismatch));
        Ok(FirstLayer { finite_words, journal, publication_refused, mtp_refused })
    }

    /// C: exactly256 real rows, cancellation when the actual fourth-window
    /// attention producer reaches globalposition193. Original committed state
    /// and a genuine checkpoint remain untouched; no fake draft branch warm.
    pub(super) fn cancellation(&mut self) -> Result<CancelReport> {
        QwenForward::reset(self.session)?;
        let checkpoint = self.session.checkpoint()?;
        let fresh = self.snapshot()?;
        let draft = MtpDecoder::new(self.binding)?;
        let original_draft = draft.test_chunk_snapshot();
        let observation = Rc::new(Cell::new(None));
        let cancelled = self.cancelled_prepare(&observation)?;
        let target_unchanged = fresh.numeric_eq(&self.snapshot()?);
        let draft_unchanged = draft.test_chunk_eq(&original_draft);
        self.session.restore_checkpoint(&checkpoint)?;
        let checkpoint_usable = fresh.numeric_eq(&self.snapshot()?);
        let healthy = self.healthy()?;
        let observation = observation.get();
        Ok(CancelReport { observation, cancelled, target_unchanged, draft_unchanged, checkpoint_usable, healthy })
    }

    /// The caches still validate against the MTP context, which must not be poisoned.
    fn healthy(&mut self) -> Result<bool> {
        let context = self.session.mtp_context()?;
        self.devices.moe.validate(self.binding, context)?;
        self.devices.dense.validate(self.binding)?;
        Ok(!context.is_poisoned())
    }

    fn cancelled_prepare(&mut self, observation: &Rc<Cell<Option<(usize, usize)>>>) -> Result<bool> {
        let actual_ids = tokens(256, self.vocab)?;
        let cancellation = Rc::new(Cell::new(false));
        let plan = BoundaryPlan::CancelFirstLayerAt193 {
            observed: Rc::clone(observation),
            cancelled: Rc::clone(&cancellation),
        };
        let request = ChunkRequest { binding: self.binding, ids: &actual_ids, known_next: Some(self.next) };
        let prepared = prepare_txn(request, self.session, &mut self.devices, plan, || cancellation.get());
        Ok(matches!(prepared, Err(Error::Unsupported(Stage::Executor))))
    }
}
