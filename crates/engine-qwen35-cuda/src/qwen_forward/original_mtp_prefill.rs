//! Private child of prompt_device_rows. The real pending prompt and Final phase
//! remain authoritative. Original Prefill conditions draft KV on the next known
//! prompt token; preceding next-IDs come from the same pending input owners.
//! The final prompt seed and sampled ID belong to the separate Verifier path.
use super::super::moe_weight_cache::MoeWeightCache;
use super::{
    BindingIdentity, DenseWeightCache, Dimension, Error, GrRole, ModelBinding, OriginalPromptPhase, OriginalPromptTxn,
    PromptDeviceFinal, PromptDeviceRows, PromptWeights, Rc, Result, ScalarDraftKvRequest, ScalarPromptSources,
    SourceInput, TokenId, micro_driver_error,
};
use crate::model_binding::qwen4exp_input::{MtpKind, MtpRole};
use leleka_cuda_driver::{
    CompletedDraftKv, DraftKvOutcome, DraftKvPolicy, DraftKvSources, MtpInt8Snapshot, MtpOriginalInt8,
    OriginalMtpEmbedding, OriginalMtpPrefill, OriginalMtpPrefillWeights, PrefillRows, RecordRun,
};

/// Affine runtime handoff. Does not publish either canonical target or draft.
/// Joint publication/rollback belongs to the real owning pending transaction.
pub(in crate::qwen_forward) struct OriginalDraftKvPending {
    binding: BindingIdentity,
    phase: Rc<OriginalPromptPhase>,
    first: u64,
    end: u64,
    last_next: TokenId,
    completed: CompletedDraftKv,
}
/// The ten pack matrices of the draft prefill in the Original's acquisition order, with their kind and shape.
const PREFILL_ROLES: [(MtpRole, (MtpKind, usize, usize)); 10] = [
    (MtpRole::EmbeddingNorm, (MtpKind::F32, 1, 2560)),
    (MtpRole::FcEmbedding, (MtpKind::Q8_0, 2560, 2560)),
    (MtpRole::HiddenNorm, (MtpKind::F32, 1, 10240)),
    (MtpRole::FcHidden, (MtpKind::Q8_0, 2560, 2560)),
    (MtpRole::AttentionNorm, (MtpKind::F32, 1, 10240)),
    (MtpRole::AttentionDown, (MtpKind::Bf16, 320, 10240)),
    (MtpRole::AttentionUp, (MtpKind::Bf16, 10240, 320)),
    (MtpRole::KeyProjection, (MtpKind::Q8_0, 512, 2560)),
    (MtpRole::ValueProjection, (MtpKind::Q8_0, 512, 2560)),
    (MtpRole::KeyNorm, (MtpKind::F32, 1, 256)),
];

impl OriginalDraftKvPending {
    fn new(
        binding: &ModelBinding,
        txn: &OriginalPromptTxn<'_, '_>,
        phase: Rc<OriginalPromptPhase>,
        last_next: TokenId,
        completed: CompletedDraftKv,
    ) -> Self {
        Self {
            binding: binding.identity(),
            phase,
            first: txn.start_position(),
            end: txn.end_position(),
            last_next,
            completed,
        }
    }

    pub(in crate::qwen_forward) fn validate(
        &self,
        binding: &ModelBinding,
        txn: &OriginalPromptTxn<'_, '_>,
        preview: &PromptDeviceFinal,
    ) -> Result<()> {
        txn.validate_final(preview)?;
        preview.validate_conditioning(self.last_next)?;
        if !self.binding.matches(&binding.identity())
            || !self.phase.same(&txn.phase())
            || self.first != txn.start_position()
            || self.end != txn.end_position()
            || self.completed.next_position() as u64 != self.end
        {
            return Err(Error::IdentityMismatch);
        }
        Ok(())
    }
    pub(in crate::qwen_forward) fn validate_current(
        &self,
        binding: &ModelBinding,
        txn: &OriginalPromptTxn<'_, '_>,
        preview: &PromptDeviceFinal,
        ring: &MtpOriginalInt8<'_>,
    ) -> Result<()> {
        self.validate(binding, txn, preview)?;
        self.completed.validate_current(ring).map_err(micro_driver_error)
    }
    pub(in crate::qwen_forward) fn last_next(
        &self,
        binding: &ModelBinding,
        txn: &OriginalPromptTxn<'_, '_>,
        preview: &PromptDeviceFinal,
    ) -> Result<TokenId> {
        self.validate(binding, txn, preview)?;
        Ok(self.last_next)
    }
    pub(in crate::qwen_forward) fn completed(&self) -> &CompletedDraftKv {
        &self.completed
    }
}
pub(in crate::qwen_forward) enum OriginalPromptDraftOutcome {
    Fallback(leleka_cuda_driver::DraftKvFallback),
    Skipped,
    Cancelled,
    Completed(OriginalDraftKvPending),
}
/// `last_next` must be a token of the 248,320-token vocabulary.
fn check_vocabulary(last_next: TokenId) -> Result<()> {
    let vocab = Dimension::new(248320)?;
    if last_next != TokenId::new(u64::from(last_next.get()), vocab)? {
        return Err(Error::InvalidToken);
    }
    Ok(())
}

impl<'source, 'arena, 'loan, 'ctx> PromptDeviceRows<'source, 'arena, 'loan, 'ctx> {
    /// The pending prompt, the Final phase and the lease the draft conditioning reads must be one and the same.
    fn check_final_sources(
        &self,
        weights: PromptWeights<'_, 'ctx>,
        txn: &OriginalPromptTxn<'_, '_>,
        preview: &PromptDeviceFinal,
        last_next: TokenId,
    ) -> Result<Rc<OriginalPromptPhase>> {
        let phase = self.sources_phase(weights, txn, preview, last_next)?;
        if !self.final_sources_agree(txn, &phase)? {
            return Err(Error::IdentityMismatch);
        }
        check_vocabulary(last_next)?;
        Ok(phase)
    }

    /// The sources, the pending prompt and the preview validate, and the sources name one Original phase.
    fn sources_phase(
        &self,
        weights: PromptWeights<'_, 'ctx>,
        txn: &OriginalPromptTxn<'_, '_>,
        preview: &PromptDeviceFinal,
        last_next: TokenId,
    ) -> Result<Rc<OriginalPromptPhase>> {
        self.sources.validate(weights.binding, weights.dense)?;
        txn.validate_final(preview)?;
        preview.validate_conditioning(last_next)?;
        self.sources.original_phase()?.ok_or(Error::IdentityMismatch)
    }

    fn final_sources_agree(&self, txn: &OriginalPromptTxn<'_, '_>, phase: &OriginalPromptPhase) -> Result<bool> {
        Ok(self.sources.role == GrRole::Final
            && self.sources.rows.len() == txn.len()
            && phase.same(&txn.phase())
            && self.device.context_matches(self.sources.context)
            && std::ptr::eq(txn.context()?, self.sources.context))
    }

    /// The next-IDs the draft rows condition on: the prompt's own inputs shifted by one, then `last_next`.
    fn shifted_next_ids(&self, txn: &OriginalPromptTxn<'_, '_>, last_next: TokenId) -> Result<Vec<i32>> {
        let mut next = Vec::new();
        next.try_reserve_exact(txn.len()).map_err(|_| Error::InputAllocation)?;
        for index in 1..txn.len() {
            let actual = txn.input(index)?;
            if !Rc::ptr_eq(
                &actual,
                &match &self.sources.rows[index].input {
                    SourceInput::Owned(actual) => Rc::clone(actual),
                    SourceInput::Borrowed(_) => return Err(Error::IdentityMismatch),
                },
            ) {
                return Err(Error::IdentityMismatch);
            }
            next.push(actual.token().get() as i32);
        }
        next.push(last_next.get() as i32);
        Ok(next)
    }

    /// After the producer: the sources and the phase are unchanged, and the outcome carries the pending receipt.
    fn finish_draft_kv(
        &self,
        weights: PromptWeights<'_, 'ctx>,
        prompt: FinalPromptPhase<'_, 'ctx>,
        result: DraftKvOutcome,
        ring: &MtpOriginalInt8<'ctx>,
    ) -> Result<OriginalPromptDraftOutcome> {
        let PromptWeights { binding, dense } = weights;
        let FinalPromptPhase { txn, preview, last_next, phase } = prompt;
        self.sources.validate(binding, dense)?;
        txn.validate_final(preview)?;
        if !phase.same(&txn.phase()) {
            return Err(Error::IdentityMismatch);
        }
        Ok(match result {
            DraftKvOutcome::Fallback(reason) => OriginalPromptDraftOutcome::Fallback(reason),
            DraftKvOutcome::Skipped => OriginalPromptDraftOutcome::Skipped,
            DraftKvOutcome::Cancelled => OriginalPromptDraftOutcome::Cancelled,
            DraftKvOutcome::Completed(completed) => {
                let pending = OriginalDraftKvPending::new(binding, txn, phase, last_next, completed);
                pending.validate_current(binding, txn, preview, ring)?;
                OriginalPromptDraftOutcome::Completed(pending)
            }
        })
    }
}
impl<'source, 'arena, 'loan, 'ctx> PromptDeviceRows<'source, 'arena, 'loan, 'ctx> {
    /// The ten MTP pack matrices of the draft prefill, each checked against the pack's kind and shape.
    fn prefill_weights<'m>(
        &self,
        binding: &ModelBinding,
        mtp: &'m MoeWeightCache<'ctx>,
    ) -> Result<OriginalMtpPrefillWeights<'m, 'ctx>> {
        let context = self.sources.context;
        // Exact Original acquisition order, authentic pack descriptor checks.
        let matrix = |role, expected| -> Result<&leleka_cuda_driver::DeviceBuffer<'ctx>> {
            let (kind, rows, columns, buffer) = mtp.mtp_matrix(binding, context, role)?;
            if (kind, rows, columns) != expected {
                return Err(Error::InvalidDimension);
            }
            Ok(buffer)
        };
        let found = PREFILL_ROLES.iter().map(|&(role, shape)| matrix(role, shape)).collect::<Result<Vec<_>>>()?;
        let [embedding_norm, embedding_fc, hidden_norm, hidden_fc, gr_norm, gr_down, gr_up, key, value, key_norm] =
            found.try_into().map_err(|_| Error::IdentityMismatch)?;
        #[rustfmt::skip]
        let weights = OriginalMtpPrefillWeights {
            embedding_norm, embedding_fc, hidden_norm, hidden_fc, gr_norm, gr_down, gr_up, key, value, key_norm,
        };
        Ok(weights)
    }
}
/// The binding, the weight caches and the prompt transaction with its final row that the draft KV of a finished
/// prompt is checked against and derived from; `last_next` is the prompt's known next token.
pub(in crate::qwen_forward) struct FinalPromptSources<'a, 'ctx> {
    pub(in crate::qwen_forward) binding: &'a ModelBinding,
    pub(in crate::qwen_forward) dense: &'a DenseWeightCache<'ctx>,
    pub(in crate::qwen_forward) mtp: &'a MoeWeightCache<'ctx>,
    pub(in crate::qwen_forward) txn: &'a OriginalPromptTxn<'a, 'ctx>,
    pub(in crate::qwen_forward) preview: &'a PromptDeviceFinal,
    pub(in crate::qwen_forward) last_next: TokenId,
}
/// The prompt transaction with its final row and known next token, and the Original phase their sources name: what
/// the outcome of a draft KV producer is checked against before it is handed on.
pub(in crate::qwen_forward) struct FinalPromptPhase<'a, 'ctx> {
    pub(in crate::qwen_forward) txn: &'a OriginalPromptTxn<'a, 'ctx>,
    pub(in crate::qwen_forward) preview: &'a PromptDeviceFinal,
    pub(in crate::qwen_forward) last_next: TokenId,
    pub(in crate::qwen_forward) phase: Rc<OriginalPromptPhase>,
}
/// What the draft KV is computed from: the prior ring snapshot, the embedding table, the first prompt row that is
/// still missing and the draft policy.
pub(in crate::qwen_forward) struct DraftKvRequest<'a> {
    pub(in crate::qwen_forward) prior: &'a MtpInt8Snapshot,
    pub(in crate::qwen_forward) embedding: OriginalMtpEmbedding<'a, 'a>,
    pub(in crate::qwen_forward) first_needed: usize,
    pub(in crate::qwen_forward) policy: &'a DraftKvPolicy,
}
impl<'source, 'arena, 'loan, 'ctx> PromptDeviceRows<'source, 'arena, 'loan, 'ctx> {
    /// Called after the genuine all-row conditioning phase while its physical R
    /// loan survives. `last_next` must match that phase's known next prompt ID.
    /// Original Prefill neither invokes the output head nor samples this ID.
    pub(in crate::qwen_forward) fn record_original_draft_kv(
        &mut self,
        sources: FinalPromptSources<'_, 'ctx>,
        producer: &mut OriginalMtpPrefill<'ctx>,
        mut run: RecordRun<'_, 'ctx, impl FnMut() -> bool>,
        request: DraftKvRequest<'_>,
    ) -> Result<OriginalPromptDraftOutcome> {
        let FinalPromptSources { binding, dense, mtp, txn, preview, last_next } = sources;
        let DraftKvRequest { prior, embedding, first_needed, policy } = request;
        let phase = self.check_final_sources(PromptWeights::new(binding, dense), txn, preview, last_next)?;
        let next = self.shifted_next_ids(txn, last_next)?;
        let weights = self.prefill_weights(binding, mtp)?;
        let start = usize::try_from(txn.start_position()).map_err(|_| Error::Overflow)?;
        // Input/draft host policy and all ten immutable device loans are live
        // throughout drain; never mint scalar committed products for prior rows.
        let rows = PrefillRows { tokens: &next, cell0: start, first_needed };
        let sources = DraftKvSources { prior, policy, weights, embedding };
        let result = producer.record(&mut self.device, &mut run, rows, sources).map_err(micro_driver_error)?;
        let prompt = FinalPromptPhase { txn, preview, last_next, phase };
        self.finish_draft_kv(PromptWeights::new(binding, dense), prompt, result, run.ring)
    }
}

#[path = "original_mtp_scalar_prefill.rs"]
mod scalar;
