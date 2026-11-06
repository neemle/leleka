//! Private child of prompt_device_rows. The real pending prompt and Final phase
//! remain authoritative. Original Prefill conditions draft KV on the next known
//! prompt token; preceding next-IDs come from the same pending input owners.
//! The final prompt seed and sampled ID belong to the separate Verifier path.
use super::super::moe_weight_cache::MoeWeightCache;
use super::*;
use crate::model_binding::qwen4exp_input::{MtpKind, MtpRole};
use leleka_cuda_driver::{
    CompletedDraftKv, DraftKvOutcome, DraftKvPolicy, MtpInt8Snapshot, MtpOriginalInt8, NativeBatchWorkspace,
    OriginalMtpEmbedding, OriginalMtpPrefill, OriginalMtpPrefillWeights,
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
        binding: &ModelBinding,
        dense: &DenseWeightCache<'ctx>,
        txn: &OriginalPromptTxn<'_, '_>,
        preview: &PromptDeviceFinal,
        last_next: TokenId,
    ) -> Result<Rc<OriginalPromptPhase>> {
        self.sources.validate(binding, dense)?;
        txn.validate_final(preview)?;
        preview.validate_conditioning(last_next)?;
        let phase = self.sources.original_phase()?.ok_or(Error::IdentityMismatch)?;
        if self.sources.role != GrRole::Final
            || self.sources.rows.len() != txn.len()
            || !phase.same(&txn.phase())
            || !self.device.context_matches(self.sources.context)
            || !std::ptr::eq(txn.context()?, self.sources.context)
        {
            return Err(Error::IdentityMismatch);
        }
        check_vocabulary(last_next)?;
        Ok(phase)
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
        binding: &ModelBinding,
        dense: &DenseWeightCache<'ctx>,
        pending: (&OriginalPromptTxn<'_, '_>, &PromptDeviceFinal, TokenId),
        phase: Rc<OriginalPromptPhase>,
        result: DraftKvOutcome,
        ring: &MtpOriginalInt8<'ctx>,
    ) -> Result<OriginalPromptDraftOutcome> {
        let (txn, preview, last_next) = pending;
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
        Ok(OriginalMtpPrefillWeights {
            embedding_norm: matrix(MtpRole::EmbeddingNorm, (MtpKind::F32, 1, 2560))?,
            embedding_fc: matrix(MtpRole::FcEmbedding, (MtpKind::Q8_0, 2560, 2560))?,
            hidden_norm: matrix(MtpRole::HiddenNorm, (MtpKind::F32, 1, 10240))?,
            hidden_fc: matrix(MtpRole::FcHidden, (MtpKind::Q8_0, 2560, 2560))?,
            gr_norm: matrix(MtpRole::AttentionNorm, (MtpKind::F32, 1, 10240))?,
            gr_down: matrix(MtpRole::AttentionDown, (MtpKind::Bf16, 320, 10240))?,
            gr_up: matrix(MtpRole::AttentionUp, (MtpKind::Bf16, 10240, 320))?,
            key: matrix(MtpRole::KeyProjection, (MtpKind::Q8_0, 512, 2560))?,
            value: matrix(MtpRole::ValueProjection, (MtpKind::Q8_0, 512, 2560))?,
            key_norm: matrix(MtpRole::KeyNorm, (MtpKind::F32, 1, 256))?,
        })
    }
}
impl<'source, 'arena, 'loan, 'ctx> PromptDeviceRows<'source, 'arena, 'loan, 'ctx> {
    /// Called after the genuine all-row conditioning phase while its physical R
    /// loan survives. `last_next` must match that phase's known next prompt ID.
    /// Original Prefill neither invokes the output head nor samples this ID.
    #[allow(clippy::too_many_arguments)]
    pub(in crate::qwen_forward) fn record_original_draft_kv(
        &mut self,
        binding: &ModelBinding,
        dense: &DenseWeightCache<'ctx>,
        mtp: &MoeWeightCache<'ctx>,
        txn: &OriginalPromptTxn<'_, '_>,
        preview: &PromptDeviceFinal,
        last_next: TokenId,
        producer: &mut OriginalMtpPrefill<'ctx>,
        workspace: &mut NativeBatchWorkspace<'ctx>,
        ring: &mut MtpOriginalInt8<'ctx>,
        prior: &MtpInt8Snapshot,
        embedding: OriginalMtpEmbedding<'_, '_>,
        first_needed: usize,
        policy: &DraftKvPolicy,
        cancelled: impl FnMut() -> bool,
    ) -> Result<OriginalPromptDraftOutcome> {
        let phase = self.check_final_sources(binding, dense, txn, preview, last_next)?;
        let next = self.shifted_next_ids(txn, last_next)?;
        let weights = self.prefill_weights(binding, mtp)?;
        let start = usize::try_from(txn.start_position()).map_err(|_| Error::Overflow)?;
        // Input/draft host policy and all ten immutable device loans are live
        // throughout drain; never mint scalar committed products for prior rows.
        #[rustfmt::skip]
        let result = producer.record(&mut self.device, workspace, ring, prior, &next, start, first_needed, weights,
            embedding, policy, cancelled).map_err(micro_driver_error)?;
        self.finish_draft_kv(binding, dense, (txn, preview, last_next), phase, result, ring)
    }
}

#[path = "original_mtp_scalar_prefill.rs"]
mod scalar;
