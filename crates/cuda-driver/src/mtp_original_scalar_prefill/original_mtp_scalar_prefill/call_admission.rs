//! The admission of one `OriginalMtpScalarPrefill::record_impl` call (STRA-338): the owner and prompt checks, the
//! alias checks and weight staging, and the policy claim. The group loop is in `group_loop.rs` and the capture of one
//! group in `group_capture.rs`.

use super::{
    BufferHandle, DraftKvOutcome, Error, ExternalOwners, MTP_ORIGINAL_MAX_CELLS, MtpInt8Snapshot, MtpOriginalInt8,
    NativeBatchWorkspace, OriginalDeviceResidual, OriginalMtpEmbedding, OriginalMtpPrefill,
    OriginalMtpRetainedScalarWeights, OriginalMtpScalarPolicy, OriginalMtpScalarPrefill, OriginalMtpScalarWeights,
    OriginalPromptRows, OriginalPromptSpan, PrefillRows, Rc, RecordRun, Result, ScalarCall, ScalarDraftKvSources,
    ScalarOperands, ScalarStaged,
};

/// Byte extents of the eleven weights: the ten of the MTP prefill and the GR inject matrix.
const SCALAR_EXTENTS: [usize; 11] = [
    10240,
    2560 * 80 * 34,
    40960,
    2560 * 80 * 34,
    40960,
    320 * 10240 * 2,
    10240 * 320 * 2,
    512 * 80 * 34,
    512 * 80 * 34,
    1024,
    4 * 10240 * 2,
];

impl<'ctx> OriginalMtpScalarPrefill<'ctx> {
    /// Literal cached device-input or mapped-input per-T graph scheduling.
    /// Unsupported storage/math branches return explicit fallback, never completion.
    pub(in super::super) fn record_impl<'arena, 'loan>(
        &mut self,
        residual: &mut OriginalDeviceResidual<'arena, 'loan, 'ctx>,
        run: &mut RecordRun<'_, 'ctx, impl FnMut() -> bool>,
        rows: PrefillRows<'_>,
        sources: ScalarDraftKvSources<'_, 'ctx>,
    ) -> Result<DraftKvOutcome> {
        let PrefillRows { tokens, cell0, first_needed } = rows;
        let ScalarDraftKvSources { prior, retained, policy } = sources;
        let call = ScalarCall { prior, tokens, cell0, first_needed, policy };
        self.record_scalar(residual, run, &call, retained)
    }
    fn record_scalar(
        &mut self,
        residual: &mut OriginalDeviceResidual<'_, '_, 'ctx>,
        run: &mut RecordRun<'_, 'ctx, impl FnMut() -> bool>,
        call: &ScalarCall<'_>,
        retained: Rc<OriginalMtpRetainedScalarWeights<'ctx>>,
    ) -> Result<DraftKvOutcome> {
        if let Some(outcome) = Self::early_outcome(call.policy, call.tokens)? {
            return Ok(outcome);
        }
        let (weights, embedding) = retained.loans(self.context)?;
        self.validate_owners(run.workspace, run.ring, call.prior)?;
        self.validate_prompt(residual, run.ring, call, &embedding)?;
        let Some(first_group) = self.first_group(call) else {
            return Ok(DraftKvOutcome::Skipped);
        };
        let rows = residual.lease_mut();
        let staged = self.stage_scalar(rows, run.workspace, run.ring, (&weights, &embedding))?;
        self.claim_policy(&retained, call.prior, call.policy)?;
        let operands = ScalarOperands { staged: &staged, retained: &retained, embedding: &embedding };
        self.record_groups(rows, run, (call, first_group), operands)
    }
    fn early_outcome(policy: &OriginalMtpScalarPolicy, tokens: &[i32]) -> Result<Option<DraftKvOutcome>> {
        if let Some(fallback) = OriginalMtpPrefill::fallback_for(&policy.kv, tokens) {
            return Ok(Some(DraftKvOutcome::Fallback(fallback)));
        }
        OriginalMtpPrefill::reject_bad_rope(&policy.kv)?;
        Ok(None)
    }
    /// The owner, the draft ring, its prior snapshot and the batch workspace must all belong to this context.
    fn validate_owners(
        &self,
        workspace: &NativeBatchWorkspace<'ctx>,
        ring: &MtpOriginalInt8<'ctx>,
        prior: &MtpInt8Snapshot,
    ) -> Result<()> {
        self.validate()?;
        ring.validate_original_main(self.scratch.as_ref().ok_or(Error::ContextPoisoned)?)?;
        ring.validate_snapshot(prior)?;
        workspace.validate_context(self.context)?;
        ring.validate_context(self.context)
    }
    /// The prompt must fit the residual rows, the ring and the owner, and every token must index the embedding table.
    fn validate_prompt(
        &self,
        residual: &OriginalDeviceResidual<'_, '_, 'ctx>,
        ring: &MtpOriginalInt8<'ctx>,
        call: &ScalarCall<'_>,
        embedding: &OriginalMtpEmbedding<'_, 'ctx>,
    ) -> Result<()> {
        if self.shape_rejected(residual, ring, call) {
            return Err(Error::InvalidProjectionShape);
        }
        if call.tokens.iter().any(|t| *t < 0 || *t as usize >= embedding.vocab()) {
            return Err(Error::InvalidProjectionShape);
        }
        Ok(())
    }
    fn shape_rejected(
        &self,
        residual: &OriginalDeviceResidual<'_, '_, 'ctx>,
        ring: &MtpOriginalInt8<'ctx>,
        call: &ScalarCall<'_>,
    ) -> bool {
        let len = call.tokens.len();
        !residual.context_matches(self.context)
            || len != residual.rows()
            || len > self.prompt_cap
            || call.cell0.checked_add(len).is_none_or(|n| n > MTP_ORIGINAL_MAX_CELLS)
            || ring.max_t < self.max_t
    }
    /// Original skips WHOLE groups whose end<=first_needed, not individual rows.
    fn first_group(&self, call: &ScalarCall<'_>) -> Option<usize> {
        let len = call.tokens.len();
        (0..len).step_by(self.max_t).find(|c| call.cell0 + *c + self.max_t.min(len - *c) > call.first_needed)
    }
    fn stage_scalar(
        &self,
        rows: &OriginalPromptRows<'_, '_, 'ctx>,
        workspace: &NativeBatchWorkspace<'ctx>,
        ring: &MtpOriginalInt8<'ctx>,
        operands: (&OriginalMtpScalarWeights<'_, 'ctx>, &OriginalMtpEmbedding<'_, 'ctx>),
    ) -> Result<ScalarStaged> {
        let (rh, rbytes) = rows.common_span(OriginalPromptSpan::R)?;
        self.reject_input_alias(rh, rbytes)?;
        self.reject_state_aliases(workspace, ring)?;
        let owners = ExternalOwners { rows, workspace, ring };
        let (wh, eh) = self.stage_weights(&owners, operands, rh)?;
        Ok(ScalarStaged { wh, eh, rh, rbytes })
    }
    fn reject_input_alias(&self, rh: BufferHandle, rbytes: usize) -> Result<()> {
        for own in [&self.scratch, &self.records, &self.status].into_iter().flatten() {
            if rh.overlaps(rbytes, own.handle.ok_or(Error::ContextPoisoned)?, own.bytes) {
                return Err(Error::OutputAliasesInput);
            }
        }
        Ok(())
    }
    fn reject_state_aliases(&self, workspace: &NativeBatchWorkspace<'ctx>, ring: &MtpOriginalInt8<'ctx>) -> Result<()> {
        for own in [&self.scratch, &self.records, &self.status].into_iter().flatten() {
            ring.reject_state_alias(own)?;
            let h = own.handle.ok_or(Error::ContextPoisoned)?;
            workspace.reject_alias(h, own.bytes)?;
            Self::reject_ring_overlap(ring, h, own.bytes)?;
        }
        Ok(())
    }
    fn reject_ring_overlap(ring: &MtpOriginalInt8<'ctx>, h: BufferHandle, bytes: usize) -> Result<()> {
        for other in ring.buffers()?.iter().flatten() {
            if h.overlaps(bytes, other.handle.ok_or(Error::ContextPoisoned)?, other.bytes) {
                return Err(Error::OutputAliasesInput);
            }
        }
        Ok(())
    }
    fn stage_weights(
        &self,
        owners: &ExternalOwners<'_, '_, '_, 'ctx>,
        operands: (&OriginalMtpScalarWeights<'_, 'ctx>, &OriginalMtpEmbedding<'_, 'ctx>),
        rh: BufferHandle,
    ) -> Result<([BufferHandle; 11], BufferHandle)> {
        let (weights, embedding) = operands;
        let wr = [
            weights.input.embedding_norm,
            weights.input.embedding_fc,
            weights.input.hidden_norm,
            weights.input.hidden_fc,
            weights.input.gr_norm,
            weights.input.gr_down,
            weights.input.gr_up,
            weights.input.key,
            weights.input.value,
            weights.input.key_norm,
            weights.gr_inject,
        ];
        let mut wh = [rh; 11];
        for i in 0..11 {
            wh[i] = self.external(owners, wr[i], SCALAR_EXTENTS[i])?;
        }
        let eh = self.external(owners, embedding.table, embedding.table.bytes)?;
        Self::reject_overlapping_weights(&wh)?;
        Ok((wh, eh))
    }
    fn reject_overlapping_weights(wh: &[BufferHandle; 11]) -> Result<()> {
        let extents = SCALAR_EXTENTS;
        for i in 0..wh.len() {
            for j in 0..i {
                if wh[i].overlaps(extents[i], wh[j], extents[j])
                    && !(wh[i].qwen_address() == wh[j].qwen_address() && extents[i] == extents[j])
                {
                    return Err(Error::OutputAliasesInput);
                }
            }
        }
        Ok(())
    }
    /// The first call pins the weights, the ring and the rope/GR policy; later calls must use the same.
    fn claim_policy(
        &mut self,
        retained: &Rc<OriginalMtpRetainedScalarWeights<'ctx>>,
        prior: &MtpInt8Snapshot,
        policy: &OriginalMtpScalarPolicy,
    ) -> Result<()> {
        let kv = &policy.kv;
        let key = [
            policy.gr as u32,
            policy.per_group_sync as u32,
            kv.theta_scale.to_bits(),
            kv.freq_scale.to_bits(),
            kv.corr_low.to_bits(),
            kv.corr_high.to_bits(),
            kv.ext_factor.to_bits(),
            kv.mscale.to_bits(),
            0,
        ];
        if self.retained.as_ref().is_some_and(|old| !Rc::ptr_eq(old, retained))
            || self.ring_id.as_ref().is_some_and(|id| !id.same_owner(&prior.owner_id()))
            || self.policy_key.is_some_and(|old| old != key)
        {
            return Err(Error::InvalidProjectionShape);
        }
        self.retained = Some(retained.clone());
        self.ring_id = Some(prior.owner_id());
        self.policy_key = Some(key);
        Ok(())
    }
}
