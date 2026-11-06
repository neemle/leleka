//! Private child of genuine original_mtp_prefill runtime adapter. Same Final
//! phase, shifted actual IDs and current ring receipt, literal scalar producer.
use super::*;
use crate::qwen_forward::moe_weight_cache::RetainedOriginalMtpWeights;
use leleka_cuda_driver::{OriginalMtpActor, OriginalMtpRetainedScalarWeights, OriginalMtpScalarPolicy};
impl<'source, 'arena, 'loan, 'ctx> PromptDeviceRows<'source, 'arena, 'loan, 'ctx> {
    /// Original Prefill uses only known-next conditioning with no head/D2H.
    /// The genuine all-row R and immutable input owners survive through drain.
    #[allow(clippy::too_many_arguments)]
    pub(in crate::qwen_forward) fn record_original_scalar_draft_kv(
        &mut self,
        binding: &ModelBinding,
        dense: &DenseWeightCache<'ctx>,
        mtp: &RetainedOriginalMtpWeights<'ctx>,
        txn: &OriginalPromptTxn<'_, '_>,
        preview: &PromptDeviceFinal,
        last_next: TokenId,
        producer: &mut OriginalMtpActor<'ctx>,
        workspace: &mut NativeBatchWorkspace<'ctx>,
        ring: &mut MtpOriginalInt8<'ctx>,
        prior: &MtpInt8Snapshot,
        retained: Rc<OriginalMtpRetainedScalarWeights<'ctx>>,
        first_needed: usize,
        policy: &OriginalMtpScalarPolicy,
        cancelled: impl FnMut() -> bool,
    ) -> Result<OriginalPromptDraftOutcome> {
        let phase = self.check_scalar_sources(binding, dense, txn, preview, last_next)?;
        let next = self.shifted_next_ids(txn, last_next)?;
        let context = self.sources.context;
        check_retained_matrices(binding, mtp, context, &retained)?;
        // Input/draft host policy and all eleven immutable device owners are live
        // throughout drain; never mint scalar committed products for prior rows.
        let result = producer
            .record_scalar_prefill(
                &mut self.device,
                workspace,
                ring,
                prior,
                &next,
                usize::try_from(txn.start_position()).map_err(|_| Error::Overflow)?,
                first_needed,
                retained,
                policy,
                cancelled,
            )
            .map_err(micro_driver_error)?;
        self.finish_draft_kv(binding, dense, (txn, preview, last_next), phase, result, ring)
    }
}

/// The retained scalar weights come from the same owner the drafter was built with: each of the eleven roles must have
/// the
/// pack's shape and be the very buffer the loans hold.
fn check_retained_matrices<'ctx>(
    binding: &ModelBinding,
    mtp: &RetainedOriginalMtpWeights<'ctx>,
    context: &'ctx leleka_cuda_driver::Context<'ctx>,
    retained: &Rc<OriginalMtpRetainedScalarWeights<'ctx>>,
) -> Result<()> {
    // Exact Original acquisition order, authentic pack descriptor checks.
    retained
        .with_whole_loans(context, |weights, _| {
            for (buffer, role, shape) in [
                (weights.input.embedding_norm, MtpRole::EmbeddingNorm, (MtpKind::F32, 1, 2560)),
                (weights.input.embedding_fc, MtpRole::FcEmbedding, (MtpKind::Q8_0, 2560, 2560)),
                (weights.input.hidden_norm, MtpRole::HiddenNorm, (MtpKind::F32, 1, 10240)),
                (weights.input.hidden_fc, MtpRole::FcHidden, (MtpKind::Q8_0, 2560, 2560)),
                (weights.input.gr_norm, MtpRole::AttentionNorm, (MtpKind::F32, 1, 10240)),
                (weights.input.gr_down, MtpRole::AttentionDown, (MtpKind::Bf16, 320, 10240)),
                (weights.input.gr_up, MtpRole::AttentionUp, (MtpKind::Bf16, 10240, 320)),
                (weights.input.key, MtpRole::KeyProjection, (MtpKind::Q8_0, 512, 2560)),
                (weights.input.value, MtpRole::ValueProjection, (MtpKind::Q8_0, 512, 2560)),
                (weights.input.key_norm, MtpRole::KeyNorm, (MtpKind::F32, 1, 256)),
                (weights.gr_inject, MtpRole::AttentionInject, (MtpKind::Bf16, 4, 10240)),
            ] {
                check_role(buffer, role, pack_matrix(mtp, binding, context, role, shape))?;
            }
            Ok(())
        })
        .map_err(micro_driver_error)
}

/// The retained scalar weights come from the same owner the drafter was built with: the pinned pack's cache, or with
/// an RT
/// directory (--mtp-rt-dir) its own bank, whose buffers are not the MoE cache's. Check against that owner.
fn pack_matrix<'ctx>(
    mtp: &RetainedOriginalMtpWeights<'ctx>,
    binding: &ModelBinding,
    context: &'ctx leleka_cuda_driver::Context<'ctx>,
    role: MtpRole,
    expected: (MtpKind, usize, usize),
) -> Result<Rc<leleka_cuda_driver::DeviceBuffer<'ctx>>> {
    let (kind, rows, columns, buffer) = mtp.matrix(binding, context, role)?;
    if (kind, rows, columns) != expected {
        crate::bringup_trace!(
            "DBG scalar draft-kv matrix {role:?}: pack has {:?} {rows}x{columns}, expected {:?}",
            kind,
            expected
        );
        return Err(Error::InvalidDimension);
    }
    Ok(buffer)
}

/// The pack's matrix of `role` must be the very buffer the retained loans hold.
fn check_role(
    buffer: &leleka_cuda_driver::DeviceBuffer<'_>,
    role: MtpRole,
    found: Result<Rc<leleka_cuda_driver::DeviceBuffer<'_>>>,
) -> std::result::Result<(), leleka_cuda_driver::Error> {
    match found {
        Ok(b) if std::ptr::eq(buffer, &*b) => Ok(()),
        Ok(_) => {
            crate::bringup_trace!("DBG scalar draft-kv matrix {role:?}: buffer is not the retained one");
            Err(leleka_cuda_driver::Error::InvalidProjectionShape)
        }
        Err(e) => {
            crate::bringup_trace!("DBG scalar draft-kv matrix {role:?} err {e:?}");
            Err(leleka_cuda_driver::Error::InvalidProjectionShape)
        }
    }
}

impl<'source, 'arena, 'loan, 'ctx> PromptDeviceRows<'source, 'arena, 'loan, 'ctx> {
    fn sources_agree(
        &self,
        txn: &OriginalPromptTxn<'_, '_>,
        preview: &PromptDeviceFinal,
        phase: &OriginalPromptPhase,
    ) -> Result<bool> {
        Ok(self.sources.role == GrRole::Final
            && self.sources.rows.len() == txn.len()
            && phase.same(&txn.phase())
            && preview.lease_identity.same_lease(&self.device.lease_identity())
            && self.device.context_matches(self.sources.context)
            && std::ptr::eq(txn.context()?, self.sources.context))
    }

    /// The scalar producer also pins the lease and the prompt's known next token.
    fn check_scalar_sources(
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
        if !self.sources_agree(txn, preview, &phase)? {
            return Err(Error::IdentityMismatch);
        }
        if txn.known_prompt_next()?.is_some_and(|known| known != last_next) {
            return Err(Error::IdentityMismatch);
        }
        check_vocabulary(last_next)?;
        Ok(phase)
    }
}
