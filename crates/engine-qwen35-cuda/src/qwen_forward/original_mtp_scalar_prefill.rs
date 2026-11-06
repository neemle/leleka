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
        self.sources.validate(binding, dense)?;
        txn.validate_final(preview)?;
        preview.validate_conditioning(last_next)?;
        let phase = self.sources.original_phase()?.ok_or(Error::IdentityMismatch)?;
        if self.sources.role != GrRole::Final
            || self.sources.rows.len() != txn.len()
            || !phase.same(&txn.phase())
            || !preview.lease_identity.same_lease(&self.device.lease_identity())
            || !self.device.context_matches(self.sources.context)
            || !std::ptr::eq(txn.context()?, self.sources.context)
        {
            return Err(Error::IdentityMismatch);
        }
        if txn.known_prompt_next()?.is_some_and(|known| known != last_next) {
            return Err(Error::IdentityMismatch);
        }
        let vocab = Dimension::new(248320)?;
        if last_next != TokenId::new(u64::from(last_next.get()), vocab)? {
            return Err(Error::InvalidToken);
        }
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
        let context = self.sources.context;
        // Exact Original acquisition order, authentic pack descriptor checks.
        // The retained scalar weights come from the same owner the drafter was built with: the pinned pack's cache, or with an RT
        // directory (--mtp-rt-dir) its own bank, whose buffers are not the MoE cache's. Check against that owner.
        let matrix = |role, expected| -> Result<Rc<leleka_cuda_driver::DeviceBuffer<'ctx>>> {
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
        };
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
                    match matrix(role, shape) {
                        Ok(b) if std::ptr::eq(buffer, &*b) => {}
                        Ok(_) => {
                            crate::bringup_trace!(
                                "DBG scalar draft-kv matrix {role:?}: buffer is not the retained one"
                            );
                            return Err(leleka_cuda_driver::Error::InvalidProjectionShape);
                        }
                        Err(e) => {
                            crate::bringup_trace!("DBG scalar draft-kv matrix {role:?} err {e:?}");
                            return Err(leleka_cuda_driver::Error::InvalidProjectionShape);
                        }
                    }
                }
                Ok(())
            })
            .map_err(micro_driver_error)?;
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
                let pending = OriginalDraftKvPending {
                    binding: binding.identity(),
                    phase,
                    first: txn.start_position(),
                    end: txn.end_position(),
                    last_next,
                    completed,
                };
                pending.validate_current(binding, txn, preview, ring)?;
                OriginalPromptDraftOutcome::Completed(pending)
            }
        })
    }
}
