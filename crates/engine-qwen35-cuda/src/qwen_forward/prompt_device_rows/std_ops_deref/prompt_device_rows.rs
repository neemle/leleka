//! PromptDeviceRows: initial staging of the chunk's rows to the device, the final point of the phase, and the
//! conditioning and final previews that keep the all-row residual for the shifted MTP input.
//! Only the final-phase owner can lend the retained residual to the MTP producer.

use super::{
    Context, DenseWeightCache, Error, FinalProduct, GrRole, ModelBinding, OriginalDeviceResidual, OriginalPromptDevice,
    OriginalPromptPhase, OriginalPromptRows, OriginalPromptTxn, Position, PromptDeviceFinal, PromptDeviceRows,
    PromptDeviceSource, PromptWeights, QwenStepTxn, Rc, Result, RowsUpload, Sources, TokenId, TokenLayer,
    micro_driver_error, run_transfer,
};

impl<'source, 'arena, 'loan, 'ctx> PromptDeviceRows<'source, 'arena, 'loan, 'ctx> {
    /// The final phase of `txn` is the one these rows hold: its phase, and the last row's token and position.
    fn final_point(
        &self,
        binding: &ModelBinding,
        cache: &DenseWeightCache<'ctx>,
        txn: &OriginalPromptTxn<'_, '_>,
    ) -> Result<(Rc<OriginalPromptPhase>, TokenId, Position)> {
        self.sources.validate(binding, cache)?;
        txn.validate_phase(GrRole::Final, false)?;
        if self.sources.role != GrRole::Final || self.sources.rows.len() != txn.len() {
            return Err(Error::IdentityMismatch);
        }
        let phase = self.sources.original_phase()?.ok_or(Error::IdentityMismatch)?;
        if !phase.same(&txn.phase()) {
            return Err(Error::IdentityMismatch);
        }
        let last = self.sources.rows.last().ok_or(Error::IdentityMismatch)?;
        if last.input.position().get().checked_add(1) != Some(txn.end_position()) {
            return Err(Error::IdentityMismatch);
        }
        Ok((phase, last.input.token(), last.input.position()))
    }
    /// Original Prefill consumes only the known-next conditioning prefix.
    /// Keep the genuine all-row residual on device for the shifted MTP input;
    /// the final seed is handled by Verifier, not by this prefill producer.
    pub(in crate::qwen_forward) fn preview_conditioning(
        &mut self,
        binding: &ModelBinding,
        cache: &DenseWeightCache<'ctx>,
        txn: &OriginalPromptTxn<'_, '_>,
    ) -> Result<PromptDeviceFinal> {
        let (phase, token, position) = self.final_point(binding, cache, txn)?;
        let known_next = txn.known_prompt_next()?.ok_or(Error::IdentityMismatch)?;
        let lease_identity = self.device.lease_identity();
        self.device.resolve_guards().map_err(micro_driver_error)?;
        phase.seal_final()?;
        Ok(PromptDeviceFinal {
            binding: binding.identity(),
            phase,
            token,
            position,
            product: FinalProduct::DeviceConditioning { known_next },
            lease_identity,
        })
    }
    /// Diagnostic (`LELEKA_Q4_PREFILL_TAP`): row `index` of the residual R as it stands now, one `hc * n` host row.
    pub(in crate::qwen_forward) fn tap_row(&mut self, index: usize) -> Result<Box<[f32]>> {
        self.device.read_prompt_row(index).map_err(micro_driver_error)
    }
    /// Read the real head row while retaining all physical R rows for MTP.
    /// The resulting final product is tied to this actual arena lease.
    pub(in crate::qwen_forward) fn preview_final(
        &mut self,
        binding: &ModelBinding,
        cache: &DenseWeightCache<'ctx>,
        txn: &OriginalPromptTxn<'_, '_>,
    ) -> Result<PromptDeviceFinal> {
        let (phase, token, position) = self.final_point(binding, cache, txn)?;
        let lease_identity = self.device.lease_identity();
        let streams = self.device.read_prompt_row(txn.len() - 1).map_err(micro_driver_error)?;
        self.sources.validate(binding, cache)?;
        if !lease_identity.same_lease(&self.device.lease_identity()) {
            return Err(Error::IdentityMismatch);
        }
        phase.seal_final()?;
        Ok(PromptDeviceFinal {
            binding: binding.identity(),
            phase,
            token,
            position,
            product: FinalProduct::Host(streams),
            lease_identity,
        })
    }
    /// Only the actual final-phase owner can lend the retained all-row R to
    /// the genuine MTP producer. No host reconstruction substitutes for it.
    pub(in crate::qwen_forward) fn with_final_residual<R>(
        &mut self,
        weights: PromptWeights<'_, 'ctx>,
        txn: &OriginalPromptTxn<'_, '_>,
        completed: &PromptDeviceFinal,
        execute: impl FnOnce(&mut OriginalDeviceResidual<'arena, 'loan, 'ctx>) -> Result<R>,
    ) -> Result<R> {
        let PromptWeights { binding, dense: cache } = weights;
        self.validate_preview(binding, cache, txn, completed)?;
        let value = execute(&mut self.device)?;
        self.validate_preview(binding, cache, txn, completed)?;
        Ok(value)
    }
    pub(in super::super) fn validate_preview(
        &self,
        binding: &ModelBinding,
        cache: &DenseWeightCache<'ctx>,
        txn: &OriginalPromptTxn<'_, '_>,
        completed: &PromptDeviceFinal,
    ) -> Result<()> {
        self.sources.validate(binding, cache)?;
        txn.validate_final(completed)?;
        if self.sources.role != GrRole::Final
            || self.sources.rows.len() != txn.len()
            || !completed.lease_identity.same_lease(&self.device.lease_identity())
            || self.sources.original_phase()?.is_none_or(|phase| !phase.same(&txn.phase()))
        {
            return Err(Error::IdentityMismatch);
        }
        Ok(())
    }
    pub(in crate::qwen_forward) fn finish_after_preview(
        self,
        binding: &ModelBinding,
        cache: &DenseWeightCache<'ctx>,
        txn: &OriginalPromptTxn<'_, '_>,
        completed: &PromptDeviceFinal,
    ) -> Result<()> {
        self.validate_preview(binding, cache, txn, completed)?;
        self.device.finish_after_preview().map_err(micro_driver_error)?;
        txn.validate_final(completed)
    }
    pub(in crate::qwen_forward) fn finish_after_preview_rows(
        self,
        binding: &ModelBinding,
        cache: &DenseWeightCache<'ctx>,
        txn: &OriginalPromptTxn<'_, '_>,
        completed: &PromptDeviceFinal,
    ) -> Result<OriginalPromptRows<'arena, 'loan, 'ctx>> {
        self.validate_preview(binding, cache, txn, completed)?;
        let rows = self.device.into_rows_after_preview().map_err(micro_driver_error)?;
        txn.validate_final(completed)?;
        Ok(rows)
    }
    pub(in crate::qwen_forward) fn finish(
        self,
        binding: &ModelBinding,
        cache: &DenseWeightCache<'ctx>,
        txn: &OriginalPromptTxn<'_, '_>,
    ) -> Result<PromptDeviceFinal> {
        let (phase, token, position) = self.final_point(binding, cache, txn)?;
        let lease_identity = self.device.lease_identity();
        let streams = self.device.finish_prompt_row(txn.len() - 1).map_err(micro_driver_error)?;
        self.sources.validate(binding, cache)?;
        phase.seal_final()?;
        Ok(PromptDeviceFinal {
            binding: binding.identity(),
            phase,
            token,
            position,
            product: FinalProduct::Host(streams),
            lease_identity,
        })
    }
    pub(in crate::qwen_forward) fn initialize(
        weights: PromptWeights<'_, 'ctx>,
        context: &Context<'_>,
        producer: &mut OriginalPromptDevice<'ctx>,
        upload: RowsUpload<'_, 'arena, 'loan, 'ctx>,
        rows: Vec<PromptDeviceSource<'source, 'ctx>>,
    ) -> Result<Self> {
        let PromptWeights { binding, dense: cache } = weights;
        let RowsUpload { lease, stage } = upload;
        let context = cache.retained_context(binding, context)?;
        if rows.is_empty() || rows.len() != lease.rows() {
            return Err(Error::InvalidDimension);
        }
        let sources = Sources { binding: binding.identity(), context, rows, role: GrRole::Attention(0), validated: 0 };
        sources.validate(binding, cache)?;
        // Only initial real source staging: Original also uploads initial R
        // and PLE embeddings. Later layer phases retain this same device R.
        // The driver stages every row's streams and PLE embedding in place (one pass, same bytes and refusals).
        sources.check_staging(stage.is_some())?;
        let device = Self::stage_rows(weights, context, producer, RowsUpload { lease, stage }, &sources)?;
        sources.finish_initialize(binding, cache)?;
        Ok(Self { sources, device })
    }
    fn stage_rows(
        weights: PromptWeights<'_, 'ctx>,
        context: &Context<'_>,
        producer: &mut OriginalPromptDevice<'ctx>,
        upload: RowsUpload<'_, 'arena, 'loan, 'ctx>,
        sources: &Sources<'source, 'ctx>,
    ) -> Result<OriginalDeviceResidual<'arena, 'loan, 'ctx>> {
        let RowsUpload { lease, stage } = upload;
        if let Some(stage) = stage {
            return run_transfer(weights, context, producer, (), |producer, workspace| {
                producer.initialize_staged(lease, workspace, stage).map_err(micro_driver_error)
            });
        }
        let mut slices = Vec::new();
        slices.try_reserve_exact(sources.rows.len()).map_err(|_| Error::InputAllocation)?;
        for s in &sources.rows {
            slices.push((s.input.streams().values(), s.input.ple_embedding()));
        }
        run_transfer(weights, context, producer, (), |producer, workspace| {
            producer.initialize_rows(lease, workspace, &slices).map_err(micro_driver_error)
        })
    }
    pub(in crate::qwen_forward) fn validate_original_rows(
        &mut self,
        binding: &ModelBinding,
        cache: &DenseWeightCache<'_>,
    ) -> Result<()> {
        self.sources.original_all(binding, cache, false)
    }
    pub(in crate::qwen_forward) fn validate_row(
        &mut self,
        weights: PromptWeights<'_, '_>,
        txn: &QwenStepTxn<'_, '_>,
        index: usize,
        role: GrRole,
    ) -> Result<TokenLayer> {
        if index != self.sources.validated {
            return Err(Error::IdentityMismatch);
        }
        let id = self.sources.current(weights, txn, index, role)?;
        self.sources.validated += 1;
        Ok(id)
    }
}
