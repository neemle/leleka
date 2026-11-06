//! Moved out of the parent module by STRA-338: impl PromptDeviceRows.

#[allow(unused_imports)]
use super::*;

impl<'source, 'arena, 'loan, 'ctx> PromptDeviceRows<'source, 'arena, 'loan, 'ctx> {
    /// Original Prefill consumes only the known-next conditioning prefix.
    /// Keep the genuine all-row residual on device for the shifted MTP input;
    /// the final seed is handled by Verifier, not by this prefill producer.
    pub(in crate::qwen_forward) fn preview_conditioning(
        &mut self,
        binding: &ModelBinding,
        cache: &DenseWeightCache<'ctx>,
        txn: &OriginalPromptTxn<'_, '_>,
    ) -> Result<PromptDeviceFinal> {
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
        let known_next = txn.known_prompt_next()?.ok_or(Error::IdentityMismatch)?;
        let lease_identity = self.device.lease_identity();
        self.device.resolve_guards().map_err(micro_driver_error)?;
        phase.seal_final()?;
        Ok(PromptDeviceFinal {
            binding: binding.identity(),
            phase,
            token: last.input.token(),
            position: last.input.position(),
            product: FinalProduct::DeviceConditioning { known_next },
            lease_identity,
        })
    }
    /// Read the real head row while retaining all physical R rows for MTP.
    /// The resulting final product is tied to this actual arena lease.
    pub(in crate::qwen_forward) fn preview_final(
        &mut self,
        binding: &ModelBinding,
        cache: &DenseWeightCache<'ctx>,
        txn: &OriginalPromptTxn<'_, '_>,
    ) -> Result<PromptDeviceFinal> {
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
            token: last.input.token(),
            position: last.input.position(),
            product: FinalProduct::Host(streams),
            lease_identity,
        })
    }
    /// Only the actual final-phase owner can lend the retained all-row R to
    /// the genuine MTP producer. No host reconstruction substitutes for it.
    pub(in crate::qwen_forward) fn with_final_residual<R>(
        &mut self,
        binding: &ModelBinding,
        cache: &DenseWeightCache<'ctx>,
        txn: &OriginalPromptTxn<'_, '_>,
        completed: &PromptDeviceFinal,
        execute: impl FnOnce(&mut OriginalDeviceResidual<'arena, 'loan, 'ctx>) -> Result<R>,
    ) -> Result<R> {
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
        let lease_identity = self.device.lease_identity();
        let streams = self.device.finish_prompt_row(txn.len() - 1).map_err(micro_driver_error)?;
        self.sources.validate(binding, cache)?;
        phase.seal_final()?;
        Ok(PromptDeviceFinal {
            binding: binding.identity(),
            phase,
            token: last.input.token(),
            position: last.input.position(),
            product: FinalProduct::Host(streams),
            lease_identity,
        })
    }
    pub(in crate::qwen_forward) fn initialize(
        binding: &ModelBinding,
        cache: &DenseWeightCache<'ctx>,
        context: &Context<'_>,
        producer: &mut OriginalPromptDevice<'ctx>,
        lease: OriginalPromptRows<'arena, 'loan, 'ctx>,
        rows: Vec<PromptDeviceSource<'source, 'ctx>>,
        stage: Option<leleka_cuda_driver::PromptInputStage<'_, 'ctx>>,
    ) -> Result<Self> {
        let context = cache.retained_context(binding, context)?;
        if rows.is_empty() || rows.len() != lease.rows() {
            return Err(Error::InvalidDimension);
        }
        let sources = Sources { binding: binding.identity(), context, rows, role: GrRole::Attention(0), validated: 0 };
        sources.validate(binding, cache)?;
        // Only initial real source staging: Original also uploads initial R
        // and PLE embeddings. Later layer phases retain this same device R.
        // The driver stages every row's streams and PLE embedding in place (one pass, same bytes and refusals).
        let deferred = sources.rows.iter().filter(|s| s.input.is_deferred()).count();
        if deferred != 0 && (deferred != sources.rows.len() || stage.is_none()) || deferred == 0 && stage.is_some() {
            return Err(Error::IdentityMismatch);
        }
        let result = if let Some(stage) = stage {
            (|| {
                let mut workspace = cache.native_batch_workspace(binding, context)?.ok_or(Error::IdentityMismatch)?;
                producer.initialize_staged(lease, &mut workspace, stage).map_err(micro_driver_error)
            })()
        } else {
            let mut slices = Vec::new();
            slices.try_reserve_exact(sources.rows.len()).map_err(|_| Error::InputAllocation)?;
            for s in &sources.rows {
                slices.push((s.input.streams().values(), s.input.ple_embedding()));
            }
            (|| {
                let mut workspace = cache.native_batch_workspace(binding, context)?.ok_or(Error::IdentityMismatch)?;
                producer.initialize_rows(lease, &mut workspace, &slices).map_err(micro_driver_error)
            })()
        };
        if producer.is_failed() {
            cache.transport_failure_flag(binding, context)?.set(true)
        }
        let device = result?;
        sources.validate(binding, cache)?;
        if let Some(phase) = sources.original_phase()? {
            phase.initialize(sources.rows.len())?;
        }
        Ok(Self { sources, device })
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
        binding: &ModelBinding,
        cache: &DenseWeightCache<'_>,
        txn: &QwenStepTxn<'_, '_>,
        index: usize,
        role: GrRole,
    ) -> Result<TokenLayer> {
        if index != self.sources.validated {
            return Err(Error::IdentityMismatch);
        }
        let id = self.sources.current(binding, cache, txn, index, role)?;
        self.sources.validated += 1;
        Ok(id)
    }
}
