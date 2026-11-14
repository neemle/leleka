//! OutputStage loading and logits: uploads the fixed Q6_K head once per context, the compact (device argmax) variant,
//! the logits entry points for prompt, decode and MTP greedy, step checks and arming the per-request sampler.

use super::{
    BindingIdentity, Context, Dimension, EMBEDDING, Error, FiniteLogits, GrStage, HEAD_GREEDY_WORKSPACE_BYTES,
    InjectedResidual, LayerId, LogitValues, LogitsRow, ModelBinding, OUTPUT_STAGE_BUDGET, OUTPUT_WEIGHT_BYTES,
    OutputStage, Position, QwenStepTxn, ResidualAtLayer, Result, Stage, TokenId, binding_error, combine, driver_error,
    greedy, validate_weight_owner,
};

impl<'context, 'driver> OutputStage<'context, 'driver> {
    #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    pub(in crate::qwen_forward) fn logits_original_prompt(
        &self,
        binding: &ModelBinding,
        completed: &super::super::super::prompt_device_rows::PromptDeviceFinal,
        txn: &super::super::super::session::original_prompt::OriginalPromptTxn<'_, '_>,
        cache: &super::super::super::dense_weight_cache::DenseWeightCache<'_>,
    ) -> Result<FiniteLogits> {
        txn.validate_final(completed)?;
        let context = txn.context()?;
        if !self.binding.matches(&binding.identity()) || !std::ptr::eq(self.context, context) {
            return Err(Error::IdentityMismatch);
        }
        let mixed = Self::finite_final_mix(binding, completed, txn, cache)?;
        if self.sampler_wants(completed.position())? {
            return Err(Error::Unsupported(Stage::Output));
        }
        let row = LogitsRow { binding: binding.identity(), token: completed.token(), position: completed.position() };
        let logits = self.project_mixed(row, &mixed, context, false)?;
        self.certify_prompt_logits(binding, completed, txn, logits)
    }
    #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    fn finite_final_mix(
        binding: &ModelBinding,
        completed: &super::super::super::prompt_device_rows::PromptDeviceFinal,
        txn: &super::super::super::session::original_prompt::OriginalPromptTxn<'_, '_>,
        cache: &super::super::super::dense_weight_cache::DenseWeightCache<'_>,
    ) -> Result<Box<[f32]>> {
        let mixed = GrStage::final_mix_original_prompt(binding, completed, txn, cache)?;
        if mixed.len() != EMBEDDING || mixed.iter().any(|value| !value.is_finite()) {
            return Err(Error::NonFinite);
        }
        Ok(mixed)
    }
    #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    fn certify_prompt_logits(
        &self,
        binding: &ModelBinding,
        completed: &super::super::super::prompt_device_rows::PromptDeviceFinal,
        txn: &super::super::super::session::original_prompt::OriginalPromptTxn<'_, '_>,
        logits: FiniteLogits,
    ) -> Result<FiniteLogits> {
        txn.validate_final(completed)?;
        logits.validate_for(&binding.identity(), completed.token(), completed.position())?;
        if matches!(&logits.values, LogitValues::Compact(_)) {
            self.record_compact_completion()?;
        }
        Ok(logits)
    }
    /// Validate and upload the one fixed output tensor once for this context.
    /// The caller retains this stage for subsequent tokens; no per-token head
    /// re-read or matrix transfer occurs.
    pub(crate) fn load(binding: &ModelBinding, context: &'context Context<'driver>) -> Result<Self> {
        let required = context.allocated_bytes().checked_add(OUTPUT_STAGE_BUDGET).ok_or(Error::Overflow)?;
        if required > context.budget_bytes() {
            return Err(Error::InputAllocation);
        }

        let weights = binding.output_weights().map_err(binding_error)?;
        validate_weight_owner(&weights, &binding.identity())?;
        let mut device_weights = context.allocate(OUTPUT_WEIGHT_BYTES).map_err(driver_error)?;
        if let Err(error) = device_weights.copy_from(weights.bytes()) {
            let primary = driver_error(error);
            return combine(Err(primary), device_weights.release().map_err(driver_error));
        }

        Ok(Self {
            context,
            binding: binding.identity(),
            weights: device_weights,
            compact: std::cell::RefCell::new(None),
            sampler: std::cell::RefCell::new(None),
            #[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
            compact_completions: std::cell::Cell::new(0),
            #[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
            reset_replay_record: std::cell::Cell::new(false),
            #[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
            reset_replay_logits: std::cell::RefCell::new(None),
        })
    }

    // Explicit private qualification factory only. The fixed owner is charged
    // before the existing head load and before the caller's profile preload.
    #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    pub(crate) fn load_compact(binding: &ModelBinding, context: &'context Context<'driver>) -> Result<Self> {
        Self::check_compact_budget(context)?;
        let workspace = context.head_greedy_workspace().map_err(driver_error)?;
        if workspace.allocated_bytes() != HEAD_GREEDY_WORKSPACE_BYTES {
            let primary = Error::InvalidDimension;
            let _ = workspace.close();
            return Err(primary);
        }
        match Self::load(binding, context) {
            Ok(mut stage) => {
                *stage.compact.get_mut() = Some(workspace);
                Ok(stage)
            }
            Err(primary) => {
                // All workspace resources are attempted; its actual Context
                // retains uncertainty. The source/load error remains primary.
                let _ = workspace.close();
                Err(primary)
            }
        }
    }

    #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    fn check_compact_budget(context: &Context<'driver>) -> Result<()> {
        let required = context
            .allocated_bytes()
            .checked_add(OUTPUT_STAGE_BUDGET)
            .and_then(|bytes| bytes.checked_add(HEAD_GREEDY_WORKSPACE_BYTES))
            .ok_or(Error::Overflow)?;
        let physical = HEAD_GREEDY_WORKSPACE_BYTES.checked_add(128 * 1024 * 1024).ok_or(Error::Overflow)?;
        if required > context.budget_bytes() {
            return Err(Error::InputAllocation);
        }
        let (free, _) = context.memory_info().map_err(driver_error)?;
        if free < physical {
            return Err(Error::InputAllocation);
        }
        Ok(())
    }

    pub(in super::super::super) fn logits(
        &self,
        binding: &ModelBinding,
        residual: &InjectedResidual,
        txn: &mut QwenStepTxn,
    ) -> Result<FiniteLogits> {
        self.logits_cached(binding, residual, txn, None)
    }

    pub(in super::super::super) fn logits_cached(
        &self,
        binding: &ModelBinding,
        residual: &InjectedResidual,
        txn: &mut QwenStepTxn,
        cache: Option<&super::super::super::dense_weight_cache::DenseWeightCache<'_>>,
    ) -> Result<FiniteLogits> {
        let identity = binding.identity();
        let (token, position, layer) = self.check_step(binding, residual, txn)?;
        let mixed = Self::checked_final_mix(binding, residual, txn, cache)?;

        #[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
        if super::super::super::oracle_capture::enabled() {
            super::super::super::oracle_capture::stage_f32(-1, "final_head_mixed", &mixed)?;
        }
        let logits = self.head_logits(identity, (token, position), &mixed, txn)?;
        if matches!(&logits.values, LogitValues::Compact(_)) {
            self.finish_compact_step(binding, ResidualAtLayer { residual, layer }, txn, &logits)?;
        }
        Ok(logits)
    }

    /// The step transaction, stage and residual all describe the same final-layer step: (token, position, layer).
    fn check_step(
        &self,
        binding: &ModelBinding,
        residual: &InjectedResidual,
        txn: &mut QwenStepTxn,
    ) -> Result<(TokenId, Position, LayerId)> {
        let identity = binding.identity();
        txn.validate_binding(&identity)?;
        if !self.binding.matches(&identity) {
            return Err(Error::IdentityMismatch);
        }
        self.require_context(txn.cuda_context()?)?;

        let token = txn.token();
        let position = txn.position();
        let final_layer = binding.layer_count().checked_sub(1).ok_or(Error::InvalidLayer)?;
        let layer = LayerId::new(u64::from(final_layer), Dimension::new(u64::from(binding.layer_count()))?)?;
        residual.identity().validate(token, position, layer)?;
        txn.validate_input(token, position)?;
        Ok((token, position, layer))
    }

    fn checked_final_mix(
        binding: &ModelBinding,
        residual: &InjectedResidual,
        txn: &mut QwenStepTxn,
        cache: Option<&super::super::super::dense_weight_cache::DenseWeightCache<'_>>,
    ) -> Result<Box<[f32]>> {
        // STRA-162 owns this complete final output_hc computation. This is the
        // sole call; output.rs never duplicates or reorders its GR arithmetic.
        let mixed = GrStage::final_mix(binding, residual, txn, cache)?;
        if mixed.len() != EMBEDDING {
            return Err(Error::InvalidDimension);
        }
        if mixed.iter().any(|value| !value.is_finite()) {
            return Err(Error::NonFinite);
        }
        Ok(mixed)
    }

    /// A request sampler needs the complete vector, never the compact device argmax.
    fn head_logits(
        &self,
        identity: BindingIdentity,
        (token, position): (TokenId, Position),
        mixed: &[f32],
        txn: &mut QwenStepTxn,
    ) -> Result<FiniteLogits> {
        let sampled = self.sampler_wants(position)?;
        let row = LogitsRow { binding: identity, token, position };
        let logits = self.project_mixed(row, mixed, txn.cuda_context()?, sampled)?;
        if sampled { self.sample_complete(logits) } else { Ok(logits) }
    }
    /// The compact argmax is only accepted when the step is still the one it was computed for.
    fn finish_compact_step(
        &self,
        binding: &ModelBinding,
        final_residual: ResidualAtLayer<'_>,
        txn: &mut QwenStepTxn,
        logits: &FiniteLogits,
    ) -> Result<()> {
        let ResidualAtLayer { residual, layer } = final_residual;
        let (token, position) = (txn.token(), txn.position());
        let current = binding.identity();
        txn.validate_binding(&current)?;
        txn.validate_input(token, position)?;
        residual.identity().validate(token, position, layer)?;
        let context = txn.cuda_context()?;
        self.require_context(context)?;
        if context.is_poisoned() {
            return Err(Error::CudaExecution);
        }
        logits.validate_for(&current, token, position)?;
        self.record_compact_completion()
    }

    fn require_context(&self, context: &Context<'_>) -> Result<()> {
        if !std::ptr::eq(self.context, context) {
            return Err(Error::IdentityMismatch);
        }
        Ok(())
    }

    pub(in super::super::super) fn mtp_greedy(
        &self,
        binding: &ModelBinding,
        mixed: &super::super::super::mtp::MtpFinalMixed,
        session: &super::super::super::session::QwenSession<'_>,
    ) -> Result<TokenId> {
        mixed.frame().validate(binding, session)?;
        let identity = binding.identity();
        let context = session.mtp_context()?;
        if !self.binding.matches(&identity) || !std::ptr::eq(self.context, context) {
            return Err(Error::IdentityMismatch);
        }
        // Sampling under MTP needs the coupled-draft machinery; it is not wired.
        if self.sampler_wants(mixed.frame().position())? {
            return Err(Error::Unsupported(Stage::Output));
        }
        let row = LogitsRow { binding: identity, token: mixed.frame().token(), position: mixed.frame().position() };
        let logits = self.project_mixed(row, mixed.values(), context, false)?;
        if matches!(&logits.values, LogitValues::Compact(_)) {
            self.finish_compact_mtp(binding, mixed, session, &logits)?;
        }
        greedy(logits)
    }

    fn finish_compact_mtp(
        &self,
        binding: &ModelBinding,
        mixed: &super::super::super::mtp::MtpFinalMixed,
        session: &super::super::super::session::QwenSession<'_>,
        logits: &FiniteLogits,
    ) -> Result<()> {
        mixed.frame().validate(binding, session)?;
        let current = session.mtp_context()?;
        self.require_context(current)?;
        if current.is_poisoned() {
            return Err(Error::CudaExecution);
        }
        logits.validate_for(&binding.identity(), mixed.frame().token(), mixed.frame().position())?;
        self.record_compact_completion()
    }

    /// Arm the per-request sampler for the plain decode path. One request at a time.
    pub(crate) fn arm_sampler(&self, sampler: super::super::super::step_sampler::StepSampler) -> Result<()> {
        let mut slot = self.sampler.try_borrow_mut().map_err(|_| Error::IdentityMismatch)?;
        if slot.is_some() {
            return Err(Error::IdentityMismatch);
        }
        *slot = Some(sampler);
        Ok(())
    }

    /// Disarm at request end, whatever its outcome. Never fails.
    pub(crate) fn disarm_sampler(&self) {
        if let Ok(mut slot) = self.sampler.try_borrow_mut() {
            *slot = None;
        }
    }
}
