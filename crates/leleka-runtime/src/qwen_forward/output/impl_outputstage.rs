//! Moved out of the parent module by STRA-338: impl OutputStage.

#[allow(unused_imports)]
use super::*;


impl<'context, 'driver> OutputStage<'context, 'driver> {
    #[cfg(all(any(target_os="linux",target_os="windows"),target_arch="x86_64"))]
    pub(in crate::qwen_forward) fn logits_original_prompt(
        &self,binding:&ModelBinding,completed:&super::super::prompt_device_rows::PromptDeviceFinal,
        txn:&super::super::session::original_prompt::OriginalPromptTxn<'_, '_>,
        cache:&super::super::dense_weight_cache::DenseWeightCache<'_>,
    )->Result<FiniteLogits>{
        txn.validate_final(completed)?;
        let context=txn.context()?;
        if !self.binding.matches(&binding.identity())||!std::ptr::eq(self.context,context){return Err(Error::IdentityMismatch)}
        let mixed=GrStage::final_mix_original_prompt(binding,completed,txn,cache)?;
        if mixed.len()!=EMBEDDING||mixed.iter().any(|value|!value.is_finite()){return Err(Error::NonFinite)}
        if self.sampler_wants(completed.position())? {return Err(Error::Unsupported(Stage::Output));}
        let logits=self.project_mixed(binding.identity(),completed.token(),completed.position(),&mixed,context,false)?;
        txn.validate_final(completed)?;logits.validate_for(&binding.identity(),completed.token(),completed.position())?;
        if matches!(&logits.values,LogitValues::Compact(_)){self.record_compact_completion()?;}
        Ok(logits)
    }
    /// Validate and upload the one fixed output tensor once for this context.
    /// The caller retains this stage for subsequent tokens; no per-token head
    /// re-read or matrix transfer occurs.
    pub(crate) fn load(
        binding: &ModelBinding,
        context: &'context Context<'driver>,
    ) -> Result<Self> {
        let required = context
            .allocated_bytes()
            .checked_add(OUTPUT_STAGE_BUDGET)
            .ok_or(Error::Overflow)?;
        if required > context.budget_bytes() {
            return Err(Error::InputAllocation);
        }

        let weights = binding.output_weights().map_err(binding_error)?;
        validate_weight_owner(&weights, &binding.identity())?;
        let mut device_weights = context
            .allocate(OUTPUT_WEIGHT_BYTES)
            .map_err(driver_error)?;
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
    pub(crate) fn load_compact(
        binding: &ModelBinding,
        context: &'context Context<'driver>,
    ) -> Result<Self> {
        let required = context
            .allocated_bytes()
            .checked_add(OUTPUT_STAGE_BUDGET)
            .and_then(|bytes| bytes.checked_add(HEAD_GREEDY_WORKSPACE_BYTES))
            .ok_or(Error::Overflow)?;
        let physical = HEAD_GREEDY_WORKSPACE_BYTES
            .checked_add(128 * 1024 * 1024)
            .ok_or(Error::Overflow)?;
        if required > context.budget_bytes() {
            return Err(Error::InputAllocation);
        }
        let (free, _) = context.memory_info().map_err(driver_error)?;
        if free < physical {
            return Err(Error::InputAllocation);
        }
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

    pub(in super::super) fn logits(
        &self,
        binding: &ModelBinding,
        residual: &InjectedResidual,
        txn: &mut QwenStepTxn,
    ) -> Result<FiniteLogits> {
        self.logits_cached(binding, residual, txn, None)
    }

    pub(in super::super) fn logits_cached(
        &self,
        binding: &ModelBinding,
        residual: &InjectedResidual,
        txn: &mut QwenStepTxn,
        cache: Option<&super::super::dense_weight_cache::DenseWeightCache<'_>>,
    ) -> Result<FiniteLogits> {
        let identity = binding.identity();
        txn.validate_binding(&identity)?;
        if !self.binding.matches(&identity) {
            return Err(Error::IdentityMismatch);
        }
        {
            let context = txn.cuda_context()?;
            if !std::ptr::eq(self.context, context) {
                return Err(Error::IdentityMismatch);
            }
        }

        let token = txn.token();
        let position = txn.position();
        let final_layer = binding
            .layer_count()
            .checked_sub(1)
            .ok_or(Error::InvalidLayer)?;
        let layer = LayerId::new(
            u64::from(final_layer),
            Dimension::new(u64::from(binding.layer_count()))?,
        )?;
        residual.identity().validate(token, position, layer)?;
        txn.validate_input(token, position)?;

        // STRA-162 owns this complete final output_hc computation. This is the
        // sole call; output.rs never duplicates or reorders its GR arithmetic.
        let mixed = GrStage::final_mix(binding, residual, txn, cache)?;
        if mixed.len() != EMBEDDING {
            return Err(Error::InvalidDimension);
        }
        if mixed.iter().any(|value| !value.is_finite()) {
            return Err(Error::NonFinite);
        }

        #[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
        if super::super::oracle_capture::enabled() {
            super::super::oracle_capture::stage_f32(-1, "final_head_mixed", &mixed)?;
        }
        // A request sampler needs the complete vector, never the compact device argmax.
        let sampled = self.sampler_wants(position)?;
        let mut logits = self.project_mixed(
            identity,
            token,
            position,
            &mixed,
            txn.cuda_context()?,
            sampled,
        )?;
        if sampled {
            logits = self.sample_complete(logits)?;
        }
        if matches!(&logits.values, LogitValues::Compact(_)) {
            let current = binding.identity();
            txn.validate_binding(&current)?;
            txn.validate_input(token, position)?;
            residual.identity().validate(token, position, layer)?;
            let context = txn.cuda_context()?;
            if !std::ptr::eq(self.context, context) {
                return Err(Error::IdentityMismatch);
            }
            if context.is_poisoned() {
                return Err(Error::CudaExecution);
            }
            logits.validate_for(&current, token, position)?;
            self.record_compact_completion()?;
        }
        Ok(logits)
    }

    pub(in super::super) fn mtp_greedy(
        &self,
        binding: &ModelBinding,
        mixed: &super::super::mtp::MtpFinalMixed,
        session: &super::super::session::QwenSession<'_>,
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
        let logits = self.project_mixed(
            identity,
            mixed.frame().token(),
            mixed.frame().position(),
            mixed.values(),
            context,
            false,
        )?;
        if matches!(&logits.values, LogitValues::Compact(_)) {
            mixed.frame().validate(binding, session)?;
            let current = session.mtp_context()?;
            if !std::ptr::eq(self.context, current) {
                return Err(Error::IdentityMismatch);
            }
            if current.is_poisoned() {
                return Err(Error::CudaExecution);
            }
            logits.validate_for(
                &binding.identity(),
                mixed.frame().token(),
                mixed.frame().position(),
            )?;
            self.record_compact_completion()?;
        }
        greedy(logits)
    }

    /// Arm the per-request sampler for the plain decode path. One request at a time.
    pub(crate) fn arm_sampler(&self, sampler: super::super::step_sampler::StepSampler) -> Result<()> {
        let mut slot = self
            .sampler
            .try_borrow_mut()
            .map_err(|_| Error::IdentityMismatch)?;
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

    pub(super) fn sampler_wants(&self, position: Position) -> Result<bool> {
        Ok(self
            .sampler
            .try_borrow()
            .map_err(|_| Error::IdentityMismatch)?
            .as_ref()
            .is_some_and(|s| s.wants(position.get())))
    }

    /// Replace a complete finite vector by the token the armed sampler draws from it.
    pub(super) fn sample_complete(&self, logits: FiniteLogits) -> Result<FiniteLogits> {
        let LogitValues::Full(values) = &logits.values else {
            return Err(Error::IdentityMismatch);
        };
        let floats: Vec<f32> = values.iter().map(|v| v.get()).collect();
        let token = self
            .sampler
            .try_borrow_mut()
            .map_err(|_| Error::IdentityMismatch)?
            .as_mut()
            .ok_or(Error::IdentityMismatch)?
            .pick(&floats, logits.position.get())?;
        let token = TokenId::new(u64::from(token), Dimension::new(VOCABULARY as u64)?)?;
        Ok(FiniteLogits {
            values: LogitValues::Selected(token),
            ..logits
        })
    }

    pub(super) fn project_mixed(
        &self,
        identity: BindingIdentity,
        token: TokenId,
        position: Position,
        mixed: &[f32],
        context: &Context<'_>,
        force_full: bool,
    ) -> Result<FiniteLogits> {
        #[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
        let _owner_wall_scope = crate::qwen_forward::owner_wall_profile::Scope::begin(
            crate::qwen_forward::owner_wall_profile::Stage::Head,
        );
        if self
            .compact
            .try_borrow()
            .map_err(|_| Error::IdentityMismatch)?
            .is_some()
            && !force_full
            && !self.full_head_observer_active()
        {
            return self.project_mixed_compact(identity, token, position, mixed, context);
        }
        if !self.binding.matches(&identity) || !std::ptr::eq(self.context, context) {
            return Err(Error::IdentityMismatch);
        }
        if mixed.len() != EMBEDDING {
            return Err(Error::InvalidDimension);
        }
        if mixed.iter().any(|v| !v.is_finite()) {
            return Err(Error::NonFinite);
        }
        let required = context
            .allocated_bytes()
            .checked_add(OUTPUT_STAGE_BUDGET - OUTPUT_WEIGHT_BYTES)
            .ok_or(Error::Overflow)?;
        if required > context.budget_bytes() {
            return Err(Error::InputAllocation);
        }
        // This limit was preflighted at load() as the persistent head plus all
        // transient buffers and the Q6 driver's fixed scratch/status bytes.
        let activation_bytes = encode_activation(mixed)?;
        let mut activation = context.allocate(ACTIVATION_BYTES).map_err(driver_error)?;
        if let Err(error) = activation.copy_from(&activation_bytes) {
            let primary = driver_error(error);
            return combine(Err(primary), activation.release().map_err(driver_error));
        }

        let mut candidate = match context.allocate(LOGIT_BYTES) {
            Ok(buffer) => buffer,
            Err(error) => {
                let primary = driver_error(error);
                return combine(Err(primary), activation.release().map_err(driver_error));
            }
        };

        let projection = context.q6_k_q8_1(
            &self.weights,
            &activation,
            &mut candidate,
            Q6KProjectionShape {
                rows: VOCABULARY,
                columns: EMBEDDING,
            },
        );
        let mut result = projection.map_err(driver_error);
        let mut decoded_logits = None;
        if result.is_ok() {
            let mut bytes = Vec::new();
            if bytes.try_reserve_exact(LOGIT_BYTES).is_err() {
                result = Err(Error::InputAllocation);
            } else {
                bytes.resize(LOGIT_BYTES, 0);
                if let Err(error) = candidate.copy_to(&mut bytes) {
                    result = Err(driver_error(error));
                } else {
                    match decode_logits(&bytes) {
                        Ok(values) => decoded_logits = Some(values),
                        Err(error) => result = Err(error),
                    }
                }
            }
        }

        // Explicitly account for both short-lived buffers before publishing
        // the stage-owned candidate. Any teardown failure is a refusal.
        let candidate_release = candidate.release().map_err(driver_error);
        let activation_release = activation.release().map_err(driver_error);
        let result = combine(result, candidate_release);
        let result = combine(result, activation_release);
        result?;
        let raw_logits = decoded_logits.ok_or(Error::InvalidDimension)?;

        Ok(FiniteLogits {
            binding: identity,
            token,
            position,
            values: LogitValues::Full(raw_logits.into_boxed_slice()),
        })
    }

    // Called only after the producer's cleanup and the genuine target txn or
    // draft frame has been revalidated. An attempted selection is not counted.
    pub(super) fn record_compact_completion(&self) -> Result<()> {
        #[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
        self.compact_completions.set(
            self.compact_completions
                .get()
                .checked_add(1)
                .ok_or(Error::Overflow)?,
        );
        Ok(())
    }

    pub(super) fn full_head_observer_active(&self) -> bool {
        #[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
        {
            self.reset_replay_record.get()
                || super::super::oracle_capture::enabled()
                || super::super::mtp_decode::batch_gpu::collecting()
        }
        #[cfg(not(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64")))]
        {
            false
        }
    }

    pub(super) fn project_mixed_compact(
        &self,
        identity: BindingIdentity,
        token: TokenId,
        position: Position,
        mixed: &[f32],
        context: &Context<'_>,
    ) -> Result<FiniteLogits> {
        if !self.binding.matches(&identity) || !std::ptr::eq(self.context, context) {
            return Err(Error::IdentityMismatch);
        }
        if mixed.len() != EMBEDDING {
            return Err(Error::InvalidDimension);
        }
        if mixed.iter().any(|v| !v.is_finite()) {
            return Err(Error::NonFinite);
        }
        let required = context
            .allocated_bytes()
            .checked_add(OUTPUT_STAGE_BUDGET - OUTPUT_WEIGHT_BYTES)
            .ok_or(Error::Overflow)?;
        if required > context.budget_bytes() {
            return Err(Error::InputAllocation);
        }
        // This limit was preflighted at load() as the persistent head plus all
        // transient buffers and the Q6 driver's fixed scratch/status bytes.
        let activation_bytes = encode_activation(mixed)?;
        let mut activation = context.allocate(ACTIVATION_BYTES).map_err(driver_error)?;
        if let Err(error) = activation.copy_from(&activation_bytes) {
            let primary = driver_error(error);
            return combine(Err(primary), activation.release().map_err(driver_error));
        }

        let mut candidate = match context.allocate(LOGIT_BYTES) {
            Ok(buffer) => buffer,
            Err(error) => {
                let primary = driver_error(error);
                return combine(Err(primary), activation.release().map_err(driver_error));
            }
        };

        let projection = context.q6_k_q8_1(
            &self.weights,
            &activation,
            &mut candidate,
            Q6KProjectionShape {
                rows: VOCABULARY,
                columns: EMBEDDING,
            },
        );
        let mut selection = None;
        let mut result = projection.map_err(driver_error);
        if result.is_ok() {
            result = (|| {
                // The exclusive loan ends before either source buffer is
                // released. No immutable weight/cache callback is reentered.
                let mut owner = self
                    .compact
                    .try_borrow_mut()
                    .map_err(|_| Error::IdentityMismatch)?;
                let workspace = owner.as_mut().ok_or(Error::IdentityMismatch)?;
                if workspace.allocated_bytes() != HEAD_GREEDY_WORKSPACE_BYTES {
                    return Err(Error::InvalidDimension);
                }
                selection = workspace.select(&candidate).map_err(driver_error)?;
                if selection.is_none() {
                    return Err(Error::NonFinite);
                }
                Ok(())
            })();
        }
        let candidate_release = candidate.release().map_err(driver_error);
        let activation_release = activation.release().map_err(driver_error);
        let result = combine(result, candidate_release);
        let result = combine(result, activation_release);
        result?;
        if !self.binding.matches(&identity) || !std::ptr::eq(self.context, context) {
            return Err(Error::IdentityMismatch);
        }
        if context.is_poisoned() {
            return Err(Error::CudaExecution);
        }
        let selection = selection.ok_or(Error::NonFinite)?;
        selected_token(&selection)?;
        Ok(FiniteLogits {
            binding: identity,
            token,
            position,
            values: LogitValues::Compact(selection),
        })
    }
}
