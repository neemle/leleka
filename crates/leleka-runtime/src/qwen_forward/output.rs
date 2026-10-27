//! Fixed Q6_K output head and deterministic greedy selection.
#![allow(dead_code)]

use super::contract::{Dimension, Error, FiniteF32, LayerId, Position, Result, Stage, TokenId};
use super::gr::{GrStage, InjectedResidual};
use super::session::QwenStepTxn;
use crate::model_binding::qwen4exp_input::{
    BindingIdentity, ModelBinding, OutputBindingError, OutputWeights,
};
use leleka_cuda_driver::{
    Context, DeviceBuffer, HeadGreedySelection, HeadGreedyWorkspace, Q6KProjectionShape,
    HEAD_GREEDY_WORKSPACE_BYTES,
};

const VOCABULARY: usize = 248_320;
const EMBEDDING: usize = 2_560;
const OUTPUT_WEIGHT_BYTES: usize = 521_472_000;
const ACTIVATION_BYTES: usize = EMBEDDING * 4;
const LOGIT_BYTES: usize = VOCABULARY * 4;
const Q8_SCRATCH_BYTES: usize = (EMBEDDING / 32) * 36;
const Q8_STATUS_BYTES: usize = 4;
const OUTPUT_STAGE_BUDGET: usize =
    OUTPUT_WEIGHT_BYTES + ACTIVATION_BYTES + LOGIT_BYTES + Q8_SCRATCH_BYTES + Q8_STATUS_BYTES;

/// A loaded, binding-specific output head. The large weight matrix remains
/// resident on its Context across token steps; each call owns only its
/// activation, candidate logits and fixed Q6 quantizer scratch.
pub(crate) struct OutputStage<'context, 'driver> {
    context: &'context Context<'driver>,
    binding: BindingIdentity,
    weights: DeviceBuffer<'context>,
    compact: std::cell::RefCell<Option<HeadGreedyWorkspace<'context>>>,
    // Armed by the backend for one non-greedy request only; see step_sampler.rs.
    sampler: std::cell::RefCell<Option<super::step_sampler::StepSampler>>,
    #[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    compact_completions: std::cell::Cell<u64>,
    #[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    reset_replay_record: std::cell::Cell<bool>,
    #[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    reset_replay_logits: std::cell::RefCell<Option<Box<[u32]>>>,
}

/// No partially written logits are exposed. The complete vocabulary has
/// passed finite checks; full values or the genuine selected result belong to
/// this token step.
pub(super) struct FiniteLogits {
    binding: BindingIdentity,
    token: TokenId,
    position: Position,
    values: LogitValues,
}

/// Authentic selected head result for one real pending final row. The private
/// constructor below consumes a completed vocabulary witness; callers cannot
/// substitute an arbitrary token as the MTP shifted final input.
#[cfg(all(any(target_os="linux",target_os="windows"),target_arch="x86_64"))]
pub(in crate::qwen_forward) struct OriginalPromptSample {
    binding:BindingIdentity,
    phase:std::rc::Rc<super::session::original_prompt::OriginalPromptPhase>,
    token:TokenId,position:Position,next:TokenId,
    conditioning:bool,
}
#[cfg(all(any(target_os="linux",target_os="windows"),target_arch="x86_64"))]
impl OriginalPromptSample {
    pub(in crate::qwen_forward) fn greedy(binding:&ModelBinding,completed:&super::prompt_device_rows::PromptDeviceFinal,
        txn:&super::session::original_prompt::OriginalPromptTxn<'_, '_>,logits:FiniteLogits)->Result<Self>{
        txn.validate_final(completed)?;
        logits.validate_for(&binding.identity(),completed.token(),completed.position())?;
        let next=greedy(logits)?;
        txn.validate_final(completed)?;
        if txn.known_prompt_next()?.is_some(){return Err(Error::IdentityMismatch);}
        Ok(Self{binding:binding.identity(),phase:txn.phase(),token:completed.token(),position:completed.position(),next,conditioning:false})
    }
    pub(in crate::qwen_forward) fn conditioning(binding:&ModelBinding,completed:&super::prompt_device_rows::PromptDeviceFinal,
        txn:&super::session::original_prompt::OriginalPromptTxn<'_, '_>)->Result<Self>{
        txn.validate_final(completed)?;
        let next=txn.known_prompt_next()?.ok_or(Error::IdentityMismatch)?;
        completed.validate_conditioning(next)?;
        Ok(Self{binding:binding.identity(),phase:txn.phase(),token:completed.token(),position:completed.position(),next,conditioning:true})
    }
    pub(in crate::qwen_forward) fn validate(&self,binding:&ModelBinding,completed:&super::prompt_device_rows::PromptDeviceFinal,
        txn:&super::session::original_prompt::OriginalPromptTxn<'_, '_>)->Result<()> {
        txn.validate_final(completed)?;
        if !self.binding.matches(&binding.identity())||!self.phase.same(&txn.phase())
            ||self.token!=completed.token()||self.position!=completed.position(){return Err(Error::IdentityMismatch);}
        if self.conditioning {if txn.known_prompt_next()!=Ok(Some(self.next)){return Err(Error::IdentityMismatch);}completed.validate_conditioning(self.next)?;}
        else if txn.known_prompt_next()?.is_some(){return Err(Error::IdentityMismatch);}
        Ok(())
    }
    pub(in crate::qwen_forward) fn next(&self)->TokenId{self.next}
    pub(in crate::qwen_forward) fn emitted(&self)->Option<TokenId>{if self.conditioning{None}else{Some(self.next)}}
}

// Both alternatives are completed provider products. Compact never stands in
// for an empty vector: it owns the driver's genuine full-vocabulary witness.
enum LogitValues {
    Full(Box<[FiniteF32]>),
    Compact(HeadGreedySelection),
    // The token already drawn from the complete vector by the armed request sampler.
    Selected(TokenId),
}

impl FiniteLogits {
    /// Confirm that this opaque, completed result belongs to the exact
    /// bound token step before the session accepts it as a completed forward.
    pub(super) fn validate_for(
        &self,
        binding: &BindingIdentity,
        token: TokenId,
        position: Position,
    ) -> Result<()> {
        if !self.binding.matches(binding) || self.token != token || self.position != position {
            return Err(Error::IdentityMismatch);
        }
        match &self.values {
            LogitValues::Full(values) if values.len() != VOCABULARY => {
                return Err(Error::InvalidDimension);
            }
            LogitValues::Compact(selection) => {
                selected_token(selection)?;
            }
            LogitValues::Full(_) | LogitValues::Selected(_) => {}
        }
        Ok(())
    }
}

impl<'context, 'driver> OutputStage<'context, 'driver> {
    #[cfg(all(any(target_os="linux",target_os="windows"),target_arch="x86_64"))]
    pub(in crate::qwen_forward) fn logits_original_prompt(
        &self,binding:&ModelBinding,completed:&super::prompt_device_rows::PromptDeviceFinal,
        txn:&super::session::original_prompt::OriginalPromptTxn<'_, '_>,
        cache:&super::dense_weight_cache::DenseWeightCache<'_>,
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

    pub(super) fn logits(
        &self,
        binding: &ModelBinding,
        residual: &InjectedResidual,
        txn: &mut QwenStepTxn,
    ) -> Result<FiniteLogits> {
        self.logits_cached(binding, residual, txn, None)
    }

    pub(super) fn logits_cached(
        &self,
        binding: &ModelBinding,
        residual: &InjectedResidual,
        txn: &mut QwenStepTxn,
        cache: Option<&super::dense_weight_cache::DenseWeightCache<'_>>,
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
        if super::oracle_capture::enabled() {
            super::oracle_capture::stage_f32(-1, "final_head_mixed", &mixed)?;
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

    pub(super) fn mtp_greedy(
        &self,
        binding: &ModelBinding,
        mixed: &super::mtp::MtpFinalMixed,
        session: &super::session::QwenSession<'_>,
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
    pub(crate) fn arm_sampler(&self, sampler: super::step_sampler::StepSampler) -> Result<()> {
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

    fn sampler_wants(&self, position: Position) -> Result<bool> {
        Ok(self
            .sampler
            .try_borrow()
            .map_err(|_| Error::IdentityMismatch)?
            .as_ref()
            .is_some_and(|s| s.wants(position.get())))
    }

    /// Replace a complete finite vector by the token the armed sampler draws from it.
    fn sample_complete(&self, logits: FiniteLogits) -> Result<FiniteLogits> {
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

    fn project_mixed(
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
    fn record_compact_completion(&self) -> Result<()> {
        #[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
        self.compact_completions.set(
            self.compact_completions
                .get()
                .checked_add(1)
                .ok_or(Error::Overflow)?,
        );
        Ok(())
    }

    fn full_head_observer_active(&self) -> bool {
        #[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
        {
            self.reset_replay_record.get()
                || super::oracle_capture::enabled()
                || super::mtp_decode::batch_gpu::collecting()
        }
        #[cfg(not(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64")))]
        {
            false
        }
    }

    fn project_mixed_compact(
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

// The real ignored reset test opts in explicitly. Other test callers retain
// no extra values; production builds have neither this storage nor a reader.
#[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
impl OutputStage<'_, '_> {
    // Prefix diagnostic drains a prior target observation before the next
    // actual target step. Existing executor reset/replay observers stay one-shot.
    pub(crate) fn test_prefix_begin_target(&self) -> Result<()> {
        if self.reset_replay_record.get() {
            self.reset_replay_logits
                .try_borrow_mut()
                .map_err(|_| Error::IdentityMismatch)?
                .take();
        }
        Ok(())
    }

    pub(crate) fn test_reset_replay_record(&self, enabled: bool) -> Result<()> {
        if self
            .reset_replay_logits
            .try_borrow()
            .map_err(|_| Error::IdentityMismatch)?
            .is_some()
        {
            return Err(Error::IdentityMismatch);
        }
        self.reset_replay_record.set(enabled);
        Ok(())
    }

    pub(super) fn test_reset_replay_capture(&self, logits: &FiniteLogits) -> Result<()> {
        let values = match &logits.values {
            LogitValues::Full(values) => values,
            LogitValues::Selected(_) => return Err(Error::IdentityMismatch),
            LogitValues::Compact(_) => {
                return if self.full_head_observer_active() {
                    Err(Error::IdentityMismatch)
                } else {
                    Ok(())
                };
            }
        };
        // Separate bounded observer; the old single-slot observer stays exact.
        crate::qwen_forward::mtp_decode::batch_gpu::collect_head(
            logits.token,
            logits.position,
            values.iter().map(|v| v.get().to_bits()),
        )?;
        if !self.reset_replay_record.get() {
            return Ok(());
        }
        if !self.binding.matches(&logits.binding) || values.len() != VOCABULARY {
            return Err(Error::IdentityMismatch);
        }
        let mut destination = self
            .reset_replay_logits
            .try_borrow_mut()
            .map_err(|_| Error::IdentityMismatch)?;
        if destination.is_some() {
            return Err(Error::IdentityMismatch);
        }
        let mut words = Vec::new();
        words
            .try_reserve_exact(VOCABULARY)
            .map_err(|_| Error::InputAllocation)?;
        words.extend(values.iter().map(|v| v.get().to_bits()));
        *destination = Some(words.into_boxed_slice());
        Ok(())
    }

    pub(crate) fn test_compact_completions(&self) -> u64 {
        self.compact_completions.get()
    }

    // The test calls this only after the full forward returned successful
    // commit; a failed candidate is never accepted as a replay observation.
    pub(crate) fn test_reset_replay_take_logits(&self) -> Result<Box<[u32]>> {
        self.reset_replay_logits
            .try_borrow_mut()
            .map_err(|_| Error::IdentityMismatch)?
            .take()
            .ok_or(Error::IdentityMismatch)
    }
}

pub(super) fn greedy(logits: FiniteLogits) -> Result<TokenId> {
    let values = match logits.values {
        LogitValues::Full(values) => values,
        LogitValues::Compact(selection) => return selected_token(&selection),
        LogitValues::Selected(token) => return Ok(token),
    };
    if values.len() != VOCABULARY || values.is_empty() {
        return Err(Error::InvalidDimension);
    }
    let mut best_index = 0_usize;
    let mut best_value = values[0].get();
    if !best_value.is_finite() {
        return Err(Error::NonFinite);
    }
    for (index, value) in values.iter().enumerate().skip(1) {
        let value = value.get();
        if !value.is_finite() {
            return Err(Error::NonFinite);
        }
        if value > best_value {
            best_index = index;
            best_value = value;
        }
    }
    let vocabulary = Dimension::new(VOCABULARY as u64)?;
    TokenId::new(best_index as u64, vocabulary)
}

fn selected_token(selection: &HeadGreedySelection) -> Result<TokenId> {
    let vocabulary = Dimension::new(VOCABULARY as u64)?;
    TokenId::new(u64::from(selection.vocabulary_index()), vocabulary)
}

fn validate_weight_owner(weights: &OutputWeights, binding: &BindingIdentity) -> Result<()> {
    if !weights.matches(binding) {
        return Err(Error::IdentityMismatch);
    }
    if weights.kind() != 14 {
        return Err(Error::Unsupported(Stage::Binding));
    }
    if weights.rows() != VOCABULARY
        || weights.columns() != EMBEDDING
        || weights.bytes().len() != OUTPUT_WEIGHT_BYTES
    {
        return Err(Error::InvalidDimension);
    }
    Ok(())
}

fn encode_activation(values: &[f32]) -> Result<Box<[u8]>> {
    if values.len() != EMBEDDING {
        return Err(Error::InvalidDimension);
    }
    let mut bytes = Vec::new();
    bytes
        .try_reserve_exact(ACTIVATION_BYTES)
        .map_err(|_| Error::InputAllocation)?;
    for value in values {
        if !value.is_finite() {
            return Err(Error::NonFinite);
        }
        bytes.extend_from_slice(&value.to_le_bytes());
    }
    if bytes.len() != ACTIVATION_BYTES {
        return Err(Error::InvalidDimension);
    }
    Ok(bytes.into_boxed_slice())
}

fn decode_logits(bytes: &[u8]) -> Result<Vec<FiniteF32>> {
    if bytes.len() != LOGIT_BYTES {
        return Err(Error::InvalidDimension);
    }
    let (words, remainder) = bytes.as_chunks::<4>();
    if !remainder.is_empty() || words.len() != VOCABULARY {
        return Err(Error::InvalidDimension);
    }
    let mut values = Vec::new();
    values
        .try_reserve_exact(VOCABULARY)
        .map_err(|_| Error::InputAllocation)?;
    for word in words {
        let value = f32::from_bits(u32::from_le_bytes(*word));
        values.push(FiniteF32::new(value)?);
    }
    Ok(values)
}

fn binding_error(error: OutputBindingError) -> Error {
    match error {
        OutputBindingError::NonFinite => Error::NonFinite,
        OutputBindingError::Allocation => Error::InputAllocation,
        OutputBindingError::Read | OutputBindingError::Busy => Error::InputRead,
        OutputBindingError::Range => Error::InvalidDimension,
        OutputBindingError::Geometry | OutputBindingError::Metadata => Error::InvalidDimension,
        OutputBindingError::UnsupportedKind => Error::Unsupported(Stage::Binding),
    }
}

fn driver_error(error: leleka_cuda_driver::Error) -> Error {if crate::bringup_trace_enabled()||std::env::var_os("LELEKA_TRACE_DRIVER_ERRORS").is_some(){eprintln!("driver error: {error:?}");}
    use leleka_cuda_driver::Error as DriverError;

    match error {
        DriverError::UnsupportedQwenOperation => Error::Unsupported(Stage::Output),
        DriverError::HostAllocation | DriverError::BudgetExceeded => Error::InputAllocation,
        DriverError::InvalidQwenShape
        | DriverError::InvalidQ6KProjectionShape
        | DriverError::InvalidQ8Activation
        | DriverError::InvalidSize
        | DriverError::ShapeMismatch { .. } => Error::InvalidDimension,
        DriverError::ContextMismatch | DriverError::UnexpectedContext => Error::IdentityMismatch,
        _ => Error::CudaExecution,
    }
}

fn combine<T>(primary: Result<T>, cleanup: Result<()>) -> Result<T> {
    match (primary, cleanup) {
        (Ok(value), Ok(())) => Ok(value),
        (Err(error), Ok(())) | (Ok(_), Err(error)) => Err(error),
        // Cleanup failure may mean the device context is poisoned. Preserve
        // that static refusal so the owning session cannot commit/reuse it.
        (Err(_), Err(cleanup_error)) => Err(cleanup_error),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn finite_values(fill: f32) -> Vec<FiniteF32> {
        vec![FiniteF32::new(fill).expect("finite fixture"); VOCABULARY]
    }

    fn logits(values: Vec<FiniteF32>) -> FiniteLogits {
        let vocabulary = Dimension::new(VOCABULARY as u64).expect("fixed vocabulary");
        FiniteLogits {
            binding: BindingIdentity::test_identity(),
            token: TokenId::new(7, vocabulary).expect("bounded token"),
            position: Position::new(0, vocabulary).expect("bounded position"),
            values: LogitValues::Full(values.into_boxed_slice()),
        }
    }

    #[test]
    fn output_weights_refuse_cross_binding_before_invalid_extent() {
        let owner = BindingIdentity::test_identity();
        let weights = OutputWeights::test_empty(owner.clone());
        assert_eq!(
            validate_weight_owner(&weights, &owner),
            Err(Error::InvalidDimension)
        );
        assert_eq!(
            validate_weight_owner(&weights, &BindingIdentity::test_identity()),
            Err(Error::IdentityMismatch)
        );
        assert!(weights.bytes().is_empty());
        assert!(weights.matches(&owner));
    }

    #[test]
    fn greedy_ties_choose_the_lowest_vocabulary_id() {
        let mut values = finite_values(0.0);
        values[3] = FiniteF32::new(9.0).expect("finite max");
        values[VOCABULARY - 1] = FiniteF32::new(9.0).expect("finite tie");
        assert_eq!(greedy(logits(values)).map(TokenId::get), Ok(3));
    }

    #[test]
    fn greedy_selects_a_strictly_greater_late_logit() {
        let mut values = finite_values(0.0);
        values[VOCABULARY - 1] = FiniteF32::new(1.0).expect("finite max");
        assert_eq!(
            greedy(logits(values)).map(TokenId::get),
            Ok((VOCABULARY - 1) as u32)
        );
    }

    #[test]
    fn greedy_refuses_an_incomplete_vector() {
        let values = finite_values(0.0);
        let mut incomplete = logits(values);
        if let LogitValues::Full(values) = &mut incomplete.values {
            *values = values[..VOCABULARY - 1].into();
        }
        assert_eq!(greedy(incomplete), Err(Error::InvalidDimension));
    }

    #[test]
    fn decoding_requires_the_full_finite_vocabulary_before_publication() {
        let mut bytes = vec![0; LOGIT_BYTES];
        assert_eq!(
            decode_logits(&bytes).map(|values| values.len()),
            Ok(VOCABULARY)
        );

        bytes.truncate(LOGIT_BYTES - 1);
        assert_eq!(decode_logits(&bytes), Err(Error::InvalidDimension));

        bytes.resize(LOGIT_BYTES, 0);
        bytes[(VOCABULARY - 1) * 4..VOCABULARY * 4]
            .copy_from_slice(&f32::INFINITY.to_bits().to_le_bytes());
        assert_eq!(decode_logits(&bytes), Err(Error::NonFinite));
    }

    #[test]
    fn cleanup_failure_takes_precedence_over_a_host_validation_error() {
        assert_eq!(
            combine::<()>(Err(Error::NonFinite), Err(Error::CudaExecution)),
            Err(Error::CudaExecution)
        );
        assert_eq!(
            combine::<()>(Err(Error::NonFinite), Ok(())),
            Err(Error::NonFinite)
        );
    }
}
