//! OutputStage projection and sampling: uploads the mixed residual, projects it through the Q6_K head into a
//! candidate logit buffer, selects greedily on the device or reads the full vector, and applies the armed request
//! sampler. Short-lived buffers are accounted before the result is published; the first error stays primary.

use super::{
    ACTIVATION_BYTES, BindingIdentity, Context, DeviceBuffer, Dimension, EMBEDDING, Error, FiniteF32, FiniteLogits,
    HEAD_GREEDY_WORKSPACE_BYTES, HeadGreedySelection, LOGIT_BYTES, LogitValues, LogitsRow, OUTPUT_STAGE_BUDGET,
    OUTPUT_WEIGHT_BYTES, OutputStage, Position, Q6KProjectionShape, Result, TokenId, VOCABULARY, combine,
    decode_logits, driver_error, encode_activation, selected_token,
};

impl<'context, 'driver> OutputStage<'context, 'driver> {
    pub(in super::super) fn sampler_wants(&self, position: Position) -> Result<bool> {
        Ok(self
            .sampler
            .try_borrow()
            .map_err(|_| Error::IdentityMismatch)?
            .as_ref()
            .is_some_and(|s| s.wants(position.get())))
    }

    /// Replace a complete finite vector by the token the armed sampler draws from it.
    pub(in super::super) fn sample_complete(&self, logits: FiniteLogits) -> Result<FiniteLogits> {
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
        Ok(FiniteLogits { values: LogitValues::Selected(token), ..logits })
    }

    fn check_projection(&self, identity: &BindingIdentity, mixed: &[f32], context: &Context<'_>) -> Result<()> {
        if !self.binding.matches(identity) || !std::ptr::eq(self.context, context) {
            return Err(Error::IdentityMismatch);
        }
        if mixed.len() != EMBEDDING {
            return Err(Error::InvalidDimension);
        }
        if mixed.iter().any(|v| !v.is_finite()) {
            return Err(Error::NonFinite);
        }
        let required =
            context.allocated_bytes().checked_add(OUTPUT_STAGE_BUDGET - OUTPUT_WEIGHT_BYTES).ok_or(Error::Overflow)?;
        if required > context.budget_bytes() {
            return Err(Error::InputAllocation);
        }
        Ok(())
    }

    /// Upload the activation, project it through the Q6_K head into a candidate logit buffer and hand that to
    /// `consume`. Both short-lived buffers are explicitly accounted for before the result is published; any teardown
    /// failure is a refusal, and the first error stays primary.
    fn with_projected(
        &self,
        context: &Context<'_>,
        mixed: &[f32],
        consume: impl FnOnce(&DeviceBuffer<'_>) -> Result<()>,
    ) -> Result<()> {
        let activation = Self::upload_activation(context, mixed)?;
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
            Q6KProjectionShape { rows: VOCABULARY, columns: EMBEDDING },
        );
        let mut result = projection.map_err(driver_error);
        if result.is_ok() {
            result = consume(&candidate);
        }
        let candidate_release = candidate.release().map_err(driver_error);
        let activation_release = activation.release().map_err(driver_error);
        let result = combine(result, candidate_release);
        combine(result, activation_release)
    }

    fn upload_activation<'c>(context: &'c Context<'_>, mixed: &[f32]) -> Result<DeviceBuffer<'c>> {
        // This limit was preflighted at load() as the persistent head plus all
        // transient buffers and the Q6 driver's fixed scratch/status bytes.
        let activation_bytes = encode_activation(mixed)?;
        let mut activation = context.allocate(ACTIVATION_BYTES).map_err(driver_error)?;
        if let Err(error) = activation.copy_from(&activation_bytes) {
            let primary = driver_error(error);
            return combine(Err(primary), activation.release().map_err(driver_error));
        }
        Ok(activation)
    }

    fn read_logits(candidate: &DeviceBuffer<'_>) -> Result<Vec<FiniteF32>> {
        let mut bytes = Vec::new();
        bytes.try_reserve_exact(LOGIT_BYTES).map_err(|_| Error::InputAllocation)?;
        bytes.resize(LOGIT_BYTES, 0);
        candidate.copy_to(&mut bytes).map_err(driver_error)?;
        decode_logits(&bytes)
    }

    fn select_compact(&self, candidate: &DeviceBuffer<'_>) -> Result<HeadGreedySelection> {
        // The exclusive loan ends before either source buffer is
        // released. No immutable weight/cache callback is reentered.
        let mut owner = self.compact.try_borrow_mut().map_err(|_| Error::IdentityMismatch)?;
        let workspace = owner.as_mut().ok_or(Error::IdentityMismatch)?;
        if workspace.allocated_bytes() != HEAD_GREEDY_WORKSPACE_BYTES {
            return Err(Error::InvalidDimension);
        }
        workspace.select(candidate).map_err(driver_error)?.ok_or(Error::NonFinite)
    }

    fn wants_compact(&self, force_full: bool) -> Result<bool> {
        Ok(self.compact.try_borrow().map_err(|_| Error::IdentityMismatch)?.is_some()
            && !force_full
            && !self.full_head_observer_active())
    }

    pub(in super::super) fn project_mixed(
        &self,
        row: LogitsRow,
        mixed: &[f32],
        context: &Context<'_>,
        force_full: bool,
    ) -> Result<FiniteLogits> {
        #[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
        let _owner_wall_scope =
            crate::qwen_forward::owner_wall_profile::Scope::begin(crate::qwen_forward::owner_wall_profile::Stage::Head);
        if self.wants_compact(force_full)? {
            return self.project_mixed_compact(row, mixed, context);
        }
        let LogitsRow { binding: identity, token, position } = row;
        self.check_projection(&identity, mixed, context)?;
        let mut decoded_logits = None;
        self.with_projected(context, mixed, |candidate| {
            decoded_logits = Some(Self::read_logits(candidate)?);
            Ok(())
        })?;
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
    pub(in super::super) fn record_compact_completion(&self) -> Result<()> {
        #[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
        self.compact_completions.set(self.compact_completions.get().checked_add(1).ok_or(Error::Overflow)?);
        Ok(())
    }

    pub(in super::super) fn full_head_observer_active(&self) -> bool {
        #[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
        {
            self.reset_replay_record.get()
                || super::super::super::oracle_capture::enabled()
                || super::super::super::mtp_decode::batch_gpu::collecting()
        }
        #[cfg(not(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64")))]
        {
            false
        }
    }

    pub(in super::super) fn project_mixed_compact(
        &self,
        row: LogitsRow,
        mixed: &[f32],
        context: &Context<'_>,
    ) -> Result<FiniteLogits> {
        let LogitsRow { binding: identity, token, position } = row;
        self.check_projection(&identity, mixed, context)?;
        let mut selection = None;
        self.with_projected(context, mixed, |candidate| {
            selection = Some(self.select_compact(candidate)?);
            Ok(())
        })?;
        if !self.binding.matches(&identity) || !std::ptr::eq(self.context, context) {
            return Err(Error::IdentityMismatch);
        }
        if context.is_poisoned() {
            return Err(Error::CudaExecution);
        }
        let selection = selection.ok_or(Error::NonFinite)?;
        selected_token(&selection)?;
        Ok(FiniteLogits { binding: identity, token, position, values: LogitValues::Compact(selection) })
    }
}
