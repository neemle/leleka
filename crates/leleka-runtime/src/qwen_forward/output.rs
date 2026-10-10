//! Fixed Q6_K output head and deterministic greedy selection.
#![allow(dead_code)]

use super::contract::{Dimension, Error, FiniteF32, LayerId, Position, Result, Stage, TokenId};
use super::gr::{GrStage, InjectedResidual};
use super::session::QwenStepTxn;
use crate::model_binding::qwen4exp_input::{
    BindingIdentity, ModelBinding, OutputBindingError, OutputWeights,
};
use leleka_cuda_driver::{Context, DeviceBuffer, Q6KProjectionShape};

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
    #[cfg(all(test, target_os = "linux", target_arch = "x86_64"))]
    reset_replay_record: std::cell::Cell<bool>,
    #[cfg(all(test, target_os = "linux", target_arch = "x86_64"))]
    reset_replay_logits: std::cell::RefCell<Option<Box<[u32]>>>,
}

/// No partially written logits are exposed. Values have passed the complete
/// vocabulary-length and finite checks and are bound to this token step.
pub(super) struct FiniteLogits {
    binding: BindingIdentity,
    token: TokenId,
    position: Position,
    values: Box<[FiniteF32]>,
}

impl FiniteLogits {
    /// Confirm that this opaque, fully decoded result belongs to the exact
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
        if self.values.len() != VOCABULARY {
            return Err(Error::InvalidDimension);
        }
        Ok(())
    }
}

impl<'context, 'driver> OutputStage<'context, 'driver> {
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
            #[cfg(all(test, target_os = "linux", target_arch = "x86_64"))]
            reset_replay_record: std::cell::Cell::new(false),
            #[cfg(all(test, target_os = "linux", target_arch = "x86_64"))]
            reset_replay_logits: std::cell::RefCell::new(None),
        })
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

        self.project_mixed(identity, token, position, &mixed, txn.cuda_context()?)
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
        greedy(self.project_mixed(
            identity,
            mixed.frame().token(),
            mixed.frame().position(),
            mixed.values(),
            context,
        )?)
    }

    fn project_mixed(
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
            values: raw_logits.into_boxed_slice(),
        })
    }
}

// The real ignored reset test opts in explicitly. Other test callers retain
// no extra values; production builds have neither this storage nor a reader.
#[cfg(all(test, target_os = "linux", target_arch = "x86_64"))]
impl OutputStage<'_, '_> {
    pub(super) fn test_reset_replay_record(&self, enabled: bool) -> Result<()> {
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
        if !self.reset_replay_record.get() {
            return Ok(());
        }
        if !self.binding.matches(&logits.binding) || logits.values.len() != VOCABULARY {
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
        words.extend(logits.values.iter().map(|v| v.get().to_bits()));
        *destination = Some(words.into_boxed_slice());
        Ok(())
    }

    // The test calls this only after the full forward returned successful
    // commit; a failed candidate is never accepted as a replay observation.
    pub(super) fn test_reset_replay_take_logits(&self) -> Result<Box<[u32]>> {
        self.reset_replay_logits
            .try_borrow_mut()
            .map_err(|_| Error::IdentityMismatch)?
            .take()
            .ok_or(Error::IdentityMismatch)
    }
}

pub(super) fn greedy(logits: FiniteLogits) -> Result<TokenId> {
    if logits.values.len() != VOCABULARY || logits.values.is_empty() {
        return Err(Error::InvalidDimension);
    }
    let mut best_index = 0_usize;
    let mut best_value = logits.values[0].get();
    if !best_value.is_finite() {
        return Err(Error::NonFinite);
    }
    for (index, value) in logits.values.iter().enumerate().skip(1) {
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

fn driver_error(error: leleka_cuda_driver::Error) -> Error {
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
            values: values.into_boxed_slice(),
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
        incomplete.values = incomplete.values[..VOCABULARY - 1].into();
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
