//! Test-only replay hooks of OutputStage (record logits of a reset or prefix replay, count compact completions) and
//! the shared helpers of the stage: greedy pick, activation and logit encoding, weight-owner check and error mapping.

use super::{
    ACTIVATION_BYTES, BindingIdentity, Dimension, EMBEDDING, Error, FiniteF32, FiniteLogits, HeadGreedySelection,
    LOGIT_BYTES, LogitValues, OUTPUT_WEIGHT_BYTES, OutputBindingError, OutputWeights, Result, Stage, TokenId,
    VOCABULARY,
};
#[cfg(test)]
use super::OutputStage;

// The real ignored reset test opts in explicitly. Other test callers retain
// no extra values; production builds have neither this storage nor a reader.
#[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
impl OutputStage<'_, '_> {
    // Prefix diagnostic drains a prior target observation before the next
    // actual target step. Existing executor reset/replay observers stay one-shot.
    pub(crate) fn test_prefix_begin_target(&self) -> Result<()> {
        if self.reset_replay_record.get() {
            self.reset_replay_logits.try_borrow_mut().map_err(|_| Error::IdentityMismatch)?.take();
        }
        Ok(())
    }

    pub(crate) fn test_reset_replay_record(&self, enabled: bool) -> Result<()> {
        if self.reset_replay_logits.try_borrow().map_err(|_| Error::IdentityMismatch)?.is_some() {
            return Err(Error::IdentityMismatch);
        }
        self.reset_replay_record.set(enabled);
        Ok(())
    }

    pub(in super::super) fn test_reset_replay_capture(&self, logits: &FiniteLogits) -> Result<()> {
        let values = match &logits.values {
            LogitValues::Full(values) => values,
            LogitValues::Selected(_) => return Err(Error::IdentityMismatch),
            LogitValues::Compact(_) => {
                return if self.full_head_observer_active() { Err(Error::IdentityMismatch) } else { Ok(()) };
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
        self.store_replay_logits(logits, values)
    }

    fn store_replay_logits(&self, logits: &FiniteLogits, values: &[FiniteF32]) -> Result<()> {
        if !self.binding.matches(&logits.binding) || values.len() != VOCABULARY {
            return Err(Error::IdentityMismatch);
        }
        let mut destination = self.reset_replay_logits.try_borrow_mut().map_err(|_| Error::IdentityMismatch)?;
        if destination.is_some() {
            return Err(Error::IdentityMismatch);
        }
        let mut words = Vec::new();
        words.try_reserve_exact(VOCABULARY).map_err(|_| Error::InputAllocation)?;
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

pub(in super::super) fn greedy(logits: FiniteLogits) -> Result<TokenId> {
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

pub(super) fn selected_token(selection: &HeadGreedySelection) -> Result<TokenId> {
    let vocabulary = Dimension::new(VOCABULARY as u64)?;
    TokenId::new(u64::from(selection.vocabulary_index()), vocabulary)
}

pub(super) fn validate_weight_owner(weights: &OutputWeights, binding: &BindingIdentity) -> Result<()> {
    if !weights.matches(binding) {
        return Err(Error::IdentityMismatch);
    }
    if weights.kind() != 14 {
        return Err(Error::Unsupported(Stage::Binding));
    }
    if weights.rows() != VOCABULARY || weights.columns() != EMBEDDING || weights.bytes().len() != OUTPUT_WEIGHT_BYTES {
        return Err(Error::InvalidDimension);
    }
    Ok(())
}

pub(super) fn encode_activation(values: &[f32]) -> Result<Box<[u8]>> {
    if values.len() != EMBEDDING {
        return Err(Error::InvalidDimension);
    }
    let mut bytes = Vec::new();
    bytes.try_reserve_exact(ACTIVATION_BYTES).map_err(|_| Error::InputAllocation)?;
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

pub(super) fn decode_logits(bytes: &[u8]) -> Result<Vec<FiniteF32>> {
    if bytes.len() != LOGIT_BYTES {
        return Err(Error::InvalidDimension);
    }
    let (words, remainder) = bytes.as_chunks::<4>();
    if !remainder.is_empty() || words.len() != VOCABULARY {
        return Err(Error::InvalidDimension);
    }
    let mut values = Vec::new();
    values.try_reserve_exact(VOCABULARY).map_err(|_| Error::InputAllocation)?;
    for word in words {
        let value = f32::from_bits(u32::from_le_bytes(*word));
        values.push(FiniteF32::new(value)?);
    }
    Ok(values)
}

pub(super) fn binding_error(error: OutputBindingError) -> Error {
    match error {
        OutputBindingError::NonFinite => Error::NonFinite,
        OutputBindingError::Allocation => Error::InputAllocation,
        OutputBindingError::Read | OutputBindingError::Busy => Error::InputRead,
        OutputBindingError::Range => Error::InvalidDimension,
        OutputBindingError::Geometry | OutputBindingError::Metadata => Error::InvalidDimension,
        OutputBindingError::UnsupportedKind => Error::Unsupported(Stage::Binding),
    }
}

pub(super) fn driver_error(error: leleka_cuda_driver::Error) -> Error {
    if crate::driver_errors_traced() {
        eprintln!("driver error: {error:?}");
    }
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

pub(super) fn combine<T>(primary: Result<T>, cleanup: Result<()>) -> Result<T> {
    match (primary, cleanup) {
        (Ok(value), Ok(())) => Ok(value),
        (Err(error), Ok(())) | (Ok(_), Err(error)) => Err(error),
        // Cleanup failure may mean the device context is poisoned. Preserve
        // that static refusal so the owning session cannot commit/reuse it.
        (Err(_), Err(cleanup_error)) => Err(cleanup_error),
    }
}
