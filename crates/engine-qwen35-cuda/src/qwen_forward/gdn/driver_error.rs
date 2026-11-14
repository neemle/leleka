//! Maps CUDA driver errors to the GDN `Error` and holds the GDN state addressing checks (`state_index`, `key_head`).
//! The state address is the exact native layout, never a head-major reinterpretation.

use super::{DriverError, Error, KEY_HEADS, Result, Stage, VALUE_HEADS, WIDTH};
#[cfg(test)]
use super::CandidateFixture;
#[cfg(test)]
use super::{HISTORY_ELEMENTS, STATE_ELEMENTS, TokenLayer, validate_values};

pub(in super::super) fn driver_error(error: DriverError) -> Error {
    if crate::driver_errors_traced() {
        eprintln!("driver error: {error:?}");
    }
    match error {
        DriverError::UnsupportedQwenOperation
        | DriverError::UnsupportedProjection
        | DriverError::Disabled
        | DriverError::UnsupportedPlatform
        | DriverError::LibraryUnavailable => Error::Unsupported(Stage::Gdn),
        DriverError::BudgetExceeded | DriverError::HostAllocation => Error::InputAllocation,
        DriverError::ContextMismatch => Error::IdentityMismatch,
        DriverError::InvalidQ8Activation => Error::NonFinite,
        DriverError::InvalidQwenShape
        | DriverError::InvalidBf16ProjectionShape
        | DriverError::InvalidQ5KProjectionShape
        | DriverError::InvalidQ6KProjectionShape
        | DriverError::InvalidProjectionShape
        | DriverError::ShapeMismatch { .. }
        | DriverError::InvalidSize => Error::InvalidDimension,
        _ => Error::CudaExecution,
    }
}
#[cfg(test)]
pub(super) fn validate_candidates(
    identity: TokenLayer,
    state: Box<[f32]>,
    history: Box<[f32]>,
    output: Box<[f32]>,
) -> Result<CandidateFixture> {
    validate_values(&state, STATE_ELEMENTS)?;
    validate_values(&history, HISTORY_ELEMENTS)?;
    validate_values(&output, 2560)?;
    Ok((identity, state, history, output))
}
// Exact original native state address, never a head-major reinterpretation.
pub(super) fn state_index(row: usize, head: usize, column: usize) -> Result<usize> {
    if row >= WIDTH || head >= VALUE_HEADS || column >= WIDTH {
        return Err(Error::InvalidDimension);
    }
    row.checked_mul(VALUE_HEADS)
        .and_then(|v| v.checked_add(head))
        .and_then(|v| v.checked_mul(WIDTH))
        .and_then(|v| v.checked_add(column))
        .ok_or(Error::Overflow)
}
pub(super) fn key_head(head: usize) -> Result<usize> {
    if head >= VALUE_HEADS {
        return Err(Error::InvalidDimension);
    }
    Ok(head % KEY_HEADS)
}
