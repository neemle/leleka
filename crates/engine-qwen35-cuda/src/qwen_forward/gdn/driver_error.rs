//! Maps CUDA driver errors to the GDN `Error` and holds the GDN state addressing checks (`state_index`, `key_head`).
//! The state address is the exact native layout, never a head-major reinterpretation.

#[cfg(test)]
use super::CandidateFixture;
use super::{DriverError, Error, Result, Stage};
#[cfg(test)]
use super::{TokenLayer, validate_values};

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
    validate_values(&state, 786_432)?;
    validate_values(&history, 30_720)?;
    validate_values(&output, 2560)?;
    Ok((identity, state, history, output))
}
// Exact original native state address, never a head-major reinterpretation.
// The layout is pinned on the Flash-Next widths: 128 x 48 x 128 state, 16 key heads.
#[cfg(test)]
pub(super) fn state_index(row: usize, head: usize, column: usize) -> Result<usize> {
    const WIDTH: usize = 128;
    const VALUE_HEADS: usize = 48;
    if row >= WIDTH || head >= VALUE_HEADS || column >= WIDTH {
        return Err(Error::InvalidDimension);
    }
    row.checked_mul(VALUE_HEADS)
        .and_then(|v| v.checked_add(head))
        .and_then(|v| v.checked_mul(WIDTH))
        .and_then(|v| v.checked_add(column))
        .ok_or(Error::Overflow)
}
#[cfg(test)]
pub(super) fn key_head(head: usize) -> Result<usize> {
    if head >= 48 {
        return Err(Error::InvalidDimension);
    }
    Ok(head % 16)
}
