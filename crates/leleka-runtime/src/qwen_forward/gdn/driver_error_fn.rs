//! Moved out of the parent module by STRA-338: fn driver_error, fn validate_candidates, fn state_index, fn key_head.

#[allow(unused_imports)]
use super::*;

pub(in super::super) fn driver_error(error: DriverError) -> Error {if crate::bringup_trace_enabled()||std::env::var_os("LELEKA_TRACE_DRIVER_ERRORS").is_some(){eprintln!("driver error: {error:?}");}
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
