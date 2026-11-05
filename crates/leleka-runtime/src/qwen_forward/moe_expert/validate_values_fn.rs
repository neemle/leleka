//! Moved out of the parent module by STRA-338: fn validate_values, fn upload_bytes, fn upload_f32, fn download_f32, fn binding_error, fn driver_error.

#[allow(unused_imports)]
use super::*;

pub(super) fn validate_values(values: &[f32], expected: usize) -> Result<()> {
    if values.len() != expected {
        return Err(Error::InvalidDimension);
    }
    if values.iter().any(|value| !value.is_finite()) {
        return Err(Error::NonFinite);
    }
    Ok(())
}
pub(super) fn upload_bytes<'ctx>(context: &'ctx Context<'_>, bytes: &[u8]) -> Result<DeviceBuffer<'ctx>> {
    let mut buffer = context.allocate(bytes.len()).map_err(driver_error)?;
    buffer.copy_from(bytes).map_err(driver_error)?;
    Ok(buffer)
}
pub(super) fn upload_f32<'ctx>(context: &'ctx Context<'_>, values: &[f32]) -> Result<DeviceBuffer<'ctx>> {
    validate_values(values, values.len())?;
    let mut bytes = Vec::new();
    bytes
        .try_reserve_exact(values.len().checked_mul(4).ok_or(Error::Overflow)?)
        .map_err(|_| Error::InputAllocation)?;
    for value in values {
        bytes.extend_from_slice(&value.to_le_bytes());
    }
    upload_bytes(context, &bytes)
}
pub(super) fn download_f32(buffer: &DeviceBuffer<'_>, count: usize) -> Result<Box<[f32]>> {
    let mut bytes = Vec::new();
    let byte_count = count.checked_mul(4).ok_or(Error::Overflow)?;
    bytes
        .try_reserve_exact(byte_count)
        .map_err(|_| Error::InputAllocation)?;
    bytes.resize(byte_count, 0);
    buffer.copy_to(&mut bytes).map_err(driver_error)?;
    let mut values = Vec::new();
    values
        .try_reserve_exact(count)
        .map_err(|_| Error::InputAllocation)?;
    values.extend(
        bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|word| f32::from_le_bytes(*word)),
    );
    validate_values(&values, count)?;
    Ok(values.into_boxed_slice())
}
pub(super) fn binding_error(error: InputBindingError) -> Error {
    match error {
        InputBindingError::Allocation => Error::InputAllocation,
        InputBindingError::Read | InputBindingError::Busy => Error::InputRead,
        InputBindingError::NonFinite => Error::NonFinite,
        InputBindingError::UnsupportedKind => Error::Unsupported(Stage::Binding),
        _ => Error::InvalidDimension,
    }
}
pub(super) fn driver_error(error: DriverError) -> Error {if crate::bringup_trace_enabled()||std::env::var_os("LELEKA_TRACE_DRIVER_ERRORS").is_some(){eprintln!("driver error: {error:?}");}
    match error {
        DriverError::UnsupportedQwenOperation
        | DriverError::UnsupportedProjection
        | DriverError::Disabled
        | DriverError::UnsupportedPlatform
        | DriverError::LibraryUnavailable => Error::Unsupported(Stage::MoeExpert),
        DriverError::BudgetExceeded | DriverError::HostAllocation => Error::InputAllocation,
        DriverError::ContextMismatch => Error::IdentityMismatch,
        DriverError::InvalidQwenShape
        | DriverError::InvalidProjectionShape
        | DriverError::InvalidQ5KProjectionShape
        | DriverError::InvalidQ6KProjectionShape
        | DriverError::InvalidSize
        | DriverError::ShapeMismatch { .. } => Error::InvalidDimension,
        _ => Error::CudaExecution,
    }
}
