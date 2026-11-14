//! Uploads host f32 values into a fresh device buffer, freeing it and latching the failed flag if the copy fails.

use super::{Cell, Context, DeviceBuffer, Error, Result, driver_error};

pub(super) fn upload_checked<'ctx>(
    context: &'ctx Context<'ctx>,
    values: &[f32],
    failed: &Cell<bool>,
) -> Result<DeviceBuffer<'ctx>> {
    let size = values.len().checked_mul(4).ok_or(Error::Overflow)?;
    let mut bytes = Vec::new();
    bytes.try_reserve_exact(size).map_err(|_| Error::InputAllocation)?;
    for value in values {
        bytes.extend_from_slice(&value.to_le_bytes());
    }
    let mut buffer = context.allocate(size).map_err(driver_error)?;
    if let Err(error) = buffer.copy_from(&bytes) {
        let primary = driver_error(error);
        if primary == Error::CudaExecution {
            failed.set(true);
        }
        if buffer.release().is_err() {
            failed.set(true);
        }
        return Err(primary);
    }
    Ok(buffer)
}
