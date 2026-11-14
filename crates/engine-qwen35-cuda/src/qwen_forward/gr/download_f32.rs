//! Host-side helpers shared by the GR stages: finite device readback, driver and binding error mapping, and the
//! shape checks of values, layers and streams. Also validates a detached FFN read against the current transaction.

use super::{
    DetachedGrRead, DeviceBuffer, Dimension, DriverError, Error, GrRole, GrStage, InputBindingError, LayerId,
    ModelBinding, QwenStepTxn, ResidualReady, Result, Stage,
};

pub(super) fn download_f32(buffer: &DeviceBuffer<'_>, count: usize) -> Result<Box<[f32]>> {
    let byte_count = count.checked_mul(4).ok_or(Error::Overflow)?;
    let mut bytes = Vec::new();
    bytes.try_reserve_exact(byte_count).map_err(|_| Error::InputAllocation)?;
    bytes.resize(byte_count, 0);
    buffer.copy_to(&mut bytes).map_err(driver_error)?;
    let mut values = Vec::new();
    values.try_reserve_exact(count).map_err(|_| Error::InputAllocation)?;
    values.extend(bytes.as_chunks::<4>().0.iter().map(|chunk| f32::from_le_bytes(*chunk)));
    validate_values(&values, count)?;
    Ok(values.into_boxed_slice())
}
pub(super) fn driver_error(error: DriverError) -> Error {
    if crate::driver_errors_traced() {
        eprintln!("driver error: {error:?}");
    }
    #[cfg(test)]
    eprintln!("PUBLIC CUDA raw adapter=gr error={error:?}");
    match error {
        DriverError::UnsupportedQwenOperation
        | DriverError::Disabled
        | DriverError::UnsupportedPlatform
        | DriverError::LibraryUnavailable => Error::Unsupported(Stage::Gr),
        DriverError::BudgetExceeded | DriverError::HostAllocation => Error::InputAllocation,
        DriverError::ContextMismatch => Error::IdentityMismatch,
        DriverError::InvalidQwenShape
        | DriverError::InvalidBf16ProjectionShape
        | DriverError::ShapeMismatch { .. }
        | DriverError::InvalidSize => Error::InvalidDimension,
        _ => Error::CudaExecution,
    }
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

pub(super) fn validate_values(values: &[f32], count: usize) -> Result<()> {
    if values.len() != count {
        return Err(Error::InvalidDimension);
    }
    if values.iter().any(|value| !value.is_finite()) {
        return Err(Error::NonFinite);
    }
    Ok(())
}

pub(super) fn validate_layer(layer: LayerId, count: u32) -> Result<()> {
    let expected = LayerId::new(u64::from(layer.get()), Dimension::new(u64::from(count))?)?;
    if expected != layer {
        return Err(Error::IdentityMismatch);
    }
    Ok(())
}
pub(super) fn validate_streams(values: &[f32]) -> Result<()> {
    validate_values(values, 4 * 2560)
}

// Closed current-row validation for Root's actual completed micro FFN row.
// The real DetachedGrRead remains the single-use producer; this only checks
// its existing origin and whole finite witnesses against the current txn.
impl GrStage {
    pub(in crate::qwen_forward) fn validate_detached_ffn(
        binding: &ModelBinding,
        layer: LayerId,
        read: &DetachedGrRead,
        txn: &mut QwenStepTxn,
    ) -> Result<()> {
        read.retained_handoff_available()?;
        txn.validate_binding(&binding.identity())?;
        validate_layer(layer, binding.layer_count())?;
        Self::validate_ffn_ready(binding, layer, read.ready(), txn)?;
        if txn.cuda_context()?.is_poisoned() {
            return Err(Error::CudaExecution);
        }
        Ok(())
    }
    // The detached row is the FFN row of this layer and token, with finite whole witnesses.
    fn validate_ffn_ready(
        binding: &ModelBinding,
        layer: LayerId,
        ready: &ResidualReady,
        txn: &QwenStepTxn,
    ) -> Result<()> {
        ready.validate_origin(&binding.identity(), GrRole::Ffn(layer.get()))?;
        ready.identity().validate(txn.token(), txn.position(), layer)?;
        validate_streams(ready.streams())?;
        validate_values(ready.mixed(), 2560)?;
        validate_values(&ready.inject, 4)
    }
}
