//! Checks and device helpers shared by the QSA index path: finite and range checks of ids, halfwords and values,
//! bounded allocation, upload and download of device buffers, and driver/binding error mapping.

use super::{
    Context, DenseWeightCache, DeviceBuffer, DriverError, Error, InputBindingError, ModelBinding, QsaMatrixKind,
    QsaMatrixLayout, QsaMatrixRole, QsaWeights, Result, Stage, dispatch_projection,
};

/// The selected block ids for `n` positions of a serving context of `bound_cells`.
pub(in super::super) fn validate_ids(ids: &[i32], n: u64, bound_cells: u64) -> Result<()> {
    if n == 0 || n > bound_cells || ids.len() != usize::try_from(n).map_err(|_| Error::Overflow)?.min(2051) {
        return Err(Error::InvalidDimension);
    }
    let mut prev = -1;
    for &id in ids {
        if id <= prev || id < 0 || id as u64 >= n {
            return Err(Error::InvalidPosition);
        }
        prev = id;
    }
    Ok(())
}
pub(super) fn validate_half(word: u16) -> Result<()> {
    if word & 0x7c00 == 0x7c00 {
        crate::bringup_trace!("DBG non-finite half word {word:#06x} (qsa validate_half)");
        return Err(Error::NonFinite);
    }
    Ok(())
}
pub(in super::super) fn validate_values(v: &[f32], n: usize) -> Result<()> {
    if v.len() != n {
        return Err(Error::InvalidDimension);
    }
    if let Some(at) = v.iter().position(|x| !x.is_finite()) {
        crate::bringup_trace!("DBG non-finite host value {} at index {at} of {} (qsa validate_values)", v[at], v.len());
        return Err(Error::NonFinite);
    }
    Ok(())
}
pub(super) fn reserve<T>(n: usize) -> Result<Vec<T>> {
    let mut v = Vec::new();
    v.try_reserve_exact(n).map_err(|_| Error::InputAllocation)?;
    Ok(v)
}
pub(in super::super) fn upload<'a, 'd>(context: &'a Context<'d>, v: &[f32]) -> Result<DeviceBuffer<'a>> {
    validate_values(v, v.len())?;
    let mut bytes = reserve(v.len().checked_mul(4).ok_or(Error::Overflow)?)?;
    for x in v {
        bytes.extend_from_slice(&x.to_le_bytes());
    }
    upload_bytes(context, &bytes)
}
pub(in super::super) fn upload_bytes<'a, 'd>(context: &'a Context<'d>, bytes: &[u8]) -> Result<DeviceBuffer<'a>> {
    let mut b = context.allocate(bytes.len()).map_err(driver_error)?;
    b.copy_from(bytes).map_err(driver_error)?;
    Ok(b)
}
pub(in super::super) fn allocate<'a, 'd>(context: &'a Context<'d>, n: usize) -> Result<DeviceBuffer<'a>> {
    context.allocate(n.checked_mul(4).ok_or(Error::Overflow)?).map_err(driver_error)
}
pub(in super::super) fn download_bytes(b: &DeviceBuffer<'_>, n: usize) -> Result<Box<[u8]>> {
    let mut bytes = reserve(n)?;
    bytes.resize(n, 0);
    b.copy_to(&mut bytes).map_err(driver_error)?;
    Ok(bytes.into_boxed_slice())
}
pub(in super::super) fn download(b: &DeviceBuffer<'_>, n: usize) -> Result<Box<[f32]>> {
    let bytes = download_bytes(b, n.checked_mul(4).ok_or(Error::Overflow)?)?;
    let mut v = reserve(n)?;
    for word in bytes.as_chunks::<4>().0 {
        v.push(f32::from_le_bytes(*word));
    }
    validate_values(&v, n)?;
    Ok(v.into_boxed_slice())
}
pub(in super::super) fn release<const N: usize>(buffers: [DeviceBuffer<'_>; N]) -> Result<()> {
    let mut err = None;
    for b in buffers {
        if let Err(e) = b.release() {
            err.get_or_insert(driver_error(e));
        }
    }
    err.map_or(Ok(()), Err)
}
pub(in super::super) fn binding_error(e: InputBindingError) -> Error {
    match e {
        InputBindingError::Allocation => Error::InputAllocation,
        InputBindingError::Read | InputBindingError::Busy => Error::InputRead,
        InputBindingError::NonFinite => Error::NonFinite,
        InputBindingError::UnsupportedKind => Error::Unsupported(Stage::QsaIndex),
        _ => Error::InvalidDimension,
    }
}
pub(in super::super) fn driver_error(e: DriverError) -> Error {
    if crate::driver_errors_traced() {
        eprintln!("driver error: {e:?}");
    }
    #[cfg(test)]
    eprintln!("PUBLIC CUDA raw adapter=qsa error={e:?}");
    match e {
        DriverError::UnsupportedQwenOperation
        | DriverError::UnsupportedProjection
        | DriverError::Disabled
        | DriverError::UnsupportedPlatform
        | DriverError::LibraryUnavailable => Error::Unsupported(Stage::QsaIndex),
        DriverError::BudgetExceeded | DriverError::HostAllocation => Error::InputAllocation,
        DriverError::ContextMismatch => Error::IdentityMismatch,
        DriverError::InvalidQ8Activation => Error::NonFinite,
        DriverError::InvalidQwenShape
        | DriverError::InvalidProjectionShape
        | DriverError::InvalidBf16ProjectionShape
        | DriverError::InvalidQ5KProjectionShape
        | DriverError::InvalidQ6KProjectionShape
        | DriverError::ShapeMismatch { .. }
        | DriverError::InvalidSize => Error::InvalidDimension,
        _ => Error::CudaExecution,
    }
}

// Closed current-row gated loan; cannot pair arbitrary host values with a buffer.
pub(in crate::qwen_forward) fn project_cached_out_scratch(
    context: &Context<'_>,
    binding: &ModelBinding,
    weights: &QsaWeights,
    gated: &mut super::super::qsa_attention::attention_scratch::QsaAttentionLease<'_, '_, '_>,
    cache: &DenseWeightCache<'_>,
) -> Result<Box<[f32]>> {
    let failed = cache.transport_failure_flag(binding, context)?;
    let entry = cache.qsa(binding, weights.layer())?;
    if !weights.matches(&binding.identity(), weights.layer())
        || !std::ptr::eq(entry.weights.as_ref(), weights)
        || weights.shape(QsaMatrixRole::Out) != (6144, 2560)
    {
        return Err(Error::IdentityMismatch);
    }
    let (matrix, kind) = cache.qsa_matrix(entry, QsaMatrixRole::Out)?;
    let result = (|| {
        if failed.get() {
            return Err(Error::CudaExecution);
        }
        let (activation, output) = gated.gated_parts(binding, context, weights)?;
        project_scratch_out_numeric(context, matrix, activation, output, kind)
    })();
    gated.note_result(&result);
    result
}

// Fixed whole Out role only; same original dispatch/full finite readback.
pub(in super::super) fn project_scratch_out_numeric(
    context: &Context<'_>,
    matrix: &DeviceBuffer<'_>,
    activation: &DeviceBuffer<'_>,
    output: &mut DeviceBuffer<'_>,
    kind: QsaMatrixKind,
) -> Result<Box<[f32]>> {
    if activation.len() != 6144 * 4 || output.len() != 2560 * 4 {
        return Err(Error::InvalidDimension);
    }
    dispatch_projection(context, matrix, activation, output, QsaMatrixLayout { kind, columns: 6144, rows: 2560 })
        .map_err(driver_error)?;
    download(output, 2560)
}
