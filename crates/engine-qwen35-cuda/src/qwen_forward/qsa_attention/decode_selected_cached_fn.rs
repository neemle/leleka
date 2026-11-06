//! Moved out of the parent module by STRA-338: fn decode_selected_cached, fn attend_retained, fn gate_retained, fn upload_retained_bytes, fn upload_retained_f32, fn release_retained ....

#[allow(unused_imports)]
use super::*;

pub(super) fn decode_selected_cached(
    binding: &ModelBinding,
    prepared: &QsaPrepared,
    context: &Context<'_>,
    cache: &DenseWeightCache<'_>,
    selected: &mut QsaSelectedCache<'_>,
) -> Result<QsaReady> {
    let context = cache.retained_context(binding, context)?;
    let failed = cache.transport_failure_flag(binding, context)?;
    let (mut q, mut y) = (None, None);
    let result: Result<Box<[f32]>> = (|| {
        validate_values(prepared.q(), Q)?;
        q = Some(upload_retained_f32(context, prepared.q(), &failed)?);
        y = Some(allocate(context, Q)?);
        selected.attend(
            &binding.identity(),
            context,
            prepared,
            q.as_ref().ok_or(Error::CudaExecution)?,
            y.as_mut().ok_or(Error::CudaExecution)?,
        )?;
        // Full original finite boundary remains before gating can mask an invalid value.
        download(y.as_ref().ok_or(Error::CudaExecution)?, Q)
    })();
    let cleanup = release_retained([q]);
    if result.is_err() || cleanup.is_err() {
        let y_cleanup = release_retained([y]);
        if cleanup.is_err()
            || y_cleanup.is_err()
            || result.as_ref().is_err_and(|e| *e == Error::CudaExecution)
        {
            failed.set(true);
        }
        let _ = result?;
        cleanup?;
        y_cleanup?;
        return Err(Error::CudaExecution);
    }
    let attended = QsaAttended {
        context,
        buffer: y,
        values: result?,
        failed,
    };
    let gated = gate_retained(context, attended, prepared.gate())?;
    let result = project_cached_out(context, binding, prepared.weights(), &gated, cache);
    let cleanup = gated.close();
    let output = result?;
    cleanup?;
    validate_values(&output, 2560)?;
    Ok(QsaReady {
        identity: prepared.identity(),
        binding: binding.identity(),
        output,
    })
}
pub(super) fn attend_retained<'ctx>(
    context: &'ctx Context<'ctx>,
    query: &[f32],
    keys: &[u8],
    values: &[u8],
    width: u32,
    failed: Rc<Cell<bool>>,
) -> Result<QsaAttended<'ctx>> {
    if failed.get() {
        return Err(Error::CudaExecution);
    }
    validate_values(query, Q)?;
    if width == 0 || width > 2051 {
        return Err(Error::InvalidDimension);
    }
    let bytes = usize::try_from(width)
        .map_err(|_| Error::Overflow)?
        .checked_mul(1024)
        .ok_or(Error::Overflow)?;
    if keys.len() != bytes || values.len() != bytes {
        return Err(Error::InvalidDimension);
    }
    // These canonical FP16 words are already checked by selected_kv in serving.
    // Repeat the same domain guard for this closed component seam before upload.
    for word in keys
        .as_chunks::<2>()
        .0
        .iter()
        .chain(values.as_chunks::<2>().0)
    {
        if u16::from_le_bytes(*word) & 0x7c00 == 0x7c00 {
            return Err(Error::NonFinite);
        }
    }
    let (mut q, mut k, mut v, mut y) = (None, None, None, None);
    let result: Result<Box<[f32]>> = (|| {
        q = Some(upload_retained_f32(context, query, &failed)?);
        k = Some(upload_retained_bytes(context, keys, &failed)?);
        v = Some(upload_retained_bytes(context, values, &failed)?);
        y = Some(allocate(context, Q)?);
        context
            .qsa_attend(
                q.as_ref().ok_or(Error::CudaExecution)?,
                k.as_ref().ok_or(Error::CudaExecution)?,
                v.as_ref().ok_or(Error::CudaExecution)?,
                y.as_mut().ok_or(Error::CudaExecution)?,
                width,
            )
            .map_err(attention_driver_error)?;
        // Refuse failure-only NaN before a following gate could mask it.
        download(y.as_ref().ok_or(Error::CudaExecution)?, Q)
    })();
    let cleanup = release_retained([q, k, v]);
    if result.is_err() || cleanup.is_err() {
        let y_cleanup = release_retained([y]);
        if cleanup.is_err()
            || y_cleanup.is_err()
            || result.as_ref().is_err_and(|e| *e == Error::CudaExecution)
        {
            failed.set(true);
        }
        let _ = result?;
        cleanup?;
        y_cleanup?;
        return Err(Error::CudaExecution);
    }
    Ok(QsaAttended {
        context,
        buffer: y,
        values: result?,
        failed,
    })
}
pub(super) fn gate_retained<'ctx>(
    context: &'ctx Context<'ctx>,
    mut attended: QsaAttended<'ctx>,
    gate_values: &[f32],
) -> Result<QsaGated<'ctx>> {
    let (mut gate, mut gated) = (None, None);
    let result: Result<Box<[f32]>> = (|| {
        if !std::ptr::eq(context, attended.context) {
            return Err(Error::IdentityMismatch);
        }
        if attended.failed.get() {
            return Err(Error::CudaExecution);
        }
        validate_values(&attended.values, Q)?;
        validate_values(gate_values, Q)?;
        let actual = attended.buffer.as_ref().ok_or(Error::CudaExecution)?;
        if actual.len() != Q * 4 {
            return Err(Error::InvalidDimension);
        }
        gate = Some(upload_retained_f32(context, gate_values, &attended.failed)?);
        gated = Some(allocate(context, Q)?);
        context
            .qsa_gate_f32(
                actual,
                gate.as_ref().ok_or(Error::CudaExecution)?,
                gated.as_mut().ok_or(Error::CudaExecution)?,
            )
            .map_err(attention_driver_error)?;
        download(gated.as_ref().ok_or(Error::CudaExecution)?, Q)
    })();
    let cleanup = release_retained([attended.buffer.take(), gate]);
    if result.is_err() || cleanup.is_err() {
        let gated_cleanup = release_retained([gated]);
        if cleanup.is_err()
            || gated_cleanup.is_err()
            || result.as_ref().is_err_and(|e| *e == Error::CudaExecution)
        {
            attended.failed.set(true);
        }
        let _ = result?;
        cleanup?;
        gated_cleanup?;
        return Err(Error::CudaExecution);
    }
    Ok(QsaGated {
        context,
        buffer: gated,
        values: result?,
        failed: attended.failed,
    })
}
pub(super) fn upload_retained_bytes<'ctx>(
    context: &'ctx Context<'ctx>,
    bytes: &[u8],
    failed: &Cell<bool>,
) -> Result<DeviceBuffer<'ctx>> {
    let mut buffer = context
        .allocate(bytes.len())
        .map_err(attention_driver_error)?;
    if let Err(primary) = buffer.copy_from(bytes).map_err(attention_driver_error) {
        failed.set(true);
        let _ = buffer.release();
        return Err(primary);
    }
    Ok(buffer)
}
pub(super) fn upload_retained_f32<'ctx>(
    context: &'ctx Context<'ctx>,
    values: &[f32],
    failed: &Cell<bool>,
) -> Result<DeviceBuffer<'ctx>> {
    validate_values(values, values.len())?;
    let count = values.len().checked_mul(4).ok_or(Error::Overflow)?;
    let mut bytes = Vec::new();
    bytes
        .try_reserve_exact(count)
        .map_err(|_| Error::InputAllocation)?;
    for value in values {
        bytes.extend_from_slice(&value.to_le_bytes());
    }
    upload_retained_bytes(context, &bytes, failed)
}
pub(super) fn release_retained<const N: usize>(buffers: [Option<DeviceBuffer<'_>>; N]) -> Result<()> {
    let mut first = Ok(());
    for buffer in buffers.into_iter().flatten() {
        let cleanup = buffer.release().map_err(attention_driver_error);
        if first.is_ok() {
            first = cleanup;
        }
    }
    first
}

pub(super) fn attention_driver_error(error: leleka_cuda_driver::Error) -> Error {
    match driver_error(error) {
        Error::Unsupported(_) => Error::Unsupported(Stage::QsaAttention),
        other => other,
    }
}
