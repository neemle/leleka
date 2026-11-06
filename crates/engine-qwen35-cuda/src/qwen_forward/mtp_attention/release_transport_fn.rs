//! Moved out of the parent module by STRA-338: fn release_transport, fn close_transport, fn note_transport, fn upload_transport, fn upload_transport_f32, fn attend_retained ....

#[allow(unused_imports)]
use super::*;

pub(super) fn release_transport<const C: usize>(
    buffers: [Option<DeviceBuffer<'_>>; C],
    failed: &Cell<bool>,
) -> Result<()> {
    let mut error = None;
    for buffer in buffers.into_iter().flatten() {
        if let Err(e) = buffer.release().map_err(attention_driver_error) {
            failed.set(true);
            error.get_or_insert(e);
        }
    }
    error.map_or(Ok(()), Err)
}
pub(super) fn close_transport(buffer: Option<DeviceBuffer<'_>>, failed: &Cell<bool>) -> Result<()> {
    let primary = failed.get().then_some(Error::CudaExecution);
    let cleanup = release_transport([buffer], failed);
    primary.map_or(cleanup, Err)
}
pub(super) fn note_transport<T>(result: &Result<T>, failed: &Cell<bool>) {
    if result.as_ref().is_err_and(|e| *e == Error::CudaExecution) {
        failed.set(true);
    }
}
pub(super) fn upload_transport<'ctx>(
    context: &'ctx Context<'ctx>,
    bytes: &[u8],
    failed: &Cell<bool>,
) -> Result<DeviceBuffer<'ctx>> {
    if failed.get() {
        return Err(Error::CudaExecution);
    }
    let mut buffer = context
        .allocate(bytes.len())
        .map_err(attention_driver_error)?;
    let copy = buffer.copy_from(bytes).map_err(attention_driver_error);
    note_transport(&copy, failed);
    if let Err(primary) = copy {
        let _ = release_transport([Some(buffer)], failed);
        return Err(primary);
    }
    Ok(buffer)
}
pub(super) fn upload_transport_f32<'ctx>(
    context: &'ctx Context<'ctx>,
    values: &[f32],
    failed: &Cell<bool>,
) -> Result<DeviceBuffer<'ctx>> {
    let mut bytes = reserve(values.len().checked_mul(4).ok_or(Error::Overflow)?)?;
    for value in values {
        bytes.extend_from_slice(&value.to_le_bytes());
    }
    upload_transport(context, &bytes, failed)
}
pub(super) fn attend_retained<'ctx>(
    context: &'ctx Context<'ctx>,
    query: &[f32],
    keys: &[u8],
    values: &[u8],
    geometry: &DenseGeometry,
    failed: Rc<Cell<bool>>,
) -> Result<RetainedAttended<'ctx>> {
    if failed.get() {
        return Err(Error::CudaExecution);
    }
    validate_values(query, Q)?;
    validate_window(keys, values, geometry)?;
    preflight(context, geometry.device_bytes)?;
    let (mut q, mut k, mut v, mut y) = (None, None, None, None);
    let result = (|| {
        q = Some(upload_transport_f32(context, query, &failed)?);
        k = Some(upload_transport(context, keys, &failed)?);
        v = Some(upload_transport(context, values, &failed)?);
        y = Some(allocate(context, Q)?);
        context
            .mtp_dense_attend_f16(
                q.as_ref().ok_or(Error::CudaExecution)?,
                k.as_ref().ok_or(Error::CudaExecution)?,
                v.as_ref().ok_or(Error::CudaExecution)?,
                y.as_mut().ok_or(Error::CudaExecution)?,
                geometry.position,
            )
            .map_err(attention_driver_error)?;
        download(y.as_ref().ok_or(Error::CudaExecution)?, Q)
    })();
    note_transport(&result, &failed);
    let cleanup = release_transport([q, k, v], &failed);
    if result.is_err() || cleanup.is_err() {
        let y_cleanup = release_transport([y], &failed);
        let _ = result?;
        cleanup?;
        y_cleanup?;
        return Err(Error::CudaExecution);
    }
    Ok(RetainedAttended {
        context,
        buffer: y,
        values: result?,
        failed,
    })
}
// Numeric query/attend/gate/output remains the existing sequence. Only the
// canonical K/V ownership moves to the actor's bounded transport mirror.
#[allow(clippy::too_many_arguments)]
pub(super) fn attend_ring_retained<'ctx>(
    context: &'ctx Context<'ctx>,
    query: &[f32],
    geometry: &DenseGeometry,
    failed: Rc<Cell<bool>>,
    binding: &ModelBinding,
    cache: &MoeWeightCache<'_>,
    pending: &DenseKv,
    frame: &MtpFrame,
) -> Result<RetainedAttended<'ctx>> {
    if failed.get() {
        return Err(Error::CudaExecution);
    }
    validate_values(query, Q)?;
    preflight(
        context,
        geometry
            .device_bytes
            .checked_sub(2 * geometry.half_bytes)
            .ok_or(Error::Overflow)?,
    )?;
    let (mut q, mut y) = (None, None);
    let result = (|| {
        q = Some(upload_transport_f32(context, query, &failed)?);
        y = Some(allocate(context, Q)?);
        cache.attend_mtp_kv(
            binding,
            context,
            pending,
            frame,
            q.as_ref().ok_or(Error::CudaExecution)?,
            y.as_mut().ok_or(Error::CudaExecution)?,
        )?;
        download(y.as_ref().ok_or(Error::CudaExecution)?, Q)
    })();
    note_transport(&result, &failed);
    let cleanup = release_transport([q], &failed);
    if result.is_err() || cleanup.is_err() {
        let y_cleanup = release_transport([y], &failed);
        let _ = result?;
        cleanup?;
        y_cleanup?;
        return Err(Error::CudaExecution);
    }
    Ok(RetainedAttended {
        context,
        buffer: y,
        values: result?,
        failed,
    })
}
pub(super) fn gate_retained<'ctx>(
    context: &'ctx Context<'ctx>,
    mut attended: RetainedAttended<'ctx>,
    gate: &[f32],
) -> Result<RetainedGated<'ctx>> {
    let failed = Rc::clone(&attended.failed);
    let (mut gate_buffer, mut gated) = (None, None);
    let result = (|| {
        if !std::ptr::eq(attended.context, context) {
            return Err(Error::IdentityMismatch);
        }
        if failed.get() {
            return Err(Error::CudaExecution);
        }
        validate_values(attended.values(), Q)?;
        validate_values(gate, Q)?;
        let source = attended.buffer.as_ref().ok_or(Error::CudaExecution)?;
        if source.len() != Q * 4 {
            return Err(Error::InvalidDimension);
        }
        gate_buffer = Some(upload_transport_f32(context, gate, &failed)?);
        gated = Some(allocate(context, Q)?);
        context
            .qsa_gate_f32(
                source,
                gate_buffer.as_ref().ok_or(Error::CudaExecution)?,
                gated.as_mut().ok_or(Error::CudaExecution)?,
            )
            .map_err(attention_driver_error)?;
        download(gated.as_ref().ok_or(Error::CudaExecution)?, Q)
    })();
    note_transport(&result, &failed);
    let cleanup = release_transport([attended.buffer.take(), gate_buffer], &failed);
    if result.is_err() || cleanup.is_err() {
        let gated_cleanup = release_transport([gated], &failed);
        let _ = result?;
        cleanup?;
        gated_cleanup?;
        return Err(Error::CudaExecution);
    }
    Ok(RetainedGated {
        context,
        buffer: gated,
        values: result?,
        failed,
    })
}

pub(super) fn attention_driver_error(error: leleka_cuda_driver::Error) -> Error {
    match driver_error(error) {
        Error::Unsupported(_) => Error::Unsupported(Stage::QsaAttention),
        other => other,
    }
}
