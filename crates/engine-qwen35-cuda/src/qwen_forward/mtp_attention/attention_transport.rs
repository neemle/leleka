//! Device transport of the draft attention: window upload, attend (with or without the actor's K/V ring), gate and
//! the release of every step-local buffer. Each buffer is released explicitly whatever failed; a failed launch or
//! release withholds the readback and flags the step transport as failed.

use super::{
    Cell, Context, DenseGeometry, DeviceBuffer, Error, KvWindow, Q, Rc, Result, RetainedAttended, RetainedGated,
    RingSource, Stage, allocate, download, driver_error, preflight, reserve, validate_values, validate_window,
};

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
    let mut buffer = context.allocate(bytes.len()).map_err(attention_driver_error)?;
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
/// The step-local device buffers of one attention launch; each is released explicitly, whatever failed.
#[derive(Default)]
struct AttendBuffers<'ctx> {
    q: Option<DeviceBuffer<'ctx>>,
    k: Option<DeviceBuffer<'ctx>>,
    v: Option<DeviceBuffer<'ctx>>,
    y: Option<DeviceBuffer<'ctx>>,
}
impl<'ctx> AttendBuffers<'ctx> {
    fn upload_window(
        &mut self,
        context: &'ctx Context<'ctx>,
        (query, keys, values): (&[f32], &[u8], &[u8]),
        failed: &Cell<bool>,
    ) -> Result<()> {
        self.q = Some(upload_transport_f32(context, query, failed)?);
        self.k = Some(upload_transport(context, keys, failed)?);
        self.v = Some(upload_transport(context, values, failed)?);
        self.y = Some(allocate(context, Q)?);
        Ok(())
    }
    fn attend(&mut self, context: &Context<'_>, position: u32) -> Result<Box<[f32]>> {
        context
            .mtp_dense_attend_f16(
                self.q.as_ref().ok_or(Error::CudaExecution)?,
                leleka_cuda_driver::MtpDenseKv {
                    keys: self.k.as_ref().ok_or(Error::CudaExecution)?,
                    values: self.v.as_ref().ok_or(Error::CudaExecution)?,
                },
                self.y.as_mut().ok_or(Error::CudaExecution)?,
                position,
            )
            .map_err(attention_driver_error)?;
        download(self.y.as_ref().ok_or(Error::CudaExecution)?, Q)
    }
    fn attend_ring(
        &mut self,
        context: &'ctx Context<'ctx>,
        query: &[f32],
        failed: &Cell<bool>,
        ring: RingSource<'_, '_>,
    ) -> Result<Box<[f32]>> {
        self.q = Some(upload_transport_f32(context, query, failed)?);
        self.y = Some(allocate(context, Q)?);
        ring.cache.attend_mtp_kv(
            crate::qwen_forward::moe_weight_cache::PendingMtpKv {
                binding: ring.binding,
                context,
                next: ring.pending,
                frame: ring.frame,
            },
            self.q.as_ref().ok_or(Error::CudaExecution)?,
            self.y.as_mut().ok_or(Error::CudaExecution)?,
        )?;
        download(self.y.as_ref().ok_or(Error::CudaExecution)?, Q)
    }
}
/// A failed launch or release withholds the readback; the output buffer is still released first-class.
fn finish_retained<'ctx>(
    context: &'ctx Context<'ctx>,
    (result, cleanup): (Result<Box<[f32]>>, Result<()>),
    y: Option<DeviceBuffer<'ctx>>,
    failed: Rc<Cell<bool>>,
) -> Result<RetainedAttended<'ctx>> {
    if result.is_err() || cleanup.is_err() {
        let y_cleanup = release_transport([y], &failed);
        let _ = result?;
        cleanup?;
        y_cleanup?;
        return Err(Error::CudaExecution);
    }
    Ok(RetainedAttended { context, buffer: y, values: result?, failed })
}
pub(super) fn attend_retained<'ctx>(
    context: &'ctx Context<'ctx>,
    query: &[f32],
    window: KvWindow<'_>,
    geometry: &DenseGeometry,
    failed: Rc<Cell<bool>>,
) -> Result<RetainedAttended<'ctx>> {
    let KvWindow { keys, values } = window;
    if failed.get() {
        return Err(Error::CudaExecution);
    }
    validate_values(query, Q)?;
    validate_window(keys, values, geometry)?;
    preflight(context, geometry.device_bytes)?;
    let mut buffers = AttendBuffers::default();
    let result = buffers
        .upload_window(context, (query, keys, values), &failed)
        .and_then(|()| buffers.attend(context, geometry.position));
    note_transport(&result, &failed);
    let cleanup = release_transport([buffers.q, buffers.k, buffers.v], &failed);
    finish_retained(context, (result, cleanup), buffers.y, failed)
}
// Numeric query/attend/gate/output remains the existing sequence. Only the
// canonical K/V ownership moves to the actor's bounded transport mirror.
pub(super) fn attend_ring_retained<'ctx>(
    context: &'ctx Context<'ctx>,
    query: &[f32],
    geometry: &DenseGeometry,
    failed: Rc<Cell<bool>>,
    ring: RingSource<'_, '_>,
) -> Result<RetainedAttended<'ctx>> {
    if failed.get() {
        return Err(Error::CudaExecution);
    }
    validate_values(query, Q)?;
    preflight(context, geometry.device_bytes.checked_sub(2 * geometry.half_bytes).ok_or(Error::Overflow)?)?;
    let mut buffers = AttendBuffers::default();
    let result = buffers.attend_ring(context, query, &failed, ring);
    note_transport(&result, &failed);
    let cleanup = release_transport([buffers.q], &failed);
    finish_retained(context, (result, cleanup), buffers.y, failed)
}
/// The step-local device buffers of one gate launch.
#[derive(Default)]
struct GateBuffers<'ctx> {
    gate: Option<DeviceBuffer<'ctx>>,
    gated: Option<DeviceBuffer<'ctx>>,
}
/// The attended buffer, admitted to be this context's, healthy and exactly Q floats.
fn gate_source<'a, 'ctx>(
    context: &Context<'_>,
    attended: &'a RetainedAttended<'ctx>,
    gate: &[f32],
) -> Result<&'a DeviceBuffer<'ctx>> {
    if !std::ptr::eq(attended.context, context) {
        return Err(Error::IdentityMismatch);
    }
    if attended.failed.get() {
        return Err(Error::CudaExecution);
    }
    validate_values(attended.values(), Q)?;
    validate_values(gate, Q)?;
    let source = attended.buffer.as_ref().ok_or(Error::CudaExecution)?;
    if source.len() != Q * 4 {
        return Err(Error::InvalidDimension);
    }
    Ok(source)
}
impl<'ctx> GateBuffers<'ctx> {
    fn apply(
        &mut self,
        context: &'ctx Context<'ctx>,
        attended: &RetainedAttended<'ctx>,
        gate: &[f32],
    ) -> Result<Box<[f32]>> {
        let source = gate_source(context, attended, gate)?;
        self.gate = Some(upload_transport_f32(context, gate, &attended.failed)?);
        self.gated = Some(allocate(context, Q)?);
        context
            .qsa_gate_f32(
                source,
                self.gate.as_ref().ok_or(Error::CudaExecution)?,
                self.gated.as_mut().ok_or(Error::CudaExecution)?,
            )
            .map_err(attention_driver_error)?;
        download(self.gated.as_ref().ok_or(Error::CudaExecution)?, Q)
    }
}
pub(super) fn gate_retained<'ctx>(
    context: &'ctx Context<'ctx>,
    mut attended: RetainedAttended<'ctx>,
    gate: &[f32],
) -> Result<RetainedGated<'ctx>> {
    let failed = Rc::clone(&attended.failed);
    let mut buffers = GateBuffers::default();
    let result = buffers.apply(context, &attended, gate);
    note_transport(&result, &failed);
    let cleanup = release_transport([attended.buffer.take(), buffers.gate], &failed);
    if result.is_err() || cleanup.is_err() {
        let gated_cleanup = release_transport([buffers.gated], &failed);
        let _ = result?;
        cleanup?;
        gated_cleanup?;
        return Err(Error::CudaExecution);
    }
    Ok(RetainedGated { context, buffer: buffers.gated, values: result?, failed })
}
pub(super) fn attention_driver_error(error: leleka_cuda_driver::Error) -> Error {
    match driver_error(error) {
        Error::Unsupported(_) => Error::Unsupported(Stage::QsaAttention),
        other => other,
    }
}
