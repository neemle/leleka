//! QSA attention over the selected cells with the retained device cache: upload query, keys and values, launch the
//! attend kernel, read the output back whole and gate it. The finite boundary stays before gating, so the gate
//! cannot mask a bad value; a failed launch or cleanup marks the shared fence failed.

use super::{
    Cell, Context, DenseWeightCache, DeviceBuffer, Error, ModelBinding, Q, QsaAttendBuffers, QsaAttended, QsaGated,
    QsaPrepared, QsaReady, QsaSelectedCache, Rc, Result, Stage, allocate, download, driver_error, project_cached_out,
    validate_values,
};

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
    let retained = RetainedAttend { query: &mut q, output: &mut y, failed: &failed };
    let result = attend_selected(binding, prepared, context, selected, retained);
    let cleanup = release_retained([q]);
    let values = settle_retained(result, cleanup, &mut y, &failed)?;
    let attended = QsaAttended { context, buffer: y, values, failed };
    let gated = gate_retained(context, attended, prepared.gate())?;
    let result = project_cached_out(context, binding, prepared.weights(), &gated, cache);
    let cleanup = gated.close();
    let output = result?;
    cleanup?;
    validate_values(&output, 2560)?;
    Ok(QsaReady { identity: prepared.identity(), binding: binding.identity(), output })
}
/// The retained query and output buffers of one selected-cache attend pass and the shared failure fence they settle
/// against.
struct RetainedAttend<'a, 'ctx> {
    query: &'a mut Option<DeviceBuffer<'ctx>>,
    output: &'a mut Option<DeviceBuffer<'ctx>>,
    failed: &'a Cell<bool>,
}
/// The selected cache attends the uploaded query into `y`; the output is read back whole.
fn attend_selected<'ctx>(
    binding: &ModelBinding,
    prepared: &QsaPrepared,
    context: &'ctx Context<'ctx>,
    selected: &mut QsaSelectedCache<'_>,
    retained: RetainedAttend<'_, 'ctx>,
) -> Result<Box<[f32]>> {
    let RetainedAttend { query: q, output: y, failed } = retained;
    validate_values(prepared.q(), Q)?;
    *q = Some(upload_retained_f32(context, prepared.q(), failed)?);
    *y = Some(allocate(context, Q)?);
    let (query, output) = (q.as_ref().ok_or(Error::CudaExecution)?, y.as_mut().ok_or(Error::CudaExecution)?);
    selected.attend(&binding.identity(), context, prepared, QsaAttendBuffers { query, output })?;
    // Full original finite boundary remains before gating can mask an invalid value.
    download(y.as_ref().ok_or(Error::CudaExecution)?, Q)
}
/// A launch that failed, or whose cleanup did: the output buffer is released too, the shared fence is marked failed
/// unless the failure was a plain refusal, and the first error is returned.
fn settle_retained<T>(
    result: Result<T>,
    cleanup: Result<()>,
    output: &mut Option<DeviceBuffer<'_>>,
    failed: &Cell<bool>,
) -> Result<T> {
    if result.is_ok() && cleanup.is_ok() {
        return result;
    }
    let output_cleanup = release_retained([output.take()]);
    if cleanup.is_err() || output_cleanup.is_err() || result.as_ref().is_err_and(|e| *e == Error::CudaExecution) {
        failed.set(true);
    }
    let _ = result?;
    cleanup?;
    output_cleanup?;
    Err(Error::CudaExecution)
}
/// The canonical FP16 key and value bytes of the `width` selected cells one QSA attention pass reads.
#[derive(Clone, Copy)]
pub(in crate::qwen_forward) struct SelectedKvBytes<'a> {
    pub(in crate::qwen_forward) keys: &'a [u8],
    pub(in crate::qwen_forward) values: &'a [u8],
    pub(in crate::qwen_forward) width: u32,
}
#[derive(Default)]
struct AttendBuffers<'ctx> {
    q: Option<DeviceBuffer<'ctx>>,
    k: Option<DeviceBuffer<'ctx>>,
    v: Option<DeviceBuffer<'ctx>>,
    y: Option<DeviceBuffer<'ctx>>,
}
impl<'ctx> AttendBuffers<'ctx> {
    /// Query, keys and values uploaded, then the output allocated.
    fn upload(
        &mut self,
        context: &'ctx Context<'ctx>,
        query: &[f32],
        (keys, values): (&[u8], &[u8]),
        failed: &Cell<bool>,
    ) -> Result<()> {
        self.q = Some(upload_retained_f32(context, query, failed)?);
        self.k = Some(upload_retained_bytes(context, keys, failed)?);
        self.v = Some(upload_retained_bytes(context, values, failed)?);
        self.y = Some(allocate(context, Q)?);
        Ok(())
    }
    fn launch(
        &mut self,
        context: &'ctx Context<'ctx>,
        query: &[f32],
        kv: SelectedKvBytes<'_>,
        failed: &Cell<bool>,
    ) -> Result<Box<[f32]>> {
        let SelectedKvBytes { keys, values, width } = kv;
        self.upload(context, query, (keys, values), failed)?;
        let (q, k, v) = (self.q.as_ref(), self.k.as_ref(), self.v.as_ref());
        let (q, k, v) =
            (q.ok_or(Error::CudaExecution)?, k.ok_or(Error::CudaExecution)?, v.ok_or(Error::CudaExecution)?);
        let y = self.y.as_mut().ok_or(Error::CudaExecution)?;
        context
            .qsa_attend(q, leleka_cuda_driver::QsaPackedKv { key: k, value: v }, y, width)
            .map_err(attention_driver_error)?;
        // Refuse failure-only NaN before a following gate could mask it.
        download(self.y.as_ref().ok_or(Error::CudaExecution)?, Q)
    }
}
pub(super) fn attend_retained<'ctx>(
    context: &'ctx Context<'ctx>,
    query: &[f32],
    kv: SelectedKvBytes<'_>,
    failed: Rc<Cell<bool>>,
) -> Result<QsaAttended<'ctx>> {
    if failed.get() {
        return Err(Error::CudaExecution);
    }
    check_attend(query, kv.keys, kv.values, kv.width)?;
    let mut buffers = AttendBuffers::default();
    let result = buffers.launch(context, query, kv, &failed);
    let cleanup = release_retained([buffers.q.take(), buffers.k.take(), buffers.v.take()]);
    let read = settle_retained(result, cleanup, &mut buffers.y, &failed)?;
    Ok(QsaAttended { context, buffer: buffers.y, values: read, failed })
}
fn check_attend(query: &[f32], keys: &[u8], values: &[u8], width: u32) -> Result<()> {
    validate_values(query, Q)?;
    if width == 0 || width > 2051 {
        return Err(Error::InvalidDimension);
    }
    let bytes = usize::try_from(width).map_err(|_| Error::Overflow)?.checked_mul(1024).ok_or(Error::Overflow)?;
    if keys.len() != bytes || values.len() != bytes {
        return Err(Error::InvalidDimension);
    }
    // These canonical FP16 words are already checked by selected_kv in serving.
    // Repeat the same domain guard for this closed component seam before upload.
    for word in keys.as_chunks::<2>().0.iter().chain(values.as_chunks::<2>().0) {
        if u16::from_le_bytes(*word) & 0x7c00 == 0x7c00 {
            return Err(Error::NonFinite);
        }
    }
    Ok(())
}
pub(super) fn gate_retained<'ctx>(
    context: &'ctx Context<'ctx>,
    mut attended: QsaAttended<'ctx>,
    gate_values: &[f32],
) -> Result<QsaGated<'ctx>> {
    let (mut gate, mut gated) = (None, None);
    let result = launch_gate(context, &attended, gate_values, (&mut gate, &mut gated));
    let cleanup = release_retained([attended.buffer.take(), gate]);
    let read = settle_retained(result, cleanup, &mut gated, &attended.failed)?;
    Ok(QsaGated { context, buffer: gated, values: read, failed: attended.failed })
}
/// The attended row is this context's own, healthy and finite, with a full output buffer: that buffer.
fn check_gate_inputs<'a, 'ctx>(
    context: &'ctx Context<'ctx>,
    attended: &'a QsaAttended<'ctx>,
    gate_values: &[f32],
) -> Result<&'a DeviceBuffer<'ctx>> {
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
    Ok(actual)
}
fn launch_gate<'ctx>(
    context: &'ctx Context<'ctx>,
    attended: &QsaAttended<'ctx>,
    gate_values: &[f32],
    (gate, gated): (&mut Option<DeviceBuffer<'ctx>>, &mut Option<DeviceBuffer<'ctx>>),
) -> Result<Box<[f32]>> {
    let actual = check_gate_inputs(context, attended, gate_values)?;
    *gate = Some(upload_retained_f32(context, gate_values, &attended.failed)?);
    *gated = Some(allocate(context, Q)?);
    let (gate_buffer, output) =
        (gate.as_ref().ok_or(Error::CudaExecution)?, gated.as_mut().ok_or(Error::CudaExecution)?);
    context.qsa_gate_f32(actual, gate_buffer, output).map_err(attention_driver_error)?;
    download(gated.as_ref().ok_or(Error::CudaExecution)?, Q)
}
pub(super) fn upload_retained_bytes<'ctx>(
    context: &'ctx Context<'ctx>,
    bytes: &[u8],
    failed: &Cell<bool>,
) -> Result<DeviceBuffer<'ctx>> {
    let mut buffer = context.allocate(bytes.len()).map_err(attention_driver_error)?;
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
    bytes.try_reserve_exact(count).map_err(|_| Error::InputAllocation)?;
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
