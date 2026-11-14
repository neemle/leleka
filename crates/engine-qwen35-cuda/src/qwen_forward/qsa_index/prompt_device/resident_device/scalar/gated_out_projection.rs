//! The gate and Out projection of the scalar QSA continuation: the attended tensor is gated, then projected by the
//! layer's quantized Out matrix. Both the attended and the gated tensors are checked finite before Out runs.

use super::{
    BoundDense, Context, DenseWeightCache, DeviceBuffer, Error, GateBuffers, GateDevices, GateRows, ModelBinding,
    QsaMatrixKind, QsaMatrixRole, QsaWeights, Result, Stage, allocate, apply_gate, download, driver,
    project_scratch_out_numeric, upload_gate_inputs, validate_values,
};

/// The `Out` matrix of the layer's QSA weights; the weights must be the resident ones and quantized.
fn out_matrix<'a, 'ctx>(
    cache: &'a DenseWeightCache<'ctx>,
    binding: &ModelBinding,
    weights: &QsaWeights,
) -> Result<(&'a DeviceBuffer<'ctx>, QsaMatrixKind)> {
    let entry = cache.qsa(binding, weights.layer())?;
    if !std::ptr::eq(entry.weights.as_ref(), weights) || weights.shape(QsaMatrixRole::Out) != (6144, 2560) {
        return Err(Error::IdentityMismatch);
    }
    let (matrix, kind) = cache.qsa_matrix(entry, QsaMatrixRole::Out)?;
    // This selected literal native profile only has Original quantized kinds;
    // BF16 must not silently become a different decode arithmetic fallback.
    if kind == QsaMatrixKind::Bf16 {
        return Err(Error::Unsupported(Stage::QsaIndex));
    }
    Ok((matrix, kind))
}
pub(super) fn project_gated_out<'ctx>(
    buffers: &mut GateBuffers<'ctx>,
    (binding, cache): (&ModelBinding, &DenseWeightCache<'ctx>),
    context: &'ctx Context<'ctx>,
    weights: &QsaWeights,
) -> Result<Box<[f32]>> {
    // Entire attended tensor was finite before gate, and entire gated result
    // is finite BEFORE acquiring Out, so a later projection cannot mask it.
    let gated = download(buffers[2].as_ref().ok_or(Error::IdentityMismatch)?, 6144)?;
    validate_values(&gated, 6144)?;
    let (matrix, kind) = out_matrix(cache, binding, weights)?;
    buffers[3] = Some(allocate(context, 2560)?);
    let (inputs, outputs) = buffers.split_at_mut(3);
    project_scratch_out_numeric(
        context,
        matrix,
        inputs[2].as_ref().ok_or(Error::IdentityMismatch)?,
        outputs[0].as_mut().ok_or(Error::IdentityMismatch)?,
        kind,
    )
}
/// Release every role buffer; the first release failure is the one returned.
pub(super) fn release_gate_buffers(buffers: GateBuffers<'_>) -> Result<()> {
    let mut cleanup = Ok(());
    for buffer in buffers.into_iter().flatten() {
        if let Err(error) = buffer.release().map_err(driver) {
            if cleanup.is_ok() {
                cleanup = Err(error);
            }
        }
    }
    cleanup
}
// Actual role-specific weights and closed current finite inputs.
pub(super) fn gate_and_out<'ctx>(
    dense: BoundDense<'_, 'ctx>,
    context: &'ctx Context<'ctx>,
    weights: &QsaWeights,
    rows: GateRows<'_>,
    devices: GateDevices<'_, 'ctx>,
) -> Result<Box<[f32]>> {
    let BoundDense { binding, cache } = dense;
    let GateRows { attended, gate } = rows;
    let GateDevices { owner, workspace } = devices;
    let failed = cache.transport_failure_flag(binding, context)?;
    let mut buffers: GateBuffers<'ctx> = std::array::from_fn(|_| None);
    let operation = (|| {
        upload_gate_inputs(&mut buffers, context, (attended, gate), &failed)?;
        apply_gate(&mut buffers, owner, workspace)?;
        project_gated_out(&mut buffers, (binding, cache), context, weights)
    })();
    let cleanup = release_gate_buffers(buffers);
    if matches!(&operation, Err(Error::CudaExecution)) || cleanup.is_err() || context.is_poisoned() {
        failed.set(true);
    }
    match operation {
        Err(primary) => Err(primary),
        Ok(values) => {
            cleanup?;
            Ok(values)
        }
    }
}
