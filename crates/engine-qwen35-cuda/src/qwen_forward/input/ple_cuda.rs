//! The CUDA composition of one PLE row from separate uploads: key and value projection of the embedding, then gate,
//! norms and convolution over the residual streams and the nine-slot history, with resident or uploaded weights.
//! Owns every device buffer of the step and releases them before a candidate can leave.

use super::{
    Bf16ProjectionShape, Context, DenseWeightCache, DeviceBuffer, Error, ModelBinding, PleCandidate, PleMatrixRole,
    PleResident, PleWeights, Result, binding_error, ple_download, ple_driver_error, ple_upload_f32, ple_upload_u16,
};

/// Two finite host copies read back from the device, in the order the step produces them.
type HostPair = (Box<[f32]>, Box<[f32]>);

pub(super) fn ple_cuda(
    context: &Context<'_>,
    (binding, weights): (&ModelBinding, &PleWeights),
    (embedding, streams, history): (&[f32], &[f32], &[f32]),
    resident: Option<(&DenseWeightCache<'_>, &PleResident)>,
) -> Result<PleCandidate> {
    let (key_values, value_values) = project_key_value(context, (binding, weights), embedding, resident)?;
    let uploads = PleUploads::upload(context, (&key_values, &value_values), streams, history)?;
    let aux = resident.map(|(c, r)| c.ple_aux(r)).transpose()?;
    let owned = OwnedPleAux::upload(context, weights, aux.is_none())?;
    let norms = owned.select(aux)?;
    let dims = binding.dims();
    let mut work = PleWork::allocate(context, dims)?;
    let (result_values, next_values) = work.run(context, dims, &uploads, norms)?;
    // No candidate can escape until fallible owned resource release succeeds.
    work.release(uploads)?;
    owned.release()?;
    Ok(PleCandidate { streams: result_values, history: next_values })
}

// The key and value projections of the embedding, which is uploaded for them and released afterwards.
fn project_key_value(
    context: &Context<'_>,
    (binding, weights): (&ModelBinding, &PleWeights),
    embedding: &[f32],
    resident: Option<(&DenseWeightCache<'_>, &PleResident)>,
) -> Result<HostPair> {
    let emb = ple_upload_f32(context, embedding)?;
    let key = PleMatrixSelection { binding, weights, role: PleMatrixRole::Key };
    let key_values = ple_project(context, key, &emb, resident)?;
    let value = PleMatrixSelection { binding, weights, role: PleMatrixRole::Value };
    let value_values = ple_project(context, value, &emb, resident)?;
    emb.release().map_err(ple_driver_error)?;
    Ok((key_values, value_values))
}

// The device copies of the projected key/value and the residual streams and history of one PLE step.
struct PleUploads<'c> {
    raw_key: DeviceBuffer<'c>,
    value: DeviceBuffer<'c>,
    residual: DeviceBuffer<'c>,
    prior: DeviceBuffer<'c>,
}
impl<'c> PleUploads<'c> {
    fn upload(
        context: &'c Context<'_>,
        (key_values, value_values): (&[f32], &[f32]),
        streams: &[f32],
        history: &[f32],
    ) -> Result<Self> {
        let raw_key = ple_upload_f32(context, key_values)?;
        let value = ple_upload_f32(context, value_values)?;
        let residual = ple_upload_f32(context, streams)?;
        let prior = ple_upload_f32(context, history)?;
        Ok(Self { raw_key, value, residual, prior })
    }
}
// The norm and convolution weights uploaded for this step when no resident copy exists.
struct OwnedPleAux<'c> {
    norm_key: Option<DeviceBuffer<'c>>,
    norm_query: Option<DeviceBuffer<'c>>,
    norm_conv: Option<DeviceBuffer<'c>>,
    conv: Option<DeviceBuffer<'c>>,
}
impl<'c> OwnedPleAux<'c> {
    fn upload(context: &'c Context<'_>, weights: &PleWeights, upload: bool) -> Result<Self> {
        let norm_key = if upload { Some(ple_upload_f32(context, weights.norm_key())?) } else { None };
        let norm_query = if upload { Some(ple_upload_f32(context, weights.norm_query())?) } else { None };
        let norm_conv = if upload { Some(ple_upload_f32(context, weights.norm_conv())?) } else { None };
        let conv = if upload { Some(ple_upload_u16(context, weights.conv())?) } else { None };
        Ok(Self { norm_key, norm_query, norm_conv, conv })
    }
    // The resident matrix when there is one, else the uploaded copy.
    fn select<'a>(&'a self, aux: Option<[&'a DeviceBuffer<'a>; 4]>) -> Result<[&'a DeviceBuffer<'a>; 4]> {
        let norm_key = aux.map(|v| v[0]).or(self.norm_key.as_ref()).ok_or(Error::IdentityMismatch)?;
        let norm_query = aux.map(|v| v[1]).or(self.norm_query.as_ref()).ok_or(Error::IdentityMismatch)?;
        let norm_conv = aux.map(|v| v[2]).or(self.norm_conv.as_ref()).ok_or(Error::IdentityMismatch)?;
        let conv_weights = aux.map(|v| v[3]).or(self.conv.as_ref()).ok_or(Error::IdentityMismatch)?;
        Ok([norm_key, norm_query, norm_conv, conv_weights])
    }
    fn release(self) -> Result<()> {
        for buffer in [self.conv, self.norm_conv, self.norm_query, self.norm_key].into_iter().flatten() {
            buffer.release().map_err(ple_driver_error)?;
        }
        Ok(())
    }
}
// The eight device outputs of the PLE step.
struct PleWork<'c> {
    key: DeviceBuffer<'c>,
    query: DeviceBuffer<'c>,
    gate: DeviceBuffer<'c>,
    gated: DeviceBuffer<'c>,
    normalized: DeviceBuffer<'c>,
    conv: DeviceBuffer<'c>,
    result: DeviceBuffer<'c>,
    next: DeviceBuffer<'c>,
}
impl<'c> PleWork<'c> {
    fn allocate(context: &'c Context<'_>, dims: leleka_cuda_driver::Dims) -> Result<Self> {
        let (hc, history) = (dims.hc_width(), dims.ple_history());
        let key = context.allocate(hc * 4).map_err(ple_driver_error)?;
        let query = context.allocate(hc * 4).map_err(ple_driver_error)?;
        let gate = context.allocate(16).map_err(ple_driver_error)?;
        let gated = context.allocate(hc * 4).map_err(ple_driver_error)?;
        let normalized = context.allocate(hc * 4).map_err(ple_driver_error)?;
        let conv = context.allocate(hc * 4).map_err(ple_driver_error)?;
        let result = context.allocate(hc * 4).map_err(ple_driver_error)?;
        let next = context.allocate(history * 4).map_err(ple_driver_error)?;
        Ok(Self { key, query, gate, gated, normalized, conv, result, next })
    }
    // Returns the finite host copies of the updated streams and history.
    fn run(
        &mut self,
        context: &Context<'_>,
        dims: leleka_cuda_driver::Dims,
        uploads: &PleUploads<'_>,
        [norm_key, norm_query, norm_conv, conv_weights]: [&DeviceBuffer<'_>; 4],
    ) -> Result<HostPair> {
        let (hc, history) = (dims.hc_width(), dims.ple_history());
        self.run_gate(context, hc, uploads, (norm_key, norm_query))?;
        context.ple_grouped_norm_f32(&self.gated, norm_conv, &mut self.normalized).map_err(ple_driver_error)?;
        let _ = ple_download(&self.normalized, hc)?;
        context
            .ple_conv_history_f32(
                &uploads.prior,
                &self.normalized,
                conv_weights,
                leleka_cuda_driver::PleConvResult { output: &mut self.conv, next_history: &mut self.next },
            )
            .map_err(ple_driver_error)?;
        let _ = ple_download(&self.conv, hc)?;
        let next_values = ple_download(&self.next, history)?;
        context
            .ple_residual_f32(&uploads.residual, &self.gated, &self.conv, &mut self.result)
            .map_err(ple_driver_error)?;
        let result_values = ple_download(&self.result, hc)?;
        Ok((result_values, next_values))
    }
    // The key/query norms, the signed gate and the broadcast, each read back and finite-checked in order.
    fn run_gate(
        &mut self,
        context: &Context<'_>,
        hc: usize,
        uploads: &PleUploads<'_>,
        (norm_key, norm_query): (&DeviceBuffer<'_>, &DeviceBuffer<'_>),
    ) -> Result<()> {
        context.ple_grouped_norm_f32(&uploads.raw_key, norm_key, &mut self.key).map_err(ple_driver_error)?;
        let _ = ple_download(&self.key, hc)?;
        context.ple_grouped_norm_f32(&uploads.residual, norm_query, &mut self.query).map_err(ple_driver_error)?;
        let _ = ple_download(&self.query, hc)?;
        context.ple_signed_gate_f32(&self.key, &self.query, &mut self.gate).map_err(ple_driver_error)?;
        let _ = ple_download(&self.gate, 4)?;
        context.ple_broadcast_f32(&uploads.value, &self.gate, &mut self.gated).map_err(ple_driver_error)?;
        let _ = ple_download(&self.gated, hc)?;
        Ok(())
    }
    fn release(self, uploads: PleUploads<'c>) -> Result<()> {
        let buffers = [
            self.next,
            self.result,
            self.conv,
            self.normalized,
            self.gated,
            self.gate,
            self.query,
            self.key,
            uploads.prior,
            uploads.residual,
            uploads.value,
            uploads.raw_key,
        ];
        for buffer in buffers {
            buffer.release().map_err(ple_driver_error)?;
        }
        Ok(())
    }
}
/// Which PLE projection matrix is read: its role (key or value), the binding it comes from and that binding's weights.
#[derive(Clone, Copy)]
pub(super) struct PleMatrixSelection<'a> {
    binding: &'a ModelBinding,
    weights: &'a PleWeights,
    role: PleMatrixRole,
}
pub(super) fn ple_project(
    context: &Context<'_>,
    matrix: PleMatrixSelection<'_>,
    embedding: &DeviceBuffer<'_>,
    resident: Option<(&DenseWeightCache<'_>, &PleResident)>,
) -> Result<Box<[f32]>> {
    let PleMatrixSelection { binding, weights, role } = matrix;
    if role == PleMatrixRole::Key
        && let Some((cache, entry)) = resident
    {
        return project_resident_key(context, binding.dims(), cache.ple_key(entry)?, embedding);
    }
    let dims = binding.dims();
    let rows = if role == PleMatrixRole::Key { dims.hc_width() } else { dims.n };
    let mut values = Vec::new();
    values.try_reserve_exact(rows).map_err(|_| Error::InputAllocation)?;
    // Every admitted tile overwrites all 64 outputs. Reuse one scratch buffer
    // per projection instead of allocating and freeing it for every tile.
    let mut output = context.allocate(64 * 4).map_err(ple_driver_error)?;
    for first in (0..rows).step_by(64) {
        project_tile(context, (binding, weights, role), (embedding, resident), first, (&mut output, &mut values))?;
    }
    output.release().map_err(ple_driver_error)?;
    Ok(values.into_boxed_slice())
}
// Same fixed columns select the original per-row reduction. The full
// readback must be finite before any downstream PLE state is built.
fn project_resident_key(
    context: &Context<'_>,
    dims: leleka_cuda_driver::Dims,
    matrix: &DeviceBuffer<'_>,
    embedding: &DeviceBuffer<'_>,
) -> Result<Box<[f32]>> {
    let mut output = context.allocate(dims.hc_width() * 4).map_err(ple_driver_error)?;
    let result = (|| {
        context
            .bf16_f32(matrix, embedding, &mut output, Bf16ProjectionShape { rows: dims.hc_width(), columns: dims.n })
            .map_err(ple_driver_error)?;
        ple_download(&output, dims.hc_width())
    })();
    // Attempt release even after projection/readback refusal, preserving
    // the primary error and withholding success if cleanup fails.
    let close = output.release().map_err(ple_driver_error);
    let values = result?;
    close?;
    Ok(values)
}
// The 64 rows of a matrix tile, read from the binding and uploaded.
fn upload_tile<'ctx>(
    context: &'ctx Context<'_>,
    (binding, weights, role): (&ModelBinding, &PleWeights, PleMatrixRole),
    first: usize,
) -> Result<DeviceBuffer<'ctx>> {
    let block = binding.ple_matrix_block(weights, role, first, 64).map_err(binding_error)?;
    if block.rows() != 64 || block.bytes().len() != 64 * binding.dims().n * 2 {
        return Err(Error::InvalidDimension);
    }
    ple_upload(context, block.bytes())
}
fn project_tile(
    context: &Context<'_>,
    (binding, weights, role): (&ModelBinding, &PleWeights, PleMatrixRole),
    (embedding, resident): (&DeviceBuffer<'_>, Option<(&DenseWeightCache<'_>, &PleResident)>),
    first: usize,
    (output, values): (&mut DeviceBuffer<'_>, &mut Vec<f32>),
) -> Result<()> {
    let owned;
    let matrix = if let Some((cache, entry)) = resident {
        owned = None;
        cache.ple_value_tile(entry, first)?
    } else {
        owned = Some(upload_tile(context, (binding, weights, role), first)?);
        owned.as_ref().ok_or(Error::IdentityMismatch)?
    };
    context
        .bf16_f32(matrix, embedding, output, Bf16ProjectionShape { rows: 64, columns: binding.dims().n })
        .map_err(ple_driver_error)?;
    let decoded = ple_download(output, 64)?;
    values.extend_from_slice(&decoded);
    if let Some(matrix) = owned {
        matrix.release().map_err(ple_driver_error)?;
    }
    Ok(())
}
pub(super) fn ple_budget(context: &Context<'_>, dims: leleka_cuda_driver::Dims) -> Result<()> {
    if context.allocated_bytes().checked_add(super::ple_device_peak(dims)).is_none_or(|n| n > context.budget_bytes()) {
        return Err(Error::InputAllocation);
    }
    Ok(())
}
pub(super) fn ple_values(values: &[f32], count: usize) -> Result<()> {
    if values.len() != count {
        return Err(Error::InvalidDimension);
    }
    if values.iter().any(|x| !x.is_finite()) {
        return Err(Error::NonFinite);
    }
    Ok(())
}
pub(super) fn ple_zeros(count: usize) -> Result<Box<[f32]>> {
    let mut values = Vec::new();
    values.try_reserve_exact(count).map_err(|_| Error::InputAllocation)?;
    values.resize(count, 0.0);
    Ok(values.into_boxed_slice())
}
pub(super) fn ple_upload<'ctx>(context: &'ctx Context<'_>, bytes: &[u8]) -> Result<DeviceBuffer<'ctx>> {
    let mut buffer = context.allocate(bytes.len()).map_err(ple_driver_error)?;
    buffer.copy_from(bytes).map_err(ple_driver_error)?;
    Ok(buffer)
}
