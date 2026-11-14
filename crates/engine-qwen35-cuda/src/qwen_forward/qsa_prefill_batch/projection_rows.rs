//! The Out projection of the native QSA prompt batch: gather the attended rows and gates, project them together
//! and hand each row its slice, with the batch shapes, finite checks and retained matrices checked on the way.

use super::{
    AttendedRows, BindingIdentity, Context, DenseWeightCache, DeviceBuffer, Error, LayerId, ModelBinding,
    NativeBatchWorkspace, NativeOutRow, NativeProjectionRow, NativeQsaDevices, QsaGatedAttention, QsaMatrixKind,
    QsaMatrixRole, QsaNativeBatchWorkspace, QsaNativeWeight, QsaResident, QsaWeights, QwenChunkTxn, ROLES, Rc,
    ResidualReady, Result, Stage, TargetStepOrigin, WIDTHS, check_batch, native, native_error, validate_values,
};
use crate::qwen_forward::prompt_device_rows::PromptWeights;
use crate::qwen_forward::qsa_attention::{ChunkLayer, ProvenRow};

/// The mixed rows of all inputs, one after the other.
pub(super) fn concat_mixed(inputs: &[&ResidualReady]) -> Result<Vec<f32>> {
    let mut mixed = Vec::new();
    mixed.try_reserve_exact(inputs.len() * 2560).map_err(|_| Error::InputAllocation)?;
    for input in inputs {
        mixed.extend_from_slice(input.mixed());
    }
    Ok(mixed)
}
/// Each of the five batches is finite and `t` rows of its width.
pub(super) fn check_batches(batches: &[Box<[f32]>; 5], t: usize) -> Result<()> {
    for (values, n) in batches.iter().zip(WIDTHS) {
        validate_values(values, t * n)?;
    }
    Ok(())
}
pub(super) fn check_shapes(entry: &QsaResident) -> Result<()> {
    for (role, n) in ROLES.into_iter().zip(WIDTHS) {
        if entry.weights.shape(role) != (2560, n) {
            return Err(Error::InvalidDimension);
        }
    }
    Ok(())
}
/// All Original need() weights are genuine retained whole matrices: (K V Q IndexK IndexQ, kinds of K V Q).
pub(super) fn retained_matrices<'c, 'ctx>(
    cache: &'c DenseWeightCache<'ctx>,
    entry: &QsaResident,
) -> Result<([&'c DeviceBuffer<'ctx>; 5], [QsaMatrixKind; 3])> {
    let (k, kk) = cache.qsa_matrix(entry, QsaMatrixRole::K)?;
    let (v, vk) = cache.qsa_matrix(entry, QsaMatrixRole::V)?;
    let (q, qk) = cache.qsa_matrix(entry, QsaMatrixRole::Q)?;
    let (ik, ikk) = cache.qsa_matrix(entry, QsaMatrixRole::IndexK)?;
    let (iq, iqk) = cache.qsa_matrix(entry, QsaMatrixRole::IndexQ)?;
    if ikk != QsaMatrixKind::Bf16 || iqk != QsaMatrixKind::Bf16 {
        return Err(Error::Unsupported(Stage::QsaIndex));
    }
    Ok(([k, v, q, ik, iq], [kk, vk, qk]))
}
/// The per-row capabilities, each carrying its own copy of the row of every batch.
pub(super) fn split_rows<'source, 'ctx>(
    (binding, context, origin, layer): (&ModelBinding, &'ctx Context<'ctx>, &TargetStepOrigin, LayerId),
    inputs: &[&'source ResidualReady],
    provider: &Rc<QsaWeights>,
    batches: &[Box<[f32]>; 5],
) -> Result<Vec<NativeProjectionRow<'source, 'ctx>>> {
    // Full whole-batch finite checks precede every row capability allocation.
    let mut result = Vec::new();
    result.try_reserve_exact(inputs.len()).map_err(|_| Error::InputAllocation)?;
    for (local, source) in inputs.iter().enumerate() {
        let values = row_values(batches, local)?;
        let provider = provider.clone();
        result.push(NativeProjectionRow {
            binding: binding.identity(),
            origin: origin.clone(),
            context,
            layer,
            source,
            provider,
            values,
        });
    }
    Ok(result)
}
pub(super) fn row_values(batches: &[Box<[f32]>; 5], local: usize) -> Result<[Option<Box<[f32]>>; 5]> {
    let mut values: [Option<Box<[f32]>>; 5] = std::array::from_fn(|_| None);
    for i in 0..5 {
        let n = WIDTHS[i];
        let mut row = Vec::new();
        row.try_reserve_exact(n).map_err(|_| Error::InputAllocation)?;
        row.extend_from_slice(&batches[i][local * n..(local + 1) * n]);
        values[i] = Some(row.into_boxed_slice());
    }
    Ok(values)
}
impl NativeOutRow<'_> {
    pub(in super::super) fn take(
        self,
        binding: &BindingIdentity,
        identity: super::super::contract::TokenLayer,
        context: &Context<'_>,
    ) -> Result<Box<[f32]>> {
        if !self.binding.matches(binding) || self.identity != identity || !std::ptr::eq(self.context, context) {
            return Err(Error::IdentityMismatch);
        }
        validate_values(&self.values, 2560)?;
        Ok(self.values)
    }
}
/// Actual attention producers and current chunk fence.
pub(in super::super) fn project_out<'ctx>(
    weights: PromptWeights<'_, 'ctx>,
    chunk: &QwenChunkTxn<'_, '_>,
    layer: LayerId,
    attended: AttendedRows<'_, 'ctx>,
    devices: NativeQsaDevices<'_, 'ctx>,
) -> Result<Vec<super::super::qsa_attention::QsaReady>> {
    let PromptWeights { binding, dense: cache } = weights;
    let AttendedRows { rows, proofs } = attended;
    let NativeQsaDevices { owner, workspace } = devices;
    let context = cache.retained_context(binding, chunk.context()?)?;
    check_batch(rows.len(), owner.capacity(), chunk)?;
    if proofs.len() != rows.len() {
        return Err(Error::InvalidDimension);
    }
    let entry = cache.qsa(binding, layer.get())?;
    let (attended, gates) = gather_rows(binding, cache, (chunk, layer), (rows, proofs), context)?;
    let output = project_rows(cache, entry, (&attended, &gates), owner, workspace)?;
    ready_rows(binding, cache, (chunk, layer), (rows, proofs), (context, &output))
}
/// The Out projection of all gathered rows, checked finite.
pub(super) fn project_rows<'ctx>(
    cache: &DenseWeightCache<'ctx>,
    entry: &QsaResident,
    (attended, gates): (&[f32], &[f32]),
    owner: &mut QsaNativeBatchWorkspace<'ctx>,
    workspace: &mut NativeBatchWorkspace<'ctx>,
) -> Result<Box<[f32]>> {
    let t = attended.len() / 6144;
    if entry.weights.shape(QsaMatrixRole::Out) != (6144, 2560) {
        return Err(Error::InvalidDimension);
    }
    let (weight, kind) = cache.qsa_matrix(entry, QsaMatrixRole::Out)?;
    let out = QsaNativeWeight { buffer: weight, kind: native(kind)? };
    let output = owner.project_out(t, QsaGatedAttention { attended, gates }, out, workspace).map_err(native_error)?;
    validate_values(&output, t * 2560)?;
    Ok(output)
}
/// The attended values and gates of every validated row, back to back.
pub(super) fn gather_rows<'ctx>(
    binding: &ModelBinding,
    cache: &DenseWeightCache<'ctx>,
    (chunk, layer): (&QwenChunkTxn<'_, '_>, LayerId),
    (rows, proofs): (
        &[super::super::qsa_attention::NativeAttended<'_, 'ctx>],
        &[super::super::session::chunk::PreparedLayerRow],
    ),
    context: &Context<'_>,
) -> Result<(Vec<f32>, Vec<f32>)> {
    let t = rows.len();
    let (weights, position) = (PromptWeights::new(binding, cache), ChunkLayer { chunk, layer });
    let mut attended = Vec::new();
    let mut gates = Vec::new();
    attended.try_reserve_exact(t * 6144).map_err(|_| Error::InputAllocation)?;
    gates.try_reserve_exact(t * 6144).map_err(|_| Error::InputAllocation)?;
    for (local, row) in rows.iter().enumerate() {
        row.validate(weights, position, ProvenRow { local, proof: &proofs[local] }, context)?;
        attended.extend_from_slice(row.values());
        gates.extend_from_slice(row.gate());
    }
    Ok((attended, gates))
}
/// Each row re-validated, then given back its own slice of the Out projection.
pub(super) fn ready_rows<'ctx>(
    binding: &ModelBinding,
    cache: &DenseWeightCache<'ctx>,
    (chunk, layer): (&QwenChunkTxn<'_, '_>, LayerId),
    (rows, proofs): (
        &[super::super::qsa_attention::NativeAttended<'_, 'ctx>],
        &[super::super::session::chunk::PreparedLayerRow],
    ),
    (context, output): (&'ctx Context<'ctx>, &[f32]),
) -> Result<Vec<super::super::qsa_attention::QsaReady>> {
    let t = rows.len();
    let (weights, position) = (PromptWeights::new(binding, cache), ChunkLayer { chunk, layer });
    let mut ready = Vec::new();
    ready.try_reserve_exact(t).map_err(|_| Error::InputAllocation)?;
    for (local, row) in rows.iter().enumerate() {
        row.validate(weights, position, ProvenRow { local, proof: &proofs[local] }, context)?;
        let mut values = Vec::new();
        values.try_reserve_exact(2560).map_err(|_| Error::InputAllocation)?;
        values.extend_from_slice(&output[local * 2560..(local + 1) * 2560]);
        let values = values.into_boxed_slice();
        ready.push(
            row.ready(
                binding,
                NativeOutRow { binding: binding.identity(), identity: row.identity(), context, values },
            )?,
        );
    }
    Ok(ready)
}
