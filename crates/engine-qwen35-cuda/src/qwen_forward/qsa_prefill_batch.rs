//! Literal Original prompt projection boundary. Only actual GR rows construct products.
//! Root supplies the admitted model-lifetime native owners; no decode factory switch here.
#![allow(dead_code)]
use super::{
    contract::{Error, LayerId, Result, Stage},
    dense_weight_cache::{DenseWeightCache, QsaResident},
    gr::ResidualReady,
    qsa_index::validate_values,
    session::{QwenStepTxn, TargetStepOrigin, chunk::QwenChunkTxn},
};
use crate::model_binding::qwen4exp_input::{
    BindingIdentity, GrRole, ModelBinding, QsaMatrixKind, QsaMatrixRole, QsaWeights,
};
use leleka_cuda_driver::{Context, DeviceBuffer, NativeBatchWorkspace, QsaNativeBatchWorkspace, QsaNativeKind};
use std::rc::Rc;
const ROLES: [QsaMatrixRole; 5] =
    [QsaMatrixRole::K, QsaMatrixRole::V, QsaMatrixRole::Q, QsaMatrixRole::IndexK, QsaMatrixRole::IndexQ];
const WIDTHS: [usize; 5] = [512, 512, 12288, 128, 512];
fn native_error(error: leleka_cuda_driver::Error) -> Error {
    match error {
        leleka_cuda_driver::Error::NonFiniteMmqOutput(_) => Error::NonFinite,
        other => super::qsa_index::driver_error(other),
    }
}
fn native(kind: QsaMatrixKind) -> Result<QsaNativeKind> {
    Ok(match kind {
        QsaMatrixKind::Q4K => QsaNativeKind::Q4K,
        QsaMatrixKind::Q5K => QsaNativeKind::Q5K,
        QsaMatrixKind::Q6K => QsaNativeKind::Q6K,
        QsaMatrixKind::Iq4Xs => QsaNativeKind::Iq4Xs,
        QsaMatrixKind::Bf16 => return Err(Error::Unsupported(Stage::QsaIndex)),
    })
}
pub(super) struct NativeProjectionRow<'source, 'ctx> {
    binding: BindingIdentity,
    origin: TargetStepOrigin,
    context: &'ctx Context<'ctx>,
    layer: LayerId,
    source: &'source ResidualReady,
    provider: Rc<QsaWeights>,
    values: [Option<Box<[f32]>>; 5],
}
impl<'source> NativeProjectionRow<'source, '_> {
    pub(super) fn validate(
        &self,
        binding: &ModelBinding,
        cache: &DenseWeightCache<'_>,
        txn: &QwenStepTxn<'_, '_>,
        layer: LayerId,
        input: &ResidualReady,
    ) -> Result<()> {
        txn.validate_projection_branch(&self.origin)?;
        txn.validate_input(input.identity().token(), input.identity().position())?;
        let context = txn.cuda_context()?;
        cache.retained_context(binding, context)?;
        let entry = cache.qsa(binding, layer.get())?;
        if !self.binding.matches(&binding.identity())
            || !std::ptr::eq(self.context, context)
            || self.layer != layer
            || !std::ptr::eq(self.source, input)
            || self.source.identity() != input.identity()
            || !Rc::ptr_eq(&self.provider, &entry.weights)
        {
            return Err(Error::IdentityMismatch);
        }
        input.validate_origin(&binding.identity(), GrRole::Attention(layer.get()))?;
        for (values, n) in self.values.iter().zip(WIDTHS) {
            if let Some(values) = values {
                validate_values(values, n)?;
            }
        }
        Ok(())
    }
    pub(super) fn validate_fresh(
        &self,
        binding: &ModelBinding,
        cache: &DenseWeightCache<'_>,
        txn: &QwenStepTxn<'_, '_>,
        layer: LayerId,
        input: &ResidualReady,
    ) -> Result<()> {
        self.validate(binding, cache, txn, layer, input)?;
        if self.values.iter().any(Option::is_none) {
            return Err(Error::IdentityMismatch);
        }
        Ok(())
    }
    pub(super) fn source(&self) -> &'source ResidualReady {
        self.source
    }
    pub(super) fn attend_origin(
        &self,
        binding: &ModelBinding,
        cache: &DenseWeightCache<'_>,
        txn: &QwenStepTxn<'_, '_>,
        layer: LayerId,
        identity: super::contract::TokenLayer,
    ) -> Result<TargetStepOrigin> {
        self.validate(binding, cache, txn, layer, self.source)?;
        if identity != self.source.identity() {
            return Err(Error::IdentityMismatch);
        }
        Ok(self.origin.clone())
    }
    pub(super) fn take_prompt(
        &mut self,
        binding: &ModelBinding,
        cache: &DenseWeightCache<'_>,
        chunk: &QwenChunkTxn<'_, '_>,
        layer: LayerId,
        local: usize,
        role: QsaMatrixRole,
    ) -> Result<Box<[f32]>> {
        self.origin.validate(chunk.original_session()?)?;
        let context = cache.retained_context(binding, chunk.context()?)?;
        let entry = cache.qsa(binding, layer.get())?;
        let index = chunk.micro_row_index(local)?;
        chunk.validate_attention_input(index, layer, self.source)?;
        let (token, pos) = chunk.row_ids(index)?;
        self.source.identity().validate(token, pos, layer)?;
        self.source.validate_origin(&binding.identity(), GrRole::Attention(layer.get()))?;
        if !self.binding.matches(&binding.identity())
            || self.layer != layer
            || !std::ptr::eq(context, self.context)
            || !Rc::ptr_eq(&entry.weights, &self.provider)
        {
            return Err(Error::IdentityMismatch);
        }
        let i = ROLES.iter().position(|r| *r == role).ok_or(Error::IdentityMismatch)?;
        let values = self.values[i].as_ref().ok_or(Error::IdentityMismatch)?;
        validate_values(values, WIDTHS[i])?;
        self.values[i].take().ok_or(Error::IdentityMismatch)
    }
    pub(super) fn take(
        &mut self,
        binding: &ModelBinding,
        cache: &DenseWeightCache<'_>,
        txn: &QwenStepTxn<'_, '_>,
        layer: LayerId,
        input: &ResidualReady,
        role: QsaMatrixRole,
    ) -> Result<Box<[f32]>> {
        self.validate(binding, cache, txn, layer, input)?;
        let i = ROLES.iter().position(|r| *r == role).ok_or(Error::IdentityMismatch)?;
        self.values[i].take().ok_or(Error::IdentityMismatch)
    }
}
#[allow(clippy::too_many_arguments)] // Genuine chunk and separately admitted fixed native owners.
pub(super) fn project<'source, 'ctx>(
    binding: &ModelBinding,
    cache: &DenseWeightCache<'ctx>,
    chunk: &QwenChunkTxn<'_, '_>,
    layer: LayerId,
    inputs: &[&'source ResidualReady],
    owner: &mut QsaNativeBatchWorkspace<'ctx>,
    workspace: &mut NativeBatchWorkspace<'ctx>,
) -> Result<Vec<NativeProjectionRow<'source, 'ctx>>> {
    let context = cache.retained_context(binding, chunk.context()?)?;
    let origin = chunk.original_session()?.target_origin()?;
    let t = inputs.len();
    if t == 0 || t > owner.capacity() || t != chunk.micro_len()? {
        return Err(Error::InvalidDimension);
    }
    check_inputs(binding, chunk, layer, inputs)?;
    let entry = cache.qsa(binding, layer.get())?;
    let batches = project_batches(cache, entry, inputs, owner, workspace)?;
    split_rows((binding, context, &origin, layer), inputs, &entry.weights, &batches)
}
/// Every input is the chunk's own attention row, finite, distinct and in consecutive positions.
fn check_inputs(
    binding: &ModelBinding,
    chunk: &QwenChunkTxn<'_, '_>,
    layer: LayerId,
    inputs: &[&ResidualReady],
) -> Result<()> {
    for (local, input) in inputs.iter().enumerate() {
        let index = chunk.micro_row_index(local)?;
        chunk.validate_attention_input(index, layer, input)?;
        let (token, pos) = chunk.row_ids(index)?;
        input.identity().validate(token, pos, layer)?;
        input.validate_origin(&binding.identity(), GrRole::Attention(layer.get()))?;
        validate_values(input.mixed(), 2560)?;
        if inputs[..local].iter().any(|prior| std::ptr::eq(*prior, *input)) {
            return Err(Error::IdentityMismatch);
        }
        if local > 0 && inputs[local - 1].identity().position().get().checked_add(1) != Some(pos.get()) {
            return Err(Error::InvalidPosition);
        }
    }
    Ok(())
}
/// The five whole-batch projections of the rows, each checked finite.
fn project_batches<'ctx>(
    cache: &DenseWeightCache<'ctx>,
    entry: &QsaResident,
    inputs: &[&ResidualReady],
    owner: &mut QsaNativeBatchWorkspace<'ctx>,
    workspace: &mut NativeBatchWorkspace<'ctx>,
) -> Result<[Box<[f32]>; 5]> {
    let t = inputs.len();
    check_shapes(entry)?;
    let (weights, kinds) = retained_matrices(cache, entry)?;
    let mut mixed = Vec::new();
    mixed.try_reserve_exact(t * 2560).map_err(|_| Error::InputAllocation)?;
    for input in inputs {
        mixed.extend_from_slice(input.mixed());
    }
    let kinds = [native(kinds[0])?, native(kinds[1])?, native(kinds[2])?];
    let output = owner.project_inputs(t, &mixed, weights, kinds, workspace).map_err(native_error)?;
    let batches = [output.k, output.v, output.q, output.index_k, output.index_q];
    for (values, n) in batches.iter().zip(WIDTHS) {
        validate_values(values, t * n)?;
    }
    Ok(batches)
}
fn check_shapes(entry: &QsaResident) -> Result<()> {
    for (role, n) in ROLES.into_iter().zip(WIDTHS) {
        if entry.weights.shape(role) != (2560, n) {
            return Err(Error::InvalidDimension);
        }
    }
    Ok(())
}
/// All Original need() weights are genuine retained whole matrices: (K V Q IndexK IndexQ, kinds of K V Q).
fn retained_matrices<'c, 'ctx>(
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
fn split_rows<'source, 'ctx>(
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
fn row_values(batches: &[Box<[f32]>; 5], local: usize) -> Result<[Option<Box<[f32]>>; 5]> {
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
pub(super) struct NativeOutRow<'ctx> {
    binding: BindingIdentity,
    identity: super::contract::TokenLayer,
    context: &'ctx Context<'ctx>,
    values: Box<[f32]>,
}
impl NativeOutRow<'_> {
    pub(super) fn take(
        self,
        binding: &BindingIdentity,
        identity: super::contract::TokenLayer,
        context: &Context<'_>,
    ) -> Result<Box<[f32]>> {
        if !self.binding.matches(binding) || self.identity != identity || !std::ptr::eq(self.context, context) {
            return Err(Error::IdentityMismatch);
        }
        validate_values(&self.values, 2560)?;
        Ok(self.values)
    }
}
#[allow(clippy::too_many_arguments)] // Actual attention producers and current chunk fence.
pub(super) fn project_out<'ctx>(
    binding: &ModelBinding,
    cache: &DenseWeightCache<'ctx>,
    chunk: &QwenChunkTxn<'_, '_>,
    layer: LayerId,
    rows: &[super::qsa_attention::NativeAttended<'_, 'ctx>],
    proofs: &[super::session::chunk::PreparedLayerRow],
    owner: &mut QsaNativeBatchWorkspace<'ctx>,
    workspace: &mut NativeBatchWorkspace<'ctx>,
) -> Result<Vec<super::qsa_attention::QsaReady>> {
    let context = cache.retained_context(binding, chunk.context()?)?;
    let t = rows.len();
    if t == 0 || t > owner.capacity() || t != chunk.micro_len()? || proofs.len() != t {
        return Err(Error::InvalidDimension);
    }
    let entry = cache.qsa(binding, layer.get())?;
    let (attended, gates) = gather_rows(binding, cache, (chunk, layer), (rows, proofs), context)?;
    let output = project_rows(cache, entry, (&attended, &gates), owner, workspace)?;
    ready_rows(binding, cache, (chunk, layer), (rows, proofs), (context, &output))
}
/// The Out projection of all gathered rows, checked finite.
fn project_rows<'ctx>(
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
    let output = owner.project_out(t, attended, gates, weight, native(kind)?, workspace).map_err(native_error)?;
    validate_values(&output, t * 2560)?;
    Ok(output)
}
/// The attended values and gates of every validated row, back to back.
fn gather_rows<'ctx>(
    binding: &ModelBinding,
    cache: &DenseWeightCache<'ctx>,
    (chunk, layer): (&QwenChunkTxn<'_, '_>, LayerId),
    (rows, proofs): (&[super::qsa_attention::NativeAttended<'_, 'ctx>], &[super::session::chunk::PreparedLayerRow]),
    context: &Context<'_>,
) -> Result<(Vec<f32>, Vec<f32>)> {
    let t = rows.len();
    let mut attended = Vec::new();
    let mut gates = Vec::new();
    attended.try_reserve_exact(t * 6144).map_err(|_| Error::InputAllocation)?;
    gates.try_reserve_exact(t * 6144).map_err(|_| Error::InputAllocation)?;
    for (local, row) in rows.iter().enumerate() {
        row.validate(binding, cache, chunk, layer, local, context, &proofs[local])?;
        attended.extend_from_slice(row.values());
        gates.extend_from_slice(row.gate());
    }
    Ok((attended, gates))
}
/// Each row re-validated, then given back its own slice of the Out projection.
fn ready_rows<'ctx>(
    binding: &ModelBinding,
    cache: &DenseWeightCache<'ctx>,
    (chunk, layer): (&QwenChunkTxn<'_, '_>, LayerId),
    (rows, proofs): (&[super::qsa_attention::NativeAttended<'_, 'ctx>], &[super::session::chunk::PreparedLayerRow]),
    (context, output): (&'ctx Context<'ctx>, &[f32]),
) -> Result<Vec<super::qsa_attention::QsaReady>> {
    let t = rows.len();
    let mut ready = Vec::new();
    ready.try_reserve_exact(t).map_err(|_| Error::InputAllocation)?;
    for (local, row) in rows.iter().enumerate() {
        row.validate(binding, cache, chunk, layer, local, context, &proofs[local])?;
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
