//! One row of the native QSA prompt projections: the five projections (K, V, Q, index K, index Q) of a whole
//! micro-batch, split into per-row capabilities. Every row is checked as the chunk's own attention row, finite,
//! at consecutive positions.

use super::{
    AttentionRow, ChunkAttentionSlot, Context, DenseWeightCache, Error, GrRole, LayerId, ModelBinding,
    NativeBatchWorkspace, NativeProjectionRow, NativeQsaDevices, PromptWeights, QsaInputWeights, QsaMatrixKind,
    QsaMatrixRole, QsaNativeBatchWorkspace, QsaNativeKind, QsaResident, QsaWeights, QwenChunkTxn, QwenStepTxn, ROLES,
    Rc, ResidualReady, Result, Stage, TargetStepOrigin, WIDTHS, check_batches, check_shapes, concat_mixed,
    retained_matrices, split_rows, validate_values,
};

pub(super) fn native_error(error: leleka_cuda_driver::Error) -> Error {
    match error {
        leleka_cuda_driver::Error::NonFiniteMmqOutput(_) => Error::NonFinite,
        other => super::super::qsa_index::driver_error(other),
    }
}
pub(super) fn native(kind: QsaMatrixKind) -> Result<QsaNativeKind> {
    Ok(match kind {
        QsaMatrixKind::Q4K => QsaNativeKind::Q4K,
        QsaMatrixKind::Q5K => QsaNativeKind::Q5K,
        QsaMatrixKind::Q6K => QsaNativeKind::Q6K,
        QsaMatrixKind::Iq4Xs => QsaNativeKind::Iq4Xs,
        QsaMatrixKind::Bf16 | QsaMatrixKind::Q8_0 => return Err(Error::Unsupported(Stage::QsaIndex)),
    })
}
impl<'source> NativeProjectionRow<'source, '_> {
    pub(in super::super) fn validate(
        &self,
        weights: PromptWeights<'_, '_>,
        txn: &QwenStepTxn<'_, '_>,
        row: AttentionRow<'_>,
    ) -> Result<()> {
        let PromptWeights { binding, dense: cache } = weights;
        let AttentionRow { layer, input } = row;
        txn.validate_projection_branch(&self.origin)?;
        txn.validate_input(input.identity().token(), input.identity().position())?;
        let context = txn.cuda_context()?;
        cache.retained_context(binding, context)?;
        let entry = cache.qsa(binding, layer.get())?;
        if !self.same_row(binding, context, (layer, input), &entry.weights) {
            return Err(Error::IdentityMismatch);
        }
        input.validate_origin(&binding.identity(), GrRole::Attention(layer.get()))?;
        self.check_values()
    }
    pub(super) fn same_row(
        &self,
        binding: &ModelBinding,
        context: &Context<'_>,
        (layer, input): (LayerId, &ResidualReady),
        provider: &Rc<QsaWeights>,
    ) -> bool {
        self.binding.matches(&binding.identity())
            && std::ptr::eq(self.context, context)
            && self.layer == layer
            && std::ptr::eq(self.source, input)
            && self.source.identity() == input.identity()
            && Rc::ptr_eq(&self.provider, provider)
    }
    /// The projections still held are finite and of their widths.
    pub(super) fn check_values(&self) -> Result<()> {
        for (values, n) in self.values.iter().zip(WIDTHS) {
            if let Some(values) = values {
                validate_values(values, n)?;
            }
        }
        Ok(())
    }
    pub(in super::super) fn validate_fresh(
        &self,
        weights: PromptWeights<'_, '_>,
        txn: &QwenStepTxn<'_, '_>,
        row: AttentionRow<'_>,
    ) -> Result<()> {
        self.validate(weights, txn, row)?;
        if self.values.iter().any(Option::is_none) {
            return Err(Error::IdentityMismatch);
        }
        Ok(())
    }
    pub(in super::super) fn source(&self) -> &'source ResidualReady {
        self.source
    }
    pub(in super::super) fn attend_origin(
        &self,
        weights: PromptWeights<'_, '_>,
        txn: &QwenStepTxn<'_, '_>,
        layer: LayerId,
        identity: super::super::contract::TokenLayer,
    ) -> Result<TargetStepOrigin> {
        self.validate(weights, txn, AttentionRow { layer, input: self.source })?;
        if identity != self.source.identity() {
            return Err(Error::IdentityMismatch);
        }
        Ok(self.origin.clone())
    }
    pub(in super::super) fn take_prompt(
        &mut self,
        weights: PromptWeights<'_, '_>,
        chunk: &QwenChunkTxn<'_, '_>,
        slot: ChunkAttentionSlot,
        role: QsaMatrixRole,
    ) -> Result<Box<[f32]>> {
        let PromptWeights { binding, dense: cache } = weights;
        let ChunkAttentionSlot { layer, local } = slot;
        self.origin.validate(chunk.original_session()?)?;
        let context = cache.retained_context(binding, chunk.context()?)?;
        let entry = cache.qsa(binding, layer.get())?;
        self.check_prompt_source(binding, chunk, (layer, local))?;
        if !self.owns_prompt(binding, context, (layer, &entry.weights)) {
            return Err(Error::IdentityMismatch);
        }
        self.take_checked(role)
    }
    pub(super) fn owns_prompt(
        &self,
        binding: &ModelBinding,
        context: &Context<'_>,
        (layer, provider): (LayerId, &Rc<QsaWeights>),
    ) -> bool {
        self.binding.matches(&binding.identity())
            && self.layer == layer
            && std::ptr::eq(context, self.context)
            && Rc::ptr_eq(provider, &self.provider)
    }
    /// The source is the chunk's own attention row `local` of the layer, in its origin.
    pub(super) fn check_prompt_source(
        &self,
        binding: &ModelBinding,
        chunk: &QwenChunkTxn<'_, '_>,
        (layer, local): (LayerId, usize),
    ) -> Result<()> {
        let index = chunk.micro_row_index(local)?;
        chunk.validate_attention_input(index, layer, self.source)?;
        let (token, pos) = chunk.row_ids(index)?;
        self.source.identity().validate(token, pos, layer)?;
        self.source.validate_origin(&binding.identity(), GrRole::Attention(layer.get()))
    }
    /// The role's projection, checked finite, handed out once.
    pub(super) fn take_checked(&mut self, role: QsaMatrixRole) -> Result<Box<[f32]>> {
        let i = ROLES.iter().position(|r| *r == role).ok_or(Error::IdentityMismatch)?;
        let values = self.values[i].as_ref().ok_or(Error::IdentityMismatch)?;
        validate_values(values, WIDTHS[i])?;
        self.values[i].take().ok_or(Error::IdentityMismatch)
    }
    pub(in super::super) fn take(
        &mut self,
        weights: PromptWeights<'_, '_>,
        txn: &QwenStepTxn<'_, '_>,
        row: AttentionRow<'_>,
        role: QsaMatrixRole,
    ) -> Result<Box<[f32]>> {
        self.validate(weights, txn, row)?;
        let i = ROLES.iter().position(|r| *r == role).ok_or(Error::IdentityMismatch)?;
        self.values[i].take().ok_or(Error::IdentityMismatch)
    }
}
/// Genuine chunk and separately admitted fixed native owners.
pub(in super::super) fn project<'source, 'ctx>(
    weights: PromptWeights<'_, 'ctx>,
    chunk: &QwenChunkTxn<'_, '_>,
    layer: LayerId,
    inputs: &[&'source ResidualReady],
    devices: NativeQsaDevices<'_, 'ctx>,
) -> Result<Vec<NativeProjectionRow<'source, 'ctx>>> {
    let PromptWeights { binding, dense: cache } = weights;
    let NativeQsaDevices { owner, workspace } = devices;
    let (context, origin) = chunk_owners(binding, cache, chunk)?;
    check_batch(inputs.len(), owner.capacity(), chunk)?;
    check_inputs(binding, chunk, layer, inputs)?;
    let entry = cache.qsa(binding, layer.get())?;
    let batches = project_batches(cache, entry, inputs, owner, workspace)?;
    split_rows((binding, context, &origin, layer), inputs, &entry.weights, &batches)
}
/// The context the cache retains for the chunk, and the origin of the chunk's target step.
pub(super) fn chunk_owners<'ctx>(
    binding: &ModelBinding,
    cache: &DenseWeightCache<'ctx>,
    chunk: &QwenChunkTxn<'_, '_>,
) -> Result<(&'ctx Context<'ctx>, TargetStepOrigin)> {
    let context = cache.retained_context(binding, chunk.context()?)?;
    let origin = chunk.original_session()?.target_origin()?;
    Ok((context, origin))
}
/// The batch has rows, fits the owner and is exactly the chunk's micro batch.
pub(super) fn check_batch(t: usize, capacity: usize, chunk: &QwenChunkTxn<'_, '_>) -> Result<()> {
    if t == 0 || t > capacity || t != chunk.micro_len()? {
        return Err(Error::InvalidDimension);
    }
    Ok(())
}
/// Every input is the chunk's own attention row, finite, distinct and in consecutive positions.
pub(super) fn check_inputs(
    binding: &ModelBinding,
    chunk: &QwenChunkTxn<'_, '_>,
    layer: LayerId,
    inputs: &[&ResidualReady],
) -> Result<()> {
    for local in 0..inputs.len() {
        check_input(binding, chunk, layer, (inputs, local))?;
    }
    Ok(())
}
pub(super) fn check_input(
    binding: &ModelBinding,
    chunk: &QwenChunkTxn<'_, '_>,
    layer: LayerId,
    (inputs, local): (&[&ResidualReady], usize),
) -> Result<()> {
    let input = inputs[local];
    let index = chunk.micro_row_index(local)?;
    chunk.validate_attention_input(index, layer, input)?;
    let (token, pos) = chunk.row_ids(index)?;
    input.identity().validate(token, pos, layer)?;
    input.validate_origin(&binding.identity(), GrRole::Attention(layer.get()))?;
    validate_values(input.mixed(), 2560)?;
    if inputs[..local].iter().any(|prior| std::ptr::eq(*prior, input)) {
        return Err(Error::IdentityMismatch);
    }
    if local > 0 && inputs[local - 1].identity().position().get().checked_add(1) != Some(pos.get()) {
        return Err(Error::InvalidPosition);
    }
    Ok(())
}
/// The five whole-batch projections of the rows, each checked finite.
pub(super) fn project_batches<'ctx>(
    cache: &DenseWeightCache<'ctx>,
    entry: &QsaResident,
    inputs: &[&ResidualReady],
    owner: &mut QsaNativeBatchWorkspace<'ctx>,
    workspace: &mut NativeBatchWorkspace<'ctx>,
) -> Result<[Box<[f32]>; 5]> {
    let t = inputs.len();
    check_shapes(entry)?;
    let (weights, kinds) = retained_matrices(cache, entry)?;
    let mixed = concat_mixed(inputs)?;
    let kinds = [native(kinds[0])?, native(kinds[1])?, native(kinds[2])?];
    let output =
        owner.project_inputs(t, &mixed, QsaInputWeights { weights, kinds }, workspace).map_err(native_error)?;
    let batches = [output.k, output.v, output.q, output.index_k, output.index_q];
    check_batches(&batches, t)?;
    Ok(batches)
}
