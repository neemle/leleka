//! Genuine current prompt QSA over one affine physical arena. Canonical INT8
//! snapshots/index prefixes are the actual completed driver products; no host
//! residual or query/selection certificate is fabricated.
use super::super::dense_weight_cache::QsaResident;
use super::super::qsa_attention::PromptDevices;
use super::super::qsa_prompt_index::PromptChunkOwners;
use super::super::session::{TargetStepOrigin, chunk::QwenChunkTxn};
use super::{
    Bf16ProjectionShape, BindingIdentity, BlockQuery, Cell, Context, DenseFormat, DenseWeightCache, DeviceBuffer,
    Directory, DriverError, Error, GrRole, InputBindingError, LayerId, ModelBinding, Position, ProjectionKind,
    ProjectionSources, ProjectionSpec, Q5KProjectionShape, Q6KProjectionShape, QsaAttendBuffers, QsaGated,
    QsaIndexKeyCache, QsaInputLease, QsaInputScratch, QsaLayerProjection, QsaMatrixKind, QsaMatrixLayout,
    QsaMatrixRole, QsaOwner, QsaPending, QsaPrior, QsaSelectedCache, QsaSelectionRequest, QsaWeights, QwenStepTxn, Rc,
    ResidualReady, Result, Stage, TokenLayer, allocate, context, download, driver_error, project,
    project_scratch_out_numeric, upload, validate_values,
};
use crate::qwen_forward::prompt_device_rows::PromptWeights;
use leleka_cuda_driver::{
    CompletedQsaKvAppend, NativeBatchWorkspace, OriginalDeviceBlock, OriginalDeviceGrRead, OriginalQsaDeviceSelection,
    OriginalQsaPromptDevice, OriginalQsaPromptWeights, QsaChunkPrior, QsaIndexPrior, QsaKvAppendTarget, QsaNativeKind,
    QsaNativeWeight, QsaPromptIndexState, QsaPromptKv,
};
const ROLES: [QsaMatrixRole; 6] = [
    QsaMatrixRole::K,
    QsaMatrixRole::V,
    QsaMatrixRole::Q,
    QsaMatrixRole::IndexK,
    QsaMatrixRole::IndexQ,
    QsaMatrixRole::Out,
];
fn native(kind: QsaMatrixKind) -> Result<QsaNativeKind> {
    Ok(match kind {
        QsaMatrixKind::Q4K => QsaNativeKind::Q4K,
        QsaMatrixKind::Q5K => QsaNativeKind::Q5K,
        QsaMatrixKind::Q6K => QsaNativeKind::Q6K,
        QsaMatrixKind::Iq4Xs => QsaNativeKind::Iq4Xs,
        QsaMatrixKind::Bf16 => return Err(Error::Unsupported(Stage::QsaIndex)),
    })
}
fn device_error(e: DriverError) -> Error {
    match e {
        DriverError::NonFiniteMmqOutput(_) => Error::NonFinite,
        other => driver_error(other),
    }
}
pub(in crate::qwen_forward) struct PromptDeviceQsaSelection<'lease, 'arena, 'loan, 'ctx> {
    binding: BindingIdentity,
    origin: TargetStepOrigin,
    context: &'ctx Context<'ctx>,
    layer: LayerId,
    prior: QsaPrior,
    provider: Rc<QsaWeights>,
    identities: Vec<TokenLayer>,
    selected: OriginalQsaDeviceSelection<'lease, 'arena, 'loan, 'ctx>,
}
pub(in crate::qwen_forward) struct PromptDeviceQsaState<'ctx> {
    binding: BindingIdentity,
    origin: TargetStepOrigin,
    context: &'ctx Context<'ctx>,
    layer: LayerId,
    prior: QsaPrior,
    provider: Rc<QsaWeights>,
    identities: Vec<TokenLayer>,
    index: QsaPromptIndexState,
    kv: CompletedQsaKvAppend,
}
fn prompt_identities(
    chunk: &QwenChunkTxn<'_, '_>,
    prior: &QsaPrior,
    layer: LayerId,
    t: usize,
) -> Result<Vec<TokenLayer>> {
    let mut identities = Vec::new();
    identities.try_reserve_exact(t).map_err(|_| Error::InputAllocation)?;
    let first = prior.next_position();
    for local in 0..t {
        let index = chunk.micro_row_index(local)?;
        let (token, pos) = chunk.row_ids(index)?;
        if pos.get() != first.checked_add(local as u64).ok_or(Error::Overflow)? {
            return Err(Error::InvalidPosition);
        }
        identities.push(TokenLayer::new(token, pos, layer));
    }
    Ok(identities)
}
fn check_prompt_shapes(entry: &QsaResident) -> Result<()> {
    for (role, n, k) in [
        (QsaMatrixRole::K, 512, 2560),
        (QsaMatrixRole::V, 512, 2560),
        (QsaMatrixRole::Q, 12288, 2560),
        (QsaMatrixRole::IndexK, 128, 2560),
        (QsaMatrixRole::IndexQ, 512, 2560),
        (QsaMatrixRole::Out, 2560, 6144),
    ] {
        if entry.weights.shape(role) != (k, n) {
            return Err(Error::InvalidDimension);
        }
    }
    Ok(())
}
/// The six projection buffers (K, V, Q, IndexK, IndexQ, Out) and the kinds of K, V, Q, Out.
type PromptProjections<'a, 'ctx> = ([&'a DeviceBuffer<'ctx>; 6], [QsaMatrixKind; 4]);
fn prompt_projections<'a, 'ctx>(
    cache: &'a DenseWeightCache<'ctx>,
    entry: &QsaResident,
) -> Result<PromptProjections<'a, 'ctx>> {
    let (k, kk) = cache.qsa_matrix(entry, ROLES[0])?;
    let (v, vk) = cache.qsa_matrix(entry, ROLES[1])?;
    let (q, qk) = cache.qsa_matrix(entry, ROLES[2])?;
    let (ik, ikk) = cache.qsa_matrix(entry, ROLES[3])?;
    let (iq, iqk) = cache.qsa_matrix(entry, ROLES[4])?;
    let (out, ok) = cache.qsa_matrix(entry, ROLES[5])?;
    if ikk != QsaMatrixKind::Bf16 || iqk != QsaMatrixKind::Bf16 {
        return Err(Error::Unsupported(Stage::QsaIndex));
    }
    Ok(([k, v, q, ik, iq, out], [kk, vk, qk, ok]))
}
/// The lineage and shape guards of `prepare_prompt_device`: the weights lineage, the prior and the micro row count.
fn prompt_context<'ctx>(
    binding: &ModelBinding,
    cache: &DenseWeightCache<'ctx>,
    chunk: &QwenChunkTxn<'_, '_>,
    (layer, prior): (LayerId, &QsaPrior),
    read: &OriginalDeviceGrRead<'_, '_, 'ctx>,
) -> Result<&'ctx Context<'ctx>> {
    let context = cache.retained_context(binding, chunk.context()?)?;
    cache.validate(binding)?;
    chunk.validate_prompt_qsa_prior(layer, prior)?;
    let t = read.rows();
    if t == 0 || t != chunk.micro_len()? || !read.context_matches(context) {
        return Err(Error::IdentityMismatch);
    }
    Ok(context)
}
/// The guards of `prepare_prompt_device` before any device work: the weights lineage, the step origin and one
/// identity per micro row.
fn prompt_guards<'c, 'ctx>(
    binding: &ModelBinding,
    cache: &'c DenseWeightCache<'ctx>,
    chunk: &QwenChunkTxn<'_, '_>,
    (layer, prior): (LayerId, &QsaPrior),
    read: &OriginalDeviceGrRead<'_, '_, 'ctx>,
) -> Result<(&'ctx Context<'ctx>, &'c QsaResident, TargetStepOrigin, Vec<TokenLayer>)> {
    let context = prompt_context(binding, cache, chunk, (layer, prior), read)?;
    let t = read.rows();
    let entry = cache.qsa(binding, layer.get())?;
    let origin = chunk.original_session()?.target_origin()?;
    Ok((context, entry, origin, prompt_identities(chunk, prior, layer, t)?))
}
/// The device selection over the prior's native index image with the layer's projection weights.
fn prompt_select<'lease, 'arena, 'loan, 'ctx>(
    cache: &DenseWeightCache<'ctx>,
    entry: &QsaResident,
    prior: &QsaPrior,
    producer: &'lease mut OriginalQsaPromptDevice<'ctx>,
    (read, workspace): (OriginalDeviceGrRead<'arena, 'loan, 'ctx>, &mut NativeBatchWorkspace<'ctx>),
) -> Result<OriginalQsaDeviceSelection<'lease, 'arena, 'loan, 'ctx>> {
    let first = prior.next_position();
    check_prompt_shapes(entry)?;
    let (projections, [kk, vk, qk, ok]) = prompt_projections(cache, entry)?;
    let (pooled, tail, dead) = prior.native_index_image()?;
    let norms = cache.qsa_norms(entry)?;
    let start = u32::try_from(first).map_err(|_| Error::InvalidPosition)?;
    let kinds = [native(kk)?, native(vk)?, native(qk)?, native(ok)?];
    let image = QsaIndexPrior { pooled: &pooled, tail: &tail, dead: &dead };
    producer
        .prepare(
            read,
            workspace,
            QsaChunkPrior { first_position: start, image },
            OriginalQsaPromptWeights { projections, kinds, norms },
        )
        .map_err(device_error)
}
/// The prompt device producer and the native batch workspace a prompt selection runs on.
pub(in crate::qwen_forward) struct PromptSelectionDevices<'lease, 'a, 'ctx> {
    pub(in crate::qwen_forward) producer: &'lease mut OriginalQsaPromptDevice<'ctx>,
    pub(in crate::qwen_forward) workspace: &'a mut NativeBatchWorkspace<'ctx>,
}
/// The prompt QSA selection of the micro rows `read` on the device, after the guards of the chunk `owners` hold.
pub(in crate::qwen_forward) fn prepare_prompt_device<'lease, 'arena, 'loan, 'ctx>(
    owners: PromptChunkOwners<'_, 'ctx, '_, '_>,
    (layer, prior): (LayerId, &QsaPrior),
    read: OriginalDeviceGrRead<'arena, 'loan, 'ctx>,
    devices: PromptSelectionDevices<'lease, '_, 'ctx>,
) -> Result<PromptDeviceQsaSelection<'lease, 'arena, 'loan, 'ctx>> {
    let PromptChunkOwners { binding, cache, chunk } = owners;
    let PromptSelectionDevices { producer, workspace } = devices;
    let (context, entry, origin, identities) = prompt_guards(binding, cache, chunk, (layer, prior), &read)?;
    let selected = prompt_select(cache, entry, prior, producer, (read, workspace))?;
    chunk.validate_prompt_qsa_prior(layer, prior)?;
    cache.validate(binding)?;
    origin.validate(chunk.original_session()?)?;
    Ok(PromptDeviceQsaSelection {
        binding: binding.identity(),
        origin,
        context,
        layer,
        prior: prior.clone(),
        provider: entry.weights.clone(),
        identities,
        selected,
    })
}
impl<'lease, 'arena, 'loan, 'ctx> PromptDeviceQsaSelection<'lease, 'arena, 'loan, 'ctx> {
    fn check_lineage(
        &self,
        binding: &ModelBinding,
        cache: &DenseWeightCache<'ctx>,
        chunk: &QwenChunkTxn<'_, '_>,
    ) -> Result<()> {
        self.origin.validate(chunk.original_session()?)?;
        chunk.validate_prompt_qsa_prior(self.layer, &self.prior)?;
        cache.validate(binding)
    }
    fn check_identity(&self, binding: &ModelBinding, context: &Context<'ctx>, entry: &QsaResident) -> Result<()> {
        if !self.binding.matches(&binding.identity())
            || !std::ptr::eq(context, self.context)
            || !Rc::ptr_eq(&entry.weights, &self.provider)
            || self.selected.rows() != self.identities.len()
        {
            return Err(Error::IdentityMismatch);
        }
        Ok(())
    }
    fn check_inputs<'c>(
        &self,
        binding: &ModelBinding,
        cache: &'c DenseWeightCache<'ctx>,
        chunk: &QwenChunkTxn<'_, '_>,
    ) -> Result<(&'ctx Context<'ctx>, &'c DeviceBuffer<'ctx>, QsaMatrixKind)> {
        self.check_lineage(binding, cache, chunk)?;
        let context = cache.retained_context(binding, chunk.context()?)?;
        let entry = cache.qsa(binding, self.layer.get())?;
        self.check_identity(binding, context, entry)?;
        check_rows(&self.identities, self.layer, chunk)?;
        let (out, kind) = cache.qsa_matrix(entry, QsaMatrixRole::Out)?;
        Ok((context, out, kind))
    }
    pub(in crate::qwen_forward) fn complete(
        self,
        owners: PromptChunkOwners<'_, 'ctx, '_, '_>,
        devices: PromptDevices<'_, 'ctx>,
    ) -> Result<(OriginalDeviceBlock<'arena, 'loan, 'ctx>, PromptDeviceQsaState<'ctx>)> {
        let PromptChunkOwners { binding: model, cache, chunk } = owners;
        let PromptDevices { kv, stage, attention, workspace } = devices;
        let (ctx, out, kind) = self.check_inputs(model, cache, chunk)?;
        let Self { binding, origin, context, layer, prior, provider, identities, selected } = self;
        let snapshot = prior.native_snapshot(kv)?;
        let target = QsaKvAppendTarget { kv, stage, prior: snapshot };
        let out = QsaNativeWeight { buffer: out, kind: native(kind)? };
        let (block, index, appended) = selected.complete(workspace, target, attention, out).map_err(device_error)?;
        let state =
            PromptDeviceQsaState { binding, origin, context, layer, prior, provider, identities, index, kv: appended };
        state.recheck(model, cache, chunk, ctx)?;
        Ok((block, state))
    }
}
fn check_rows(identities: &[TokenLayer], layer: LayerId, chunk: &QwenChunkTxn<'_, '_>) -> Result<()> {
    for (local, id) in identities.iter().enumerate() {
        let (token, pos) = chunk.row_ids(chunk.micro_row_index(local)?)?;
        id.validate(token, pos, layer)?;
    }
    Ok(())
}
impl PromptDeviceQsaState<'_> {
    /// The guards after the device completed: the lineage, the step origin and every row identity still hold.
    fn recheck(
        &self,
        binding: &ModelBinding,
        cache: &DenseWeightCache<'_>,
        chunk: &QwenChunkTxn<'_, '_>,
        context: &Context<'_>,
    ) -> Result<()> {
        cache.validate(binding)?;
        cache.retained_context(binding, context)?;
        self.origin.validate(chunk.original_session()?)?;
        chunk.validate_prompt_qsa_prior(self.layer, &self.prior)?;
        check_rows(&self.identities, self.layer, chunk)
    }
    fn check_txn_identity(
        &self,
        binding: &ModelBinding,
        cache: &DenseWeightCache<'_>,
        txn: &super::super::session::QwenStepTxn<'_, '_>,
    ) -> Result<()> {
        let context = cache.retained_context(binding, txn.cuda_context()?)?;
        let entry = cache.qsa(binding, self.layer.get())?;
        if !self.binding.matches(&binding.identity())
            || !std::ptr::eq(context, self.context)
            || !Rc::ptr_eq(&entry.weights, &self.provider)
        {
            return Err(Error::IdentityMismatch);
        }
        Ok(())
    }
    /// The local row index of the transaction inside the prompt and the identity recorded for it.
    fn txn_row(&self, txn: &super::super::session::QwenStepTxn<'_, '_>) -> Result<(usize, TokenLayer)> {
        let local = txn.position().get().checked_sub(self.prior.next_position()).ok_or(Error::InvalidPosition)?;
        let local = usize::try_from(local).map_err(|_| Error::InvalidPosition)?;
        let id = *self.identities.get(local).ok_or(Error::InvalidPosition)?;
        id.validate(txn.token(), txn.position(), self.layer)?;
        txn.validate_input(id.token(), id.position())?;
        Ok((local, id))
    }
    /// Genuine chronological current transaction, true previous native prior,
    /// actual prefix after this row and actual completed INT8 snapshot. The
    /// whole final state is never relabelled as an earlier row's state.
    pub(in crate::qwen_forward) fn pending_for_txn(
        &self,
        weights: PromptWeights<'_, '_>,
        txn: &super::super::session::QwenStepTxn<'_, '_>,
        prior: &QsaPrior,
        kv: &QsaPromptKv<'_>,
    ) -> Result<QsaPending> {
        let PromptWeights { binding, dense: cache } = weights;
        txn.validate_binding(&binding.identity())?;
        txn.validate_projection_branch(&self.origin)?;
        txn.validate_qsa_prior(prior, self.layer)?;
        self.check_txn_identity(binding, cache, txn)?;
        let (local, id) = self.txn_row(txn)?;
        let snapshot = self.kv.snapshot_after(local).map_err(device_error)?;
        let prefix = self.index.completed_prefix((local + 1) as u32).map_err(device_error)?;
        QsaPending::from_prompt_completion(prior, id, snapshot, prefix, kv)
    }
}

pub(in crate::qwen_forward) mod resident_device;
