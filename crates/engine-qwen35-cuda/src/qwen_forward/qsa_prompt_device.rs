//! Genuine current prompt QSA over one affine physical arena. Canonical INT8
//! snapshots/index prefixes are the actual completed driver products; no host
//! residual or query/selection certificate is fabricated.
use super::super::session::{TargetStepOrigin, chunk::QwenChunkTxn};
use super::*;
use leleka_cuda_driver::{
    CompletedQsaKvAppend, NativeBatchWorkspace, OriginalDeviceBlock, OriginalDeviceGrRead, OriginalQsaDeviceSelection,
    OriginalQsaPromptDevice, OriginalQsaPromptWeights, QsaNativeKind, QsaPromptAttention, QsaPromptIndexState,
    QsaPromptKv, QsaPromptStage,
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
#[allow(clippy::too_many_arguments)]
pub(in crate::qwen_forward) fn prepare_prompt_device<'lease, 'arena, 'loan, 'ctx>(
    binding: &ModelBinding,
    cache: &DenseWeightCache<'ctx>,
    chunk: &QwenChunkTxn<'_, '_>,
    layer: LayerId,
    prior: &QsaPrior,
    producer: &'lease mut OriginalQsaPromptDevice<'ctx>,
    read: OriginalDeviceGrRead<'arena, 'loan, 'ctx>,
    workspace: &mut NativeBatchWorkspace<'ctx>,
) -> Result<PromptDeviceQsaSelection<'lease, 'arena, 'loan, 'ctx>> {
    let context = cache.retained_context(binding, chunk.context()?)?;
    cache.validate(binding)?;
    chunk.validate_prompt_qsa_prior(layer, prior)?;
    let t = read.rows();
    if t == 0 || t != chunk.micro_len()? || !read.context_matches(context) {
        return Err(Error::IdentityMismatch);
    }
    let entry = cache.qsa(binding, layer.get())?;
    let origin = chunk.original_session()?.target_origin()?;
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
    let (k, kk) = cache.qsa_matrix(entry, ROLES[0])?;
    let (v, vk) = cache.qsa_matrix(entry, ROLES[1])?;
    let (q, qk) = cache.qsa_matrix(entry, ROLES[2])?;
    let (ik, ikk) = cache.qsa_matrix(entry, ROLES[3])?;
    let (iq, iqk) = cache.qsa_matrix(entry, ROLES[4])?;
    let (out, ok) = cache.qsa_matrix(entry, ROLES[5])?;
    if ikk != QsaMatrixKind::Bf16 || iqk != QsaMatrixKind::Bf16 {
        return Err(Error::Unsupported(Stage::QsaIndex));
    }
    let (pooled, tail, dead) = prior.native_index_image()?;
    let norms = cache.qsa_norms(entry)?;
    let selected = producer
        .prepare(
            read,
            workspace,
            u32::try_from(first).map_err(|_| Error::InvalidPosition)?,
            &pooled,
            &tail,
            &dead,
            OriginalQsaPromptWeights {
                projections: [k, v, q, ik, iq, out],
                kinds: [native(kk)?, native(vk)?, native(qk)?, native(ok)?],
                norms,
            },
        )
        .map_err(device_error)?;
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
    #[allow(clippy::too_many_arguments)]
    pub(in crate::qwen_forward) fn complete(
        self,
        binding: &ModelBinding,
        cache: &DenseWeightCache<'ctx>,
        chunk: &QwenChunkTxn<'_, '_>,
        workspace: &mut NativeBatchWorkspace<'ctx>,
        kv: &mut QsaPromptKv<'ctx>,
        stage: &mut QsaPromptStage<'ctx>,
        attention: &mut QsaPromptAttention<'ctx>,
    ) -> Result<(OriginalDeviceBlock<'arena, 'loan, 'ctx>, PromptDeviceQsaState<'ctx>)> {
        self.origin.validate(chunk.original_session()?)?;
        chunk.validate_prompt_qsa_prior(self.layer, &self.prior)?;
        cache.validate(binding)?;
        let context = cache.retained_context(binding, chunk.context()?)?;
        let entry = cache.qsa(binding, self.layer.get())?;
        if !self.binding.matches(&binding.identity())
            || !std::ptr::eq(context, self.context)
            || !Rc::ptr_eq(&entry.weights, &self.provider)
            || self.selected.rows() != self.identities.len()
        {
            return Err(Error::IdentityMismatch);
        }
        for (local, id) in self.identities.iter().enumerate() {
            let (token, pos) = chunk.row_ids(chunk.micro_row_index(local)?)?;
            id.validate(token, pos, self.layer)?;
        }
        let (out, kind) = cache.qsa_matrix(entry, QsaMatrixRole::Out)?;
        let snapshot = self.prior.native_snapshot(kv)?;
        let (block, index, appended) = self
            .selected
            .complete(workspace, kv, stage, snapshot, attention, out, native(kind)?)
            .map_err(device_error)?;
        cache.validate(binding)?;
        cache.retained_context(binding, context)?;
        self.origin.validate(chunk.original_session()?)?;
        chunk.validate_prompt_qsa_prior(self.layer, &self.prior)?;
        for (local, id) in self.identities.iter().enumerate() {
            let (token, pos) = chunk.row_ids(chunk.micro_row_index(local)?)?;
            id.validate(token, pos, self.layer)?;
        }
        Ok((
            block,
            PromptDeviceQsaState {
                binding: self.binding,
                origin: self.origin,
                context: self.context,
                layer: self.layer,
                prior: self.prior,
                provider: self.provider,
                identities: self.identities,
                index,
                kv: appended,
            },
        ))
    }
}
impl PromptDeviceQsaState<'_> {
    /// Genuine chronological current transaction, true previous native prior,
    /// actual prefix after this row and actual completed INT8 snapshot. The
    /// whole final state is never relabelled as an earlier row's state.
    pub(in crate::qwen_forward) fn pending_for_txn(
        &self,
        binding: &ModelBinding,
        cache: &DenseWeightCache<'_>,
        txn: &super::super::session::QwenStepTxn<'_, '_>,
        prior: &QsaPrior,
        kv: &QsaPromptKv<'_>,
    ) -> Result<QsaPending> {
        txn.validate_binding(&binding.identity())?;
        txn.validate_projection_branch(&self.origin)?;
        txn.validate_qsa_prior(prior, self.layer)?;
        let context = cache.retained_context(binding, txn.cuda_context()?)?;
        let entry = cache.qsa(binding, self.layer.get())?;
        if !self.binding.matches(&binding.identity())
            || !std::ptr::eq(context, self.context)
            || !Rc::ptr_eq(&entry.weights, &self.provider)
        {
            return Err(Error::IdentityMismatch);
        }
        let local = txn.position().get().checked_sub(self.prior.next_position()).ok_or(Error::InvalidPosition)?;
        let local = usize::try_from(local).map_err(|_| Error::InvalidPosition)?;
        let id = *self.identities.get(local).ok_or(Error::InvalidPosition)?;
        id.validate(txn.token(), txn.position(), self.layer)?;
        txn.validate_input(id.token(), id.position())?;
        let snapshot = self.kv.snapshot_after(local).map_err(device_error)?;
        let prefix = self.index.completed_prefix((local + 1) as u32).map_err(device_error)?;
        QsaPending::from_prompt_completion(prior, id, snapshot, prefix, kv)
    }
}

#[path = "qsa_resident_device.rs"]
pub(in crate::qwen_forward) mod resident_device;
