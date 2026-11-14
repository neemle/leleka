//! The attended row of native prompt QSA attention (`NativeAttended`) and the chunk batch that completes it
//! (`NativePromptAttentionBatch`). Rows are published to the causal session one at a time, never as a batch-final
//! relabel, and each is checked against its chunk, layer and transaction first.

#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
use super::super::qsa_index::QsaPending;
#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
use super::super::qsa_prompt_index::LayerResidual;
#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
use super::super::qsa_prompt_index::PromptChunkOwners;
use super::{
    Context, DenseWeightCache, Error, LayerId, ModelBinding, NativeAttended, NativePromptAttentionBatch, Q, QsaReady,
    QwenStepTxn, Rc, Result, TokenLayer, attention_driver_error, validate_values,
};
#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
use crate::qwen_forward::prompt_device_rows::PromptWeights;

#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
impl NativeAttended<'_, '_> {
    pub(in super::super) fn identity(&self) -> TokenLayer {
        self.identity
    }
    pub(in super::super) fn values(&self) -> &[f32] {
        &self.values
    }
    pub(in super::super) fn gate(&self) -> &[f32] {
        &self.gate
    }
    pub(in super::super) fn validate(
        &self,
        weights: PromptWeights<'_, '_>,
        position: ChunkLayer<'_, '_, '_>,
        row: ProvenRow<'_>,
        context: &Context<'_>,
    ) -> Result<()> {
        let PromptWeights { binding, dense: cache } = weights;
        let ChunkLayer { chunk, layer } = position;
        let ProvenRow { local, proof } = row;
        self.origin.validate_projection_branch(chunk.original_session()?)?;
        chunk.validate_prepared_attention_input(proof, self.source)?;
        cache.retained_context(binding, context)?;
        self.check_prompt_identity(chunk, local, layer)?;
        let entry = cache.qsa(binding, layer.get())?;
        if !self.binding.matches(&binding.identity())
            || !std::ptr::eq(self.context, context)
            || !Rc::ptr_eq(&self.provider, &entry.weights)
        {
            return Err(Error::IdentityMismatch);
        }
        self.validate_source_values(binding, layer)
    }
    /// The identity of the prompt row `local` of the chunk, checked against this attended row.
    fn check_prompt_identity(
        &self,
        chunk: &super::super::session::chunk::QwenChunkTxn<'_, '_>,
        local: usize,
        layer: LayerId,
    ) -> Result<()> {
        let (token, pos) = chunk.row_ids(chunk.micro_row_index(local)?)?;
        self.identity.validate(token, pos, layer)
    }
    /// The source row belongs to the attention layer, and the attended values and the gate are finite.
    fn validate_source_values(&self, binding: &ModelBinding, layer: LayerId) -> Result<()> {
        self.source.validate_origin(
            &binding.identity(),
            crate::model_binding::weight_binding::GrRole::Attention(layer.get()),
        )?;
        validate_values(&self.values, Q)?;
        validate_values(&self.gate, Q)
    }
    pub(in super::super) fn validate_for_txn(
        &self,
        binding: &ModelBinding,
        txn: &QwenStepTxn<'_, '_>,
        layer: LayerId,
    ) -> Result<()> {
        txn.validate_binding(&binding.identity())?;
        txn.validate_projection_branch(&self.origin)?;
        self.identity.validate(txn.token(), txn.position(), layer)?;
        if !self.binding.matches(&binding.identity())
            || !std::ptr::eq(self.context, txn.cuda_context()?)
            || self.source.identity() != self.identity
        {
            return Err(Error::IdentityMismatch);
        }
        self.source.validate_origin(
            &binding.identity(),
            crate::model_binding::weight_binding::GrRole::Attention(layer.get()),
        )?;
        validate_values(&self.values, Q)?;
        validate_values(&self.gate, Q)
    }
    pub(in super::super) fn ready(
        &self,
        binding: &ModelBinding,
        output: super::super::qsa_prefill_batch::NativeOutRow<'_>,
    ) -> Result<QsaReady> {
        if !self.binding.matches(&binding.identity()) {
            return Err(Error::IdentityMismatch);
        }
        let output = output.take(&binding.identity(), self.identity, self.context)?;
        Ok(QsaReady { identity: self.identity, binding: binding.identity(), output })
    }
}
#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
impl<'source, 'lease, 'ctx> NativePromptAttentionBatch<'source, 'lease, 'ctx> {
    pub(in super::super) fn complete(
        owners: PromptChunkOwners<'_, 'ctx, '_, '_>,
        layer: LayerId,
        index: super::super::qsa_prompt_index::PromptIndexBatch<'source, 'lease, 'ctx>,
        prior: &super::super::qsa_index::QsaPrior,
        mut devices: PromptDevices<'_, 'ctx>,
    ) -> Result<Self> {
        let PromptChunkOwners { binding, cache, chunk } = owners;
        let (context, origin) = Self::owner(binding, cache, chunk)?;
        chunk.validate_prompt_qsa_prior(layer, prior)?;
        let snapshot = prior.native_snapshot(devices.kv)?.clone();
        let t = index.rows();
        let append = devices.append(&index, owners, &snapshot)?;
        let values = devices.attend(&index, owners, &append)?;
        validate_values(&values, t * Q)?;
        chunk.validate_prompt_qsa_prior(layer, prior)?;
        let provider = cache.qsa(binding, layer.get())?.weights.clone();
        Ok(Self { index, append, values, binding: binding.identity(), layer, context, origin, provider })
    }
    /// The context the cache retains for the chunk, and the origin of the chunk's target step.
    fn owner(
        binding: &ModelBinding,
        cache: &DenseWeightCache<'ctx>,
        chunk: &super::super::session::chunk::QwenChunkTxn<'_, '_>,
    ) -> Result<(&'ctx Context<'ctx>, super::super::session::TargetStepOrigin)> {
        let context = cache.retained_context(binding, chunk.context()?)?;
        let origin = chunk.original_session()?.target_origin()?;
        Ok((context, origin))
    }
    /// This is the genuine causal row callback, never a batch-final relabel.
    pub(in super::super) fn publish_row(
        &self,
        weights: PromptWeights<'_, 'ctx>,
        txn: &mut QwenStepTxn<'_, '_>,
        row: LayerResidual<'_>,
        kv: &leleka_cuda_driver::QsaPromptKv<'ctx>,
    ) -> Result<NativeAttended<'source, 'ctx>> {
        let LayerResidual { layer, input } = row;
        let local = self.locate(weights, txn, row)?;
        let prior = txn.qsa_prior(layer)?;
        let prefix = self.index.prefix_for_txn(weights, txn, row, &prior)?;
        let snapshot = self.append.snapshot_after(local).map_err(attention_driver_error)?;
        let pending = QsaPending::from_prompt_completion(&prior, input.identity(), snapshot, prefix, kv)?;
        let (values, gate) = self.row_values(local)?;
        txn.stage_qsa(&prior, pending)?;
        self.attended_row(input, local, values, gate)
    }
    /// The row of the batch this step is at: its local index, once the step, layer and input are the batch's own.
    fn locate(
        &self,
        weights: PromptWeights<'_, 'ctx>,
        txn: &mut QwenStepTxn<'_, '_>,
        row: LayerResidual<'_>,
    ) -> Result<usize> {
        let PromptWeights { binding, dense: cache } = weights;
        let LayerResidual { layer, input } = row;
        txn.validate_binding(&binding.identity())?;
        txn.validate_projection_branch(&self.origin)?;
        let context = cache.retained_context(binding, txn.cuda_context()?)?;
        let local = self.local_index(txn)?;
        if !self.owns_context(binding, layer, context) || !self.owns_row(binding, cache, layer, (input, local))? {
            return Err(Error::IdentityMismatch);
        }
        input.identity().validate(txn.token(), txn.position(), layer)?;
        Ok(local)
    }
    fn owns_context(&self, binding: &ModelBinding, layer: LayerId, context: &Context<'_>) -> bool {
        self.binding.matches(&binding.identity()) && layer == self.layer && std::ptr::eq(context, self.context)
    }
    fn owns_row(
        &self,
        binding: &ModelBinding,
        cache: &DenseWeightCache<'ctx>,
        layer: LayerId,
        (input, local): (&super::super::gr::ResidualReady, usize),
    ) -> Result<bool> {
        Ok(std::ptr::eq(input, self.index.source(local)?)
            && Rc::ptr_eq(&self.provider, &cache.qsa(binding, layer.get())?.weights))
    }
    /// The step's position as a row of the batch.
    fn local_index(&self, txn: &QwenStepTxn<'_, '_>) -> Result<usize> {
        let first = self.index.source(0)?.identity().position().get();
        let offset = txn.position().get().checked_sub(first).ok_or(Error::InvalidPosition)?;
        usize::try_from(offset).map_err(|_| Error::Overflow)
    }
    /// The attended values and the gate of row `local`, checked finite.
    fn row_values(&self, local: usize) -> Result<RowWords> {
        let mut values = Vec::new();
        let mut gate = Vec::new();
        values.try_reserve_exact(Q).map_err(|_| Error::InputAllocation)?;
        gate.try_reserve_exact(Q).map_err(|_| Error::InputAllocation)?;
        values.extend_from_slice(self.values.get(local * Q..(local + 1) * Q).ok_or(Error::InvalidPosition)?);
        gate.extend_from_slice(self.index.gate(local)?);
        validate_values(&values, Q)?;
        validate_values(&gate, Q)?;
        Ok((values.into_boxed_slice(), gate.into_boxed_slice()))
    }
    fn attended_row(
        &self,
        input: &super::super::gr::ResidualReady,
        local: usize,
        values: Box<[f32]>,
        gate: Box<[f32]>,
    ) -> Result<NativeAttended<'source, 'ctx>> {
        Ok(NativeAttended {
            identity: input.identity(),
            binding: self.binding.clone(),
            provider: self.provider.clone(),
            source: self.index.source(local)?,
            context: self.context,
            origin: self.origin.clone(),
            values,
            gate,
        })
    }
    pub(in super::super) fn close(self) -> Result<()> {
        self.index.close()
    }
}

/// The prompt chunk transaction and the attention layer it is processing.
#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
#[derive(Clone, Copy)]
pub(in crate::qwen_forward) struct ChunkLayer<'a, 'session, 'driver> {
    pub(in crate::qwen_forward) chunk: &'a super::super::session::chunk::QwenChunkTxn<'session, 'driver>,
    pub(in crate::qwen_forward) layer: LayerId,
}
/// The index of an attended row inside its chunk and the proof the chunk issued for that row.
#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
#[derive(Clone, Copy)]
pub(in crate::qwen_forward) struct ProvenRow<'a> {
    pub(in crate::qwen_forward) local: usize,
    pub(in crate::qwen_forward) proof: &'a super::super::session::chunk::PreparedLayerRow,
}

/// The attended values and the gate of one row.
#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
type RowWords = (Box<[f32]>, Box<[f32]>);

/// The prompt KV, its stage, the attention and the workspace of one native QSA layer.
#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
pub(in crate::qwen_forward) struct PromptDevices<'a, 'ctx> {
    pub(in crate::qwen_forward) kv: &'a mut leleka_cuda_driver::QsaPromptKv<'ctx>,
    pub(in crate::qwen_forward) stage: &'a mut leleka_cuda_driver::QsaPromptStage<'ctx>,
    pub(in crate::qwen_forward) attention: &'a mut leleka_cuda_driver::QsaPromptAttention<'ctx>,
    pub(in crate::qwen_forward) workspace: &'a mut leleka_cuda_driver::NativeBatchWorkspace<'ctx>,
}
#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
impl<'ctx> PromptDevices<'_, 'ctx> {
    /// The batch's K/V rows appended to the prompt KV.
    fn append(
        &mut self,
        index: &super::super::qsa_prompt_index::PromptIndexBatch<'_, '_, 'ctx>,
        owners: PromptChunkOwners<'_, 'ctx, '_, '_>,
        snapshot: &leleka_cuda_driver::QsaKvSnapshot,
    ) -> Result<leleka_cuda_driver::CompletedQsaKvAppend> {
        let PromptChunkOwners { binding, cache, chunk } = owners;
        let t = index.rows();
        let append = index.with_completed_before_causal(binding, cache, chunk, |k, v, _, _, _| {
            let inputs = leleka_cuda_driver::QsaKvInputs::new(k, v, t).map_err(attention_driver_error)?;
            if t > 64 {
                self.kv.append_for_prompt(self.workspace, self.stage, snapshot, &inputs)
            } else {
                self.kv.append(self.workspace, self.stage, snapshot, &inputs)
            }
            .map_err(attention_driver_error)
        })?;
        if append.rows() != t {
            return Err(Error::IdentityMismatch);
        }
        Ok(append)
    }
    /// The attended values of every row of the batch.
    fn attend(
        &mut self,
        index: &super::super::qsa_prompt_index::PromptIndexBatch<'_, '_, 'ctx>,
        owners: PromptChunkOwners<'_, 'ctx, '_, '_>,
        append: &leleka_cuda_driver::CompletedQsaKvAppend,
    ) -> Result<Box<[f32]>> {
        let PromptChunkOwners { binding, cache, chunk } = owners;
        let t = index.rows();
        index.with_completed_before_causal(binding, cache, chunk, |_, _, q, ids, steps| {
            let inputs =
                leleka_cuda_driver::QsaAttentionInputs::new(q, ids, steps, t).map_err(attention_driver_error)?;
            let attended =
                leleka_cuda_driver::QsaAttendedKv { stage: self.stage, kv: self.kv, snapshot: append.final_snapshot() };
            let completed = self.attention.attend(self.workspace, attended, &inputs).map_err(attention_driver_error)?;
            if completed.rows() != t {
                return Err(Error::IdentityMismatch);
            }
            completed.into_values().map_err(attention_driver_error)
        })
    }
}
