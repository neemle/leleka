//! Literal prompt index producer. Root owns causal native KV/prefix publication.
//! Whole index final state is an end-only product, never a manufactured per-row prior.
#![allow(dead_code)]
use super::{
    contract::{Error, LayerId, Result},
    dense_weight_cache::DenseWeightCache,
    gr::ResidualReady,
    qsa_index::{QsaPrior, validate_values},
    qsa_prefill_batch::NativeProjectionRow,
    session::{
        TargetStepOrigin,
        chunk::{PreparedLayerRow, QwenChunkTxn},
    },
};
use crate::model_binding::qwen4exp_input::{BindingIdentity, GrRole, ModelBinding, QsaMatrixRole, QsaWeights};
use leleka_cuda_driver::{
    Context, DeviceBuffer, NativeBatchWorkspace, QsaPromptIndexPrefix, QsaPromptIndexState, QsaPromptIndexWorkspace,
    QsaPromptSelection,
};
use std::rc::Rc;
fn driver(e: leleka_cuda_driver::Error) -> Error {
    match e {
        leleka_cuda_driver::Error::NonFiniteMmqOutput(_) => Error::NonFinite,
        other => super::qsa_index::driver_error(other),
    }
}
pub(super) struct PromptIndexBatch<'source, 'lease, 'ctx> {
    binding: BindingIdentity,
    origin: TargetStepOrigin,
    context: &'ctx Context<'ctx>,
    layer: LayerId,
    prior: QsaPrior,
    provider: Rc<QsaWeights>,
    sources: Vec<&'source ResidualReady>,
    gate: Box<[f32]>,
    selected: QsaPromptSelection<'lease, 'ctx>,
}
#[allow(clippy::too_many_arguments)] // Actual whole chunk/current prior and admitted fixed owners.
pub(super) fn prepare<'source, 'lease, 'ctx>(
    binding: &ModelBinding,
    cache: &DenseWeightCache<'ctx>,
    chunk: &QwenChunkTxn<'_, '_>,
    layer: LayerId,
    prior: &QsaPrior,
    rows: &mut [NativeProjectionRow<'source, 'ctx>],
    owner: &'lease mut QsaPromptIndexWorkspace<'ctx>,
    workspace: &mut NativeBatchWorkspace<'ctx>,
) -> Result<PromptIndexBatch<'source, 'lease, 'ctx>> {
    let t = rows.len();
    if t == 0 || t > owner.capacity() || t != chunk.micro_len()? {
        return Err(Error::InvalidDimension);
    }
    let context = cache.retained_context(binding, chunk.context()?)?;
    // Root's authentic current next_qsa/source-owner fence. No arbitrary prior acceptance.
    chunk.validate_prompt_qsa_prior(layer, prior)?;
    let entry = cache.qsa(binding, layer.get())?;
    let origin = chunk.original_session()?.target_origin()?;
    let first = rows[0].source().identity().position().get();
    if prior.next_position() != first {
        return Err(Error::InvalidPosition);
    }
    let mut sources: Vec<&'source ResidualReady> = Vec::new();
    sources.try_reserve_exact(t).map_err(|_| Error::InputAllocation)?;
    let mut raw = Vec::new();
    let mut k = Vec::new();
    let mut v = Vec::new();
    let mut qfull = Vec::new();
    let mut iq = Vec::new();
    let mut gate = Vec::new();
    for (x, n) in [
        (&mut raw, t * 128),
        (&mut k, t * 512),
        (&mut v, t * 512),
        (&mut qfull, t * 12288),
        (&mut iq, t * 512),
        (&mut gate, t * 6144),
    ] {
        x.try_reserve_exact(n).map_err(|_| Error::InputAllocation)?;
    }
    // All original producer/row guards precede role consumption or CUDA writes.
    for (local, row) in rows.iter().enumerate() {
        let source = row.source();
        let index = chunk.micro_row_index(local)?;
        chunk.validate_attention_input(index, layer, source)?;
        let (token, pos) = chunk.row_ids(index)?;
        source.identity().validate(token, pos, layer)?;
        source.validate_origin(&binding.identity(), GrRole::Attention(layer.get()))?;
        if pos.get() != first + local as u64 || sources.iter().any(|old| std::ptr::eq(*old, source)) {
            return Err(Error::IdentityMismatch);
        }
        validate_values(source.mixed(), 2560)?;
        sources.push(source);
    }
    for (local, row) in rows.iter_mut().enumerate() {
        k.extend_from_slice(&row.take_prompt(binding, cache, chunk, layer, local, QsaMatrixRole::K)?);
        v.extend_from_slice(&row.take_prompt(binding, cache, chunk, layer, local, QsaMatrixRole::V)?);
        let q = row.take_prompt(binding, cache, chunk, layer, local, QsaMatrixRole::Q)?;
        for h in 0..24 {
            gate.extend_from_slice(&q[h * 512 + 256..h * 512 + 512]);
        }
        qfull.extend_from_slice(&q);
        raw.extend_from_slice(&row.take_prompt(binding, cache, chunk, layer, local, QsaMatrixRole::IndexK)?);
        iq.extend_from_slice(&row.take_prompt(binding, cache, chunk, layer, local, QsaMatrixRole::IndexQ)?);
    }
    for (x, n) in
        [(&raw, t * 128), (&k, t * 512), (&v, t * 512), (&qfull, t * 12288), (&iq, t * 512), (&gate, t * 6144)]
    {
        validate_values(x, n)?;
    }
    let (pooled, tail, dead) = prior.native_index_image()?;
    let gamma = cache.qsa_norms(entry)?;
    let selected = owner
        .append_select(
            u32::try_from(first).map_err(|_| Error::InvalidPosition)?,
            t as u32,
            &pooled,
            &tail,
            &dead,
            &raw,
            &k,
            &v,
            &qfull,
            &iq,
            gamma,
            workspace,
        )
        .map_err(driver)?;
    chunk.validate_prompt_qsa_prior(layer, prior)?;
    cache.retained_context(binding, context)?;
    origin.validate(chunk.original_session()?)?;
    for (local, source) in sources.iter().enumerate() {
        chunk.validate_attention_input(chunk.micro_row_index(local)?, layer, source)?;
    }
    Ok(PromptIndexBatch {
        binding: binding.identity(),
        origin,
        context,
        layer,
        prior: prior.clone(),
        provider: entry.weights.clone(),
        sources,
        gate: gate.into_boxed_slice(),
        selected,
    })
}
impl<'source, 'lease, 'ctx> PromptIndexBatch<'source, 'lease, 'ctx> {
    fn validate(
        &self,
        binding: &ModelBinding,
        cache: &DenseWeightCache<'_>,
        chunk: &QwenChunkTxn<'_, '_>,
    ) -> Result<()> {
        self.origin.validate(chunk.original_session()?)?;
        let context = cache.retained_context(binding, chunk.context()?)?;
        let entry = cache.qsa(binding, self.layer.get())?;
        if !self.binding.matches(&binding.identity())
            || !std::ptr::eq(context, self.context)
            || !Rc::ptr_eq(&entry.weights, &self.provider)
            || self.selected.rows() as usize != self.sources.len()
            || self.selected.first_position() as u64 != self.prior.next_position()
            || self.selected.final_index().end_position() as u64
                != self.prior.next_position() + self.sources.len() as u64
        {
            return Err(Error::IdentityMismatch);
        }
        validate_values(&self.gate, self.sources.len() * 6144)?;
        Ok(())
    }
    pub(super) fn rows(&self) -> usize {
        self.sources.len()
    }
    pub(super) fn source(&self, local: usize) -> Result<&'source ResidualReady> {
        self.sources.get(local).copied().ok_or(Error::InvalidPosition)
    }
    pub(super) fn gate(&self, local: usize) -> Result<&[f32]> {
        if local >= self.rows() {
            return Err(Error::InvalidPosition);
        }
        Ok(&self.gate[local * 6144..(local + 1) * 6144])
    }
    pub(super) fn with_completed_before_causal<T>(
        &self,
        binding: &ModelBinding,
        cache: &DenseWeightCache<'_>,
        chunk: &QwenChunkTxn<'_, '_>,
        f: impl FnOnce(
            &DeviceBuffer<'_>,
            &DeviceBuffer<'_>,
            &DeviceBuffer<'_>,
            &DeviceBuffer<'_>,
            &DeviceBuffer<'_>,
        ) -> Result<T>,
    ) -> Result<T> {
        self.validate(binding, cache, chunk)?;
        chunk.validate_prompt_qsa_prior(self.layer, &self.prior)?;
        for (local, source) in self.sources.iter().enumerate() {
            chunk.validate_attention_input(chunk.micro_row_index(local)?, self.layer, source)?;
        }
        let result = self
            .selected
            .with_completed_kv(|k, v| self.selected.with_completed_buffers(|q, ids, steps| Ok(f(k, v, q, ids, steps))))
            .map_err(driver)?;
        let health = self.validate(binding, cache, chunk);
        match result {
            Err(primary) => Err(primary),
            Ok(value) => {
                health?;
                Ok(value)
            }
        }
    }
    pub(super) fn with_completed_after_causal<T>(
        &self,
        binding: &ModelBinding,
        cache: &DenseWeightCache<'_>,
        chunk: &QwenChunkTxn<'_, '_>,
        proofs: &[PreparedLayerRow],
        f: impl FnOnce(&DeviceBuffer<'_>, &DeviceBuffer<'_>, &DeviceBuffer<'_>) -> Result<T>,
    ) -> Result<T> {
        self.validate(binding, cache, chunk)?;
        if proofs.len() != self.rows() {
            return Err(Error::InvalidDimension);
        }
        for (proof, source) in proofs.iter().zip(&self.sources) {
            chunk.validate_prepared_attention_input(proof, source)?;
        }
        let result = self.selected.with_completed_buffers(|q, ids, steps| Ok(f(q, ids, steps))).map_err(driver)?;
        let health: Result<()> = (|| {
            self.validate(binding, cache, chunk)?;
            for (proof, source) in proofs.iter().zip(&self.sources) {
                chunk.validate_prepared_attention_input(proof, source)?;
            }
            Ok(())
        })();
        match result {
            Err(primary) => Err(primary),
            Ok(value) => {
                health?;
                Ok(value)
            }
        }
    }
    pub(super) fn prefix_for_txn<'a>(
        &'a self,
        binding: &ModelBinding,
        cache: &DenseWeightCache<'_>,
        txn: &super::session::QwenStepTxn<'_, '_>,
        layer: LayerId,
        input: &ResidualReady,
        prior: &QsaPrior,
    ) -> Result<QsaPromptIndexPrefix<'a>> {
        txn.validate_binding(&binding.identity())?;
        txn.validate_projection_branch(&self.origin)?;
        txn.validate_input(input.identity().token(), input.identity().position())?;
        txn.validate_qsa_prior(prior, layer)?;
        let context = cache.retained_context(binding, txn.cuda_context()?)?;
        let entry = cache.qsa(binding, layer.get())?;
        if !self.binding.matches(&binding.identity())
            || self.layer != layer
            || !std::ptr::eq(context, self.context)
            || !Rc::ptr_eq(&entry.weights, &self.provider)
        {
            return Err(Error::IdentityMismatch);
        }
        let local = txn.position().get().checked_sub(self.prior.next_position()).ok_or(Error::InvalidPosition)?;
        let local = usize::try_from(local).map_err(|_| Error::InvalidPosition)?;
        if local >= self.sources.len() || !std::ptr::eq(self.sources[local], input) {
            return Err(Error::IdentityMismatch);
        }
        input.validate_origin(&binding.identity(), GrRole::Attention(layer.get()))?;
        self.selected.final_index().completed_prefix((local + 1) as u32).map_err(driver)
    }
    pub(super) fn close(self) -> Result<()> {
        self.selected.close().map_err(driver)
    }
    // End-only actual complete state; Root must authenticate its native prefix proof, not fabricate earlier rows.
    pub(super) fn final_index(
        &self,
        binding: &ModelBinding,
        cache: &DenseWeightCache<'_>,
        chunk: &QwenChunkTxn<'_, '_>,
    ) -> Result<&QsaPromptIndexState> {
        self.validate(binding, cache, chunk)?;
        Ok(self.selected.final_index())
    }
}
