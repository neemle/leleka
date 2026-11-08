//! Literal prompt index producer. Root owns causal native KV/prefix publication.
//! Whole index final state is an end-only product, never a manufactured per-row prior.
#![allow(dead_code)]
use super::{
    contract::{Error, LayerId, Result},
    dense_weight_cache::{DenseWeightCache, QsaResident},
    gr::ResidualReady,
    prompt_device_rows::PromptWeights,
    qsa_index::{QsaPrior, validate_values},
    qsa_prefill_batch::{ChunkAttentionSlot, NativeProjectionRow},
    session::{
        TargetStepOrigin,
        chunk::{PreparedLayerRow, QwenChunkTxn},
    },
};
use crate::model_binding::qwen4exp_input::{BindingIdentity, GrRole, ModelBinding, QsaMatrixRole, QsaWeights};
use leleka_cuda_driver::{
    Context, DeviceBuffer, NativeBatchWorkspace, QsaChunkRows, QsaIndexPrior, QsaPromptIndexPrefix,
    QsaPromptIndexState, QsaPromptIndexWorkspace, QsaPromptSelection,
};
use std::rc::Rc;
fn driver(e: leleka_cuda_driver::Error) -> Error {
    match e {
        leleka_cuda_driver::Error::NonFiniteMmqOutput(_) => Error::NonFinite,
        other => super::qsa_index::driver_error(other),
    }
}
/// The model binding, dense weight cache and chunk transaction a prompt chunk's QSA batch is built and checked against.
#[derive(Clone, Copy)]
pub(in crate::qwen_forward) struct PromptChunkOwners<'a, 'ctx, 'session, 'driver> {
    pub(in crate::qwen_forward) binding: &'a ModelBinding,
    pub(in crate::qwen_forward) cache: &'a DenseWeightCache<'ctx>,
    pub(in crate::qwen_forward) chunk: &'a QwenChunkTxn<'session, 'driver>,
}
/// The layer of an attention row and the residual input it reads: what a step publishes its prompt row from.
#[derive(Clone, Copy)]
pub(in crate::qwen_forward) struct LayerResidual<'a> {
    pub(in crate::qwen_forward) layer: LayerId,
    pub(in crate::qwen_forward) input: &'a ResidualReady,
}
/// The index workspace a batch leases and the native batch workspace its append and select run on.
pub(in crate::qwen_forward) struct PromptIndexDevices<'lease, 'a, 'ctx> {
    pub(in crate::qwen_forward) owner: &'lease mut QsaPromptIndexWorkspace<'ctx>,
    pub(in crate::qwen_forward) workspace: &'a mut NativeBatchWorkspace<'ctx>,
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
/// Host images of one prompt chunk, filled row by row from the native projections.
struct PromptHost {
    rows: usize,
    raw: Vec<f32>,
    k: Vec<f32>,
    v: Vec<f32>,
    qfull: Vec<f32>,
    iq: Vec<f32>,
    gate: Vec<f32>,
}
impl PromptHost {
    fn reserve(t: usize) -> Result<Self> {
        let mut host = Self {
            rows: t,
            raw: Vec::new(),
            k: Vec::new(),
            v: Vec::new(),
            qfull: Vec::new(),
            iq: Vec::new(),
            gate: Vec::new(),
        };
        for (x, n) in [
            (&mut host.raw, t * 128),
            (&mut host.k, t * 512),
            (&mut host.v, t * 512),
            (&mut host.qfull, t * 12288),
            (&mut host.iq, t * 512),
            (&mut host.gate, t * 6144),
        ] {
            x.try_reserve_exact(n).map_err(|_| Error::InputAllocation)?;
        }
        Ok(host)
    }
    fn take_rows<'source, 'ctx>(
        &mut self,
        rows: &mut [NativeProjectionRow<'source, 'ctx>],
        weights: PromptWeights<'_, 'ctx>,
        chunk: &QwenChunkTxn<'_, '_>,
        layer: LayerId,
    ) -> Result<()> {
        for (local, row) in rows.iter_mut().enumerate() {
            let slot = ChunkAttentionSlot { layer, local };
            self.k.extend_from_slice(&row.take_prompt(weights, chunk, slot, QsaMatrixRole::K)?);
            self.v.extend_from_slice(&row.take_prompt(weights, chunk, slot, QsaMatrixRole::V)?);
            let q = row.take_prompt(weights, chunk, slot, QsaMatrixRole::Q)?;
            for h in 0..24 {
                self.gate.extend_from_slice(&q[h * 512 + 256..h * 512 + 512]);
            }
            self.qfull.extend_from_slice(&q);
            self.raw.extend_from_slice(&row.take_prompt(weights, chunk, slot, QsaMatrixRole::IndexK)?);
            self.iq.extend_from_slice(&row.take_prompt(weights, chunk, slot, QsaMatrixRole::IndexQ)?);
        }
        Ok(())
    }
    fn validate(&self, t: usize) -> Result<()> {
        for (x, n) in [
            (&self.raw, t * 128),
            (&self.k, t * 512),
            (&self.v, t * 512),
            (&self.qfull, t * 12288),
            (&self.iq, t * 512),
            (&self.gate, t * 6144),
        ] {
            validate_values(x, n)?;
        }
        Ok(())
    }
    /// Appends and selects the chunk that starts at the prior's next position.
    fn append_select<'lease, 'ctx>(
        &self,
        devices: PromptIndexDevices<'lease, '_, 'ctx>,
        cache: &DenseWeightCache<'ctx>,
        entry: &QsaResident,
        prior: &QsaPrior,
    ) -> Result<QsaPromptSelection<'lease, 'ctx>> {
        let PromptIndexDevices { owner, workspace } = devices;
        let (first, t) = (prior.next_position(), self.rows);
        let (pooled, tail, dead) = prior.native_index_image()?;
        let gamma = cache.qsa_norms(entry)?;
        let prior = QsaIndexPrior { pooled: &pooled, tail: &tail, dead: &dead };
        let rows = QsaChunkRows {
            first_position: u32::try_from(first).map_err(|_| Error::InvalidPosition)?,
            row_count: t as u32,
            raw_scores: &self.raw,
            keys: &self.k,
            values: &self.v,
            full_query: &self.qfull,
            index_query: &self.iq,
        };
        owner.append_select(prior, rows, gamma, workspace).map_err(driver)
    }
}
/// All original producer/row guards precede role consumption or CUDA writes.
fn collect_sources<'source, 'ctx>(
    sources: &mut Vec<&'source ResidualReady>,
    rows: &[NativeProjectionRow<'source, 'ctx>],
    owners: PromptChunkOwners<'_, 'ctx, '_, '_>,
    layer: LayerId,
    first: u64,
) -> Result<()> {
    let PromptChunkOwners { binding, chunk, .. } = owners;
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
    Ok(())
}
fn validate_sources(chunk: &QwenChunkTxn<'_, '_>, layer: LayerId, sources: &[&ResidualReady]) -> Result<()> {
    for (local, source) in sources.iter().enumerate() {
        chunk.validate_attention_input(chunk.micro_row_index(local)?, layer, source)?;
    }
    Ok(())
}
/// The completed result wins when it failed; when it succeeded, the health check after it decides.
fn primary_or_health<T>(result: Result<T>, health: Result<()>) -> Result<T> {
    match result {
        Err(primary) => Err(primary),
        Ok(value) => {
            health?;
            Ok(value)
        }
    }
}
/// The row count of the chunk fits the workspace capacity and the micro length.
fn check_index_rows(chunk: &QwenChunkTxn<'_, '_>, t: usize, capacity: usize) -> Result<()> {
    if t == 0 || t > capacity || t != chunk.micro_len()? {
        return Err(Error::InvalidDimension);
    }
    Ok(())
}
/// The guards of `prepare` before any role is consumed: capacity, lineage and the first position of the chunk.
fn index_guards<'c, 'ctx>(
    binding: &ModelBinding,
    cache: &'c DenseWeightCache<'ctx>,
    chunk: &QwenChunkTxn<'_, '_>,
    (layer, prior): (LayerId, &QsaPrior),
    (rows, capacity): (&[NativeProjectionRow<'_, 'ctx>], usize),
) -> Result<(&'ctx Context<'ctx>, &'c QsaResident, TargetStepOrigin, u64)> {
    check_index_rows(chunk, rows.len(), capacity)?;
    let context = cache.retained_context(binding, chunk.context()?)?;
    // Root's authentic current next_qsa/source-owner fence. No arbitrary prior acceptance.
    chunk.validate_prompt_qsa_prior(layer, prior)?;
    let entry = cache.qsa(binding, layer.get())?;
    let origin = chunk.original_session()?.target_origin()?;
    let first = rows[0].source().identity().position().get();
    if prior.next_position() != first {
        return Err(Error::InvalidPosition);
    }
    Ok((context, entry, origin, first))
}
/// The source rows of the chunk and the host images taken from their native projections.
fn gather_prompt<'source, 'ctx>(
    rows: &mut [NativeProjectionRow<'source, 'ctx>],
    binding: &ModelBinding,
    cache: &DenseWeightCache<'ctx>,
    chunk: &QwenChunkTxn<'_, '_>,
    (layer, first): (LayerId, u64),
) -> Result<(Vec<&'source ResidualReady>, PromptHost)> {
    let t = rows.len();
    let mut sources: Vec<&'source ResidualReady> = Vec::new();
    sources.try_reserve_exact(t).map_err(|_| Error::InputAllocation)?;
    let mut host = PromptHost::reserve(t)?;
    collect_sources(&mut sources, rows, PromptChunkOwners { binding, cache, chunk }, layer, first)?;
    host.take_rows(rows, PromptWeights::new(binding, cache), chunk, layer)?;
    host.validate(t)?;
    Ok((sources, host))
}
pub(super) fn prepare<'source, 'lease, 'ctx>(
    owners: PromptChunkOwners<'_, 'ctx, '_, '_>,
    layer: LayerId,
    prior: &QsaPrior,
    rows: &mut [NativeProjectionRow<'source, 'ctx>],
    devices: PromptIndexDevices<'lease, '_, 'ctx>,
) -> Result<PromptIndexBatch<'source, 'lease, 'ctx>> {
    let PromptChunkOwners { binding, cache, chunk } = owners;
    let (context, entry, origin, first) =
        index_guards(binding, cache, chunk, (layer, prior), (rows, devices.owner.capacity()))?;
    let (sources, host) = gather_prompt(rows, binding, cache, chunk, (layer, first))?;
    let selected = host.append_select(devices, cache, entry, prior)?;
    chunk.validate_prompt_qsa_prior(layer, prior)?;
    cache.retained_context(binding, context)?;
    origin.validate(chunk.original_session()?)?;
    validate_sources(chunk, layer, &sources)?;
    Ok(PromptIndexBatch {
        binding: binding.identity(),
        origin,
        context,
        layer,
        prior: prior.clone(),
        provider: entry.weights.clone(),
        sources,
        gate: host.gate.into_boxed_slice(),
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
        self.check_identity(binding, context, entry)?;
        validate_values(&self.gate, self.sources.len() * 6144)?;
        Ok(())
    }
    fn check_identity(&self, binding: &ModelBinding, context: &Context<'_>, entry: &QsaResident) -> Result<()> {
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
        validate_sources(chunk, self.layer, &self.sources)?;
        let result = self
            .selected
            .with_completed_kv(|k, v| self.selected.with_completed_buffers(|q, ids, steps| Ok(f(k, v, q, ids, steps))))
            .map_err(driver)?;
        primary_or_health(result, self.validate(binding, cache, chunk))
    }
    pub(super) fn with_completed_after_causal<T>(
        &self,
        owners: PromptChunkOwners<'_, '_, '_, '_>,
        proofs: &[PreparedLayerRow],
        f: impl FnOnce(&DeviceBuffer<'_>, &DeviceBuffer<'_>, &DeviceBuffer<'_>) -> Result<T>,
    ) -> Result<T> {
        let PromptChunkOwners { binding, cache, chunk } = owners;
        self.validate(binding, cache, chunk)?;
        if proofs.len() != self.rows() {
            return Err(Error::InvalidDimension);
        }
        self.validate_proofs(chunk, proofs)?;
        let result = self.selected.with_completed_buffers(|q, ids, steps| Ok(f(q, ids, steps))).map_err(driver)?;
        let health = self.validate(binding, cache, chunk).and_then(|()| self.validate_proofs(chunk, proofs));
        primary_or_health(result, health)
    }
    fn validate_proofs(&self, chunk: &QwenChunkTxn<'_, '_>, proofs: &[PreparedLayerRow]) -> Result<()> {
        for (proof, source) in proofs.iter().zip(&self.sources) {
            chunk.validate_prepared_attention_input(proof, source)?;
        }
        Ok(())
    }
    pub(super) fn prefix_for_txn<'a>(
        &'a self,
        weights: PromptWeights<'_, '_>,
        txn: &super::session::QwenStepTxn<'_, '_>,
        row: LayerResidual<'_>,
        prior: &QsaPrior,
    ) -> Result<QsaPromptIndexPrefix<'a>> {
        let PromptWeights { binding, dense: cache } = weights;
        let LayerResidual { layer, input } = row;
        txn.validate_binding(&binding.identity())?;
        txn.validate_projection_branch(&self.origin)?;
        txn.validate_input(input.identity().token(), input.identity().position())?;
        txn.validate_qsa_prior(prior, layer)?;
        self.check_txn_identity(binding, cache, txn, layer)?;
        let local = self.txn_local(txn, input)?;
        input.validate_origin(&binding.identity(), GrRole::Attention(layer.get()))?;
        self.selected.final_index().completed_prefix((local + 1) as u32).map_err(driver)
    }
    fn check_txn_identity(
        &self,
        binding: &ModelBinding,
        cache: &DenseWeightCache<'_>,
        txn: &super::session::QwenStepTxn<'_, '_>,
        layer: LayerId,
    ) -> Result<()> {
        let context = cache.retained_context(binding, txn.cuda_context()?)?;
        let entry = cache.qsa(binding, layer.get())?;
        if !self.binding.matches(&binding.identity())
            || self.layer != layer
            || !std::ptr::eq(context, self.context)
            || !Rc::ptr_eq(&entry.weights, &self.provider)
        {
            return Err(Error::IdentityMismatch);
        }
        Ok(())
    }
    /// The local row of the transaction inside the chunk; it must be the very source `input`.
    fn txn_local(&self, txn: &super::session::QwenStepTxn<'_, '_>, input: &ResidualReady) -> Result<usize> {
        let local = txn.position().get().checked_sub(self.prior.next_position()).ok_or(Error::InvalidPosition)?;
        let local = usize::try_from(local).map_err(|_| Error::InvalidPosition)?;
        if local >= self.sources.len() || !std::ptr::eq(self.sources[local], input) {
            return Err(Error::IdentityMismatch);
        }
        Ok(local)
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
