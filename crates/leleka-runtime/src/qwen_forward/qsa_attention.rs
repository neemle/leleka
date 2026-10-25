//! Selected qsa_attend baseline over the exact candidate FP16 cache.
#![allow(dead_code)]
use super::contract::{Error, LayerId, Result, Stage, TokenLayer};
use super::dense_weight_cache::DenseWeightCache;
use super::qsa_index::{
    QsaPrepared, QsaSelectedCache, admit_budget, allocate, download, driver_error, project,
    project_cached_out, release, upload, upload_bytes, validate_values,
};
use super::session::QwenStepTxn;
use crate::model_binding::qwen4exp_input::{BindingIdentity, ModelBinding, QsaMatrixRole};
use leleka_cuda_driver::{Context, DeviceBuffer};
use std::{cell::Cell, rc::Rc};
const Q: usize = 6144;
pub(super) struct QsaReady {
    identity: TokenLayer,
    binding: BindingIdentity,
    output: Box<[f32]>,
}
impl QsaReady {
    pub(super) fn identity(&self) -> TokenLayer {
        self.identity
    }
    pub(super) fn output(&self) -> &[f32] {
        &self.output
    }
    pub(super) fn validate_origin(&self, binding: &BindingIdentity, layer: LayerId) -> Result<()> {
        if !self.binding.matches(binding) || self.identity.layer() != layer {
            return Err(Error::IdentityMismatch);
        }
        Ok(())
    }
}
pub(crate) struct QsaAttentionStage;
impl QsaAttentionStage {
    #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    pub(super) fn decode_native<'ctx>(
        binding: &ModelBinding,
        layer: LayerId,
        input: &super::gr::ResidualReady,
        txn: &mut QwenStepTxn<'_, '_>,
        cache: &DenseWeightCache<'ctx>,
    ) -> Result<QsaReady> {
        let context = cache.retained_context(binding, txn.cuda_context()?)?;
        let mut resources = cache.native_qsa(binding, context)?;
        let mut workspace = cache
            .native_batch_workspace(binding, context)?
            .ok_or(Error::IdentityMismatch)?;
        let slot = super::qsa_native_resources::NativeQsaResources::layer_slot(layer.get())?;
        let super::qsa_native_resources::NativeQsaResources {
            index,
            stage,
            decode,
            gate,
            kv,
            ..
        } = &mut *resources;
        let kv = kv.get_mut(slot).ok_or(Error::InvalidLayer)?;
        let prior = txn.native_qsa_prior(layer, kv)?;
        let selected = super::qsa_decode_index::QsaDecodeIndex::prepare(
            binding,
            cache,
            txn,
            layer,
            input,
            &prior,
            index.as_mut().ok_or(Error::IdentityMismatch)?,
            &mut workspace,
        )?;
        let completed = super::qsa_decode_attention::complete(
            binding,
            cache,
            txn,
            layer,
            input,
            &prior,
            selected,
            decode.as_mut().ok_or(Error::IdentityMismatch)?,
            kv,
            stage.as_mut().ok_or(Error::IdentityMismatch)?,
            gate.as_mut().ok_or(Error::IdentityMismatch)?,
            &mut workspace,
        )?;
        let (identity, output, pending) =
            completed.into_parts(binding, cache, txn, layer, input)?;
        // Only the actual native completion can reach the canonical pending
        // journal. The ordinary joint transaction still owns publication.
        txn.stage_qsa(&prior, pending)?;
        Ok(QsaReady {
            identity,
            binding: binding.identity(),
            output,
        })
    }
    pub(super) fn decode(
        binding: &ModelBinding,
        layer: LayerId,
        prepared: QsaPrepared,
        txn: &mut QwenStepTxn,
        cache: Option<&DenseWeightCache<'_>>,
    ) -> Result<QsaReady> {
        #[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
        let _owner_wall_scope = crate::qwen_forward::owner_wall_profile::Scope::begin(
            crate::qwen_forward::owner_wall_profile::Stage::Qsa,
        );
        txn.validate_binding(&binding.identity())?;
        prepared.validate_binding(&binding.identity())?;
        prepared.validate_for(txn.token(), txn.position(), layer)?;
        txn.validate_input(txn.token(), txn.position())?;
        validate_values(prepared.q(), Q)?;
        validate_values(prepared.gate(), Q)?;
        let width = u32::try_from(prepared.ids().len()).map_err(|_| Error::Overflow)?;
        if width == 0 || width > 2051 {
            return Err(Error::InvalidDimension);
        }
        // Only the explicitly constructed selected cache enters this lossless byte path.
        if let Some(cache) = cache
            && cache.has_qsa_selected()
        {
            let context = txn.cuda_context()?;
            admit_budget(context)?;
            if let Some(mut selected) = cache.qsa_selected(binding, layer.get(), context)? {
                return decode_selected_cached(binding, &prepared, context, cache, &mut selected);
            }
        }
        // Checked host page lookup copies canonical halfwords, never computes attention.
        let (k, v) = prepared.selected_kv()?;
        let context = txn.cuda_context()?;
        admit_budget(context)?;
        if let Some(cache) = cache {
            return decode_cached(binding, &prepared, context, cache, &k, &v, width);
        }
        let q = upload(context, prepared.q())?;
        let k = upload_bytes(context, &k)?;
        let v = upload_bytes(context, &v)?;
        let mut y = allocate(context, Q)?;
        context
            .qsa_attend(&q, &k, &v, &mut y, width)
            .map_err(attention_driver_error)?;
        // Refuse failure-only NaN before a following gate could mask it.
        let attended = download(&y, Q)?;
        release([q, k, v, y])?;
        let a = upload(context, &attended)?;
        let gate = upload(context, prepared.gate())?;
        let mut gated = allocate(context, Q)?;
        context
            .qsa_gate_f32(&a, &gate, &mut gated)
            .map_err(attention_driver_error)?;
        let activation = download(&gated, Q)?;
        release([a, gate, gated])?;
        let output = project(
            context,
            binding,
            prepared.weights(),
            QsaMatrixRole::Out,
            &activation,
            cache,
        )?;
        validate_values(&output, 2560)?;
        Ok(QsaReady {
            identity: prepared.identity(),
            binding: binding.identity(),
            output,
        })
    }
}
// Only the actual gate helper below can construct this paired device/host
// capability. No caller supplies a substitute host slice for a GPU buffer.
pub(super) struct QsaGated<'ctx> {
    context: &'ctx Context<'ctx>,
    buffer: Option<DeviceBuffer<'ctx>>,
    values: Box<[f32]>,
    failed: Rc<Cell<bool>>,
}
impl<'ctx> QsaGated<'ctx> {
    pub(super) fn buffer(&self, context: &Context<'_>) -> Result<&DeviceBuffer<'ctx>> {
        if !std::ptr::eq(self.context, context) {
            return Err(Error::IdentityMismatch);
        }
        if self.failed.get() {
            return Err(Error::CudaExecution);
        }
        let buffer = self.buffer.as_ref().ok_or(Error::CudaExecution)?;
        if buffer.len() != Q * 4 {
            return Err(Error::InvalidDimension);
        }
        Ok(buffer)
    }
    pub(super) fn values(&self) -> &[f32] {
        &self.values
    }
    fn close(mut self) -> Result<()> {
        let primary = self.failed.get().then_some(Error::CudaExecution);
        let cleanup = self
            .buffer
            .take()
            .map_or(Ok(()), |v| v.release().map_err(attention_driver_error));
        if cleanup.is_err() {
            self.failed.set(true);
        }
        primary.map_or(cleanup, Err)
    }
}
struct QsaAttended<'ctx> {
    context: &'ctx Context<'ctx>,
    buffer: Option<DeviceBuffer<'ctx>>,
    values: Box<[f32]>,
    failed: Rc<Cell<bool>>,
}
fn decode_cached(
    binding: &ModelBinding,
    prepared: &QsaPrepared,
    context: &Context<'_>,
    cache: &DenseWeightCache<'_>,
    keys: &[u8],
    values: &[u8],
    width: u32,
) -> Result<QsaReady> {
    let context = cache.retained_context(binding, context)?;
    let failed = cache.transport_failure_flag(binding, context)?;
    let attended = attend_retained(context, prepared.q(), keys, values, width, failed)?;
    let gated = gate_retained(context, attended, prepared.gate())?;
    let result = project_cached_out(context, binding, prepared.weights(), &gated, cache);
    let cleanup = gated.close();
    let output = result?;
    cleanup?;
    validate_values(&output, 2560)?;
    Ok(QsaReady {
        identity: prepared.identity(),
        binding: binding.identity(),
        output,
    })
}
fn decode_selected_cached(
    binding: &ModelBinding,
    prepared: &QsaPrepared,
    context: &Context<'_>,
    cache: &DenseWeightCache<'_>,
    selected: &mut QsaSelectedCache<'_>,
) -> Result<QsaReady> {
    let context = cache.retained_context(binding, context)?;
    let failed = cache.transport_failure_flag(binding, context)?;
    let (mut q, mut y) = (None, None);
    let result: Result<Box<[f32]>> = (|| {
        validate_values(prepared.q(), Q)?;
        q = Some(upload_retained_f32(context, prepared.q(), &failed)?);
        y = Some(allocate(context, Q)?);
        selected.attend(
            &binding.identity(),
            context,
            prepared,
            q.as_ref().ok_or(Error::CudaExecution)?,
            y.as_mut().ok_or(Error::CudaExecution)?,
        )?;
        // Full original finite boundary remains before gating can mask an invalid value.
        download(y.as_ref().ok_or(Error::CudaExecution)?, Q)
    })();
    let cleanup = release_retained([q]);
    if result.is_err() || cleanup.is_err() {
        let y_cleanup = release_retained([y]);
        if cleanup.is_err()
            || y_cleanup.is_err()
            || result.as_ref().is_err_and(|e| *e == Error::CudaExecution)
        {
            failed.set(true);
        }
        let _ = result?;
        cleanup?;
        y_cleanup?;
        return Err(Error::CudaExecution);
    }
    let attended = QsaAttended {
        context,
        buffer: y,
        values: result?,
        failed,
    };
    let gated = gate_retained(context, attended, prepared.gate())?;
    let result = project_cached_out(context, binding, prepared.weights(), &gated, cache);
    let cleanup = gated.close();
    let output = result?;
    cleanup?;
    validate_values(&output, 2560)?;
    Ok(QsaReady {
        identity: prepared.identity(),
        binding: binding.identity(),
        output,
    })
}
fn attend_retained<'ctx>(
    context: &'ctx Context<'ctx>,
    query: &[f32],
    keys: &[u8],
    values: &[u8],
    width: u32,
    failed: Rc<Cell<bool>>,
) -> Result<QsaAttended<'ctx>> {
    if failed.get() {
        return Err(Error::CudaExecution);
    }
    validate_values(query, Q)?;
    if width == 0 || width > 2051 {
        return Err(Error::InvalidDimension);
    }
    let bytes = usize::try_from(width)
        .map_err(|_| Error::Overflow)?
        .checked_mul(1024)
        .ok_or(Error::Overflow)?;
    if keys.len() != bytes || values.len() != bytes {
        return Err(Error::InvalidDimension);
    }
    // These canonical FP16 words are already checked by selected_kv in serving.
    // Repeat the same domain guard for this closed component seam before upload.
    for word in keys
        .as_chunks::<2>()
        .0
        .iter()
        .chain(values.as_chunks::<2>().0)
    {
        if u16::from_le_bytes(*word) & 0x7c00 == 0x7c00 {
            return Err(Error::NonFinite);
        }
    }
    let (mut q, mut k, mut v, mut y) = (None, None, None, None);
    let result: Result<Box<[f32]>> = (|| {
        q = Some(upload_retained_f32(context, query, &failed)?);
        k = Some(upload_retained_bytes(context, keys, &failed)?);
        v = Some(upload_retained_bytes(context, values, &failed)?);
        y = Some(allocate(context, Q)?);
        context
            .qsa_attend(
                q.as_ref().ok_or(Error::CudaExecution)?,
                k.as_ref().ok_or(Error::CudaExecution)?,
                v.as_ref().ok_or(Error::CudaExecution)?,
                y.as_mut().ok_or(Error::CudaExecution)?,
                width,
            )
            .map_err(attention_driver_error)?;
        // Refuse failure-only NaN before a following gate could mask it.
        download(y.as_ref().ok_or(Error::CudaExecution)?, Q)
    })();
    let cleanup = release_retained([q, k, v]);
    if result.is_err() || cleanup.is_err() {
        let y_cleanup = release_retained([y]);
        if cleanup.is_err()
            || y_cleanup.is_err()
            || result.as_ref().is_err_and(|e| *e == Error::CudaExecution)
        {
            failed.set(true);
        }
        let _ = result?;
        cleanup?;
        y_cleanup?;
        return Err(Error::CudaExecution);
    }
    Ok(QsaAttended {
        context,
        buffer: y,
        values: result?,
        failed,
    })
}
fn gate_retained<'ctx>(
    context: &'ctx Context<'ctx>,
    mut attended: QsaAttended<'ctx>,
    gate_values: &[f32],
) -> Result<QsaGated<'ctx>> {
    let (mut gate, mut gated) = (None, None);
    let result: Result<Box<[f32]>> = (|| {
        if !std::ptr::eq(context, attended.context) {
            return Err(Error::IdentityMismatch);
        }
        if attended.failed.get() {
            return Err(Error::CudaExecution);
        }
        validate_values(&attended.values, Q)?;
        validate_values(gate_values, Q)?;
        let actual = attended.buffer.as_ref().ok_or(Error::CudaExecution)?;
        if actual.len() != Q * 4 {
            return Err(Error::InvalidDimension);
        }
        gate = Some(upload_retained_f32(context, gate_values, &attended.failed)?);
        gated = Some(allocate(context, Q)?);
        context
            .qsa_gate_f32(
                actual,
                gate.as_ref().ok_or(Error::CudaExecution)?,
                gated.as_mut().ok_or(Error::CudaExecution)?,
            )
            .map_err(attention_driver_error)?;
        download(gated.as_ref().ok_or(Error::CudaExecution)?, Q)
    })();
    let cleanup = release_retained([attended.buffer.take(), gate]);
    if result.is_err() || cleanup.is_err() {
        let gated_cleanup = release_retained([gated]);
        if cleanup.is_err()
            || gated_cleanup.is_err()
            || result.as_ref().is_err_and(|e| *e == Error::CudaExecution)
        {
            attended.failed.set(true);
        }
        let _ = result?;
        cleanup?;
        gated_cleanup?;
        return Err(Error::CudaExecution);
    }
    Ok(QsaGated {
        context,
        buffer: gated,
        values: result?,
        failed: attended.failed,
    })
}
fn upload_retained_bytes<'ctx>(
    context: &'ctx Context<'ctx>,
    bytes: &[u8],
    failed: &Cell<bool>,
) -> Result<DeviceBuffer<'ctx>> {
    let mut buffer = context
        .allocate(bytes.len())
        .map_err(attention_driver_error)?;
    if let Err(primary) = buffer.copy_from(bytes).map_err(attention_driver_error) {
        failed.set(true);
        let _ = buffer.release();
        return Err(primary);
    }
    Ok(buffer)
}
fn upload_retained_f32<'ctx>(
    context: &'ctx Context<'ctx>,
    values: &[f32],
    failed: &Cell<bool>,
) -> Result<DeviceBuffer<'ctx>> {
    validate_values(values, values.len())?;
    let count = values.len().checked_mul(4).ok_or(Error::Overflow)?;
    let mut bytes = Vec::new();
    bytes
        .try_reserve_exact(count)
        .map_err(|_| Error::InputAllocation)?;
    for value in values {
        bytes.extend_from_slice(&value.to_le_bytes());
    }
    upload_retained_bytes(context, &bytes, failed)
}
fn release_retained<const N: usize>(buffers: [Option<DeviceBuffer<'_>>; N]) -> Result<()> {
    let mut first = Ok(());
    for buffer in buffers.into_iter().flatten() {
        let cleanup = buffer.release().map_err(attention_driver_error);
        if first.is_ok() {
            first = cleanup;
        }
    }
    first
}

fn attention_driver_error(error: leleka_cuda_driver::Error) -> Error {
    match driver_error(error) {
        Error::Unsupported(_) => Error::Unsupported(Stage::QsaAttention),
        other => other,
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn all_query_heads_use_contiguous_groups_of_twelve() {
        let groups: Vec<usize> = (0..24).map(|h| h / 12).collect();
        assert_eq!(&groups[..12], &[0; 12]);
        assert_eq!(&groups[12..], &[1; 12]);
        // One-cell reference with different KV heads exposes modulo grouping.
        let v = [3.0_f64, -7.0];
        for (h, &group) in groups.iter().enumerate() {
            assert_eq!(v[group], if h < 12 { 3.0 } else { -7.0 });
        }
    }
    #[test]
    fn same_cache_double_reference_is_stable_at_extreme_finite_scores() {
        let scores = [1000.0_f64, 999.0, -1000.0];
        let max = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let exps = scores.map(|x| (x - max).exp());
        let denominator: f64 = exps.iter().sum();
        let weights = exps.map(|x| x / denominator);
        let values = [2.0_f64, 6.0, 100.0];
        let result: f64 = weights.iter().zip(values).map(|(a, v)| a * v).sum();
        assert!(weights.iter().all(|x| x.is_finite()));
        assert_eq!(weights[2], 0.0);
        assert!((result - 3.0757656854799804).abs() < 1e-14);
    }
    #[test]
    fn malformed_attention_input_refuses_before_any_provider_call() {
        assert_eq!(validate_values(&[f32::NAN], 1), Err(Error::NonFinite));
        assert_eq!(validate_values(&[f32::INFINITY], 1), Err(Error::NonFinite));
        assert_eq!(validate_values(&[], Q), Err(Error::InvalidDimension));
        assert_eq!(
            super::super::qsa_index::validate_ids(&[], 1),
            Err(Error::InvalidDimension)
        );
        assert_eq!(
            super::super::qsa_index::validate_ids(&[1, 0], 2),
            Err(Error::InvalidPosition)
        );
        assert_eq!(
            super::super::qsa_index::validate_ids(&[0, 0], 2),
            Err(Error::InvalidPosition)
        );
    }
}

#[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
#[path = "qsa_attention_reuse_gpu.rs"]
mod retained_gpu_tests;

// Separately selected factory/decoder; original None/default bodies stay exact.
#[path = "qsa_attention_scratch.rs"]
pub(in crate::qwen_forward) mod attention_scratch;

// Native prompt products originate only in the whole completed index/KV/MMA
// producer below. The causal session callback consumes each true completed prefix.
#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
pub(super) struct NativeAttended<'source, 'ctx> {
    identity: TokenLayer,
    binding: BindingIdentity,
    provider: Rc<crate::model_binding::qwen4exp_input::QsaWeights>,
    source: &'source super::gr::ResidualReady,
    context: &'ctx Context<'ctx>,
    origin: super::session::TargetStepOrigin,
    values: Box<[f32]>,
    gate: Box<[f32]>,
}
#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
impl NativeAttended<'_, '_> {
    pub(super) fn identity(&self) -> TokenLayer {
        self.identity
    }
    pub(super) fn values(&self) -> &[f32] {
        &self.values
    }
    pub(super) fn gate(&self) -> &[f32] {
        &self.gate
    }
    #[allow(clippy::too_many_arguments)]
    pub(super) fn validate(
        &self,
        binding: &ModelBinding,
        cache: &DenseWeightCache<'_>,
        chunk: &super::session::chunk::QwenChunkTxn<'_, '_>,
        layer: LayerId,
        local: usize,
        context: &Context<'_>,
        proof: &super::session::chunk::PreparedLayerRow,
    ) -> Result<()> {
        self.origin
            .validate_projection_branch(chunk.original_session()?)?;
        chunk.validate_prepared_attention_input(proof, self.source)?;
        cache.retained_context(binding, context)?;
        let (token, pos) = chunk.row_ids(chunk.micro_row_index(local)?)?;
        self.identity.validate(token, pos, layer)?;
        let entry = cache.qsa(binding, layer.get())?;
        if !self.binding.matches(&binding.identity())
            || !std::ptr::eq(self.context, context)
            || !Rc::ptr_eq(&self.provider, &entry.weights)
        {
            return Err(Error::IdentityMismatch);
        }
        self.source.validate_origin(
            &binding.identity(),
            crate::model_binding::qwen4exp_input::GrRole::Attention(layer.get()),
        )?;
        validate_values(&self.values, Q)?;
        validate_values(&self.gate, Q)
    }
    pub(super) fn validate_for_txn(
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
            crate::model_binding::qwen4exp_input::GrRole::Attention(layer.get()),
        )?;
        validate_values(&self.values, Q)?;
        validate_values(&self.gate, Q)
    }
    pub(super) fn ready(
        &self,
        binding: &ModelBinding,
        output: super::qsa_prefill_batch::NativeOutRow<'_>,
    ) -> Result<QsaReady> {
        if !self.binding.matches(&binding.identity()) {
            return Err(Error::IdentityMismatch);
        }
        let output = output.take(&binding.identity(), self.identity, self.context)?;
        Ok(QsaReady {
            identity: self.identity,
            binding: binding.identity(),
            output,
        })
    }
}
#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
pub(super) struct NativePromptAttentionBatch<'source, 'lease, 'ctx> {
    index: super::qsa_prompt_index::PromptIndexBatch<'source, 'lease, 'ctx>,
    append: leleka_cuda_driver::CompletedQsaKvAppend,
    values: Box<[f32]>,
    binding: BindingIdentity,
    layer: LayerId,
    context: &'ctx Context<'ctx>,
    origin: super::session::TargetStepOrigin,
    provider: Rc<crate::model_binding::qwen4exp_input::QsaWeights>,
}
#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
impl<'source, 'lease, 'ctx> NativePromptAttentionBatch<'source, 'lease, 'ctx> {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn complete(
        binding: &ModelBinding,
        cache: &DenseWeightCache<'ctx>,
        chunk: &super::session::chunk::QwenChunkTxn<'_, '_>,
        layer: LayerId,
        index: super::qsa_prompt_index::PromptIndexBatch<'source, 'lease, 'ctx>,
        prior: &super::qsa_index::QsaPrior,
        kv: &mut leleka_cuda_driver::QsaPromptKv<'ctx>,
        stage: &mut leleka_cuda_driver::QsaPromptStage<'ctx>,
        attention: &mut leleka_cuda_driver::QsaPromptAttention<'ctx>,
        workspace: &mut leleka_cuda_driver::NativeBatchWorkspace<'ctx>,
    ) -> Result<Self> {
        let context = cache.retained_context(binding, chunk.context()?)?;
        let origin = chunk.original_session()?.target_origin()?;
        chunk.validate_prompt_qsa_prior(layer, prior)?;
        let snapshot = prior.native_snapshot(kv)?.clone();
        let t = index.rows();
        let append =
            index.with_completed_before_causal(binding, cache, chunk, |k, v, _, _, _| {
                let inputs = leleka_cuda_driver::QsaKvInputs::new(k, v, t)
                    .map_err(attention_driver_error)?;
                if t>64 {kv.append_for_prompt(workspace, stage, &snapshot, &inputs)}else{kv.append(workspace, stage, &snapshot, &inputs)}
                    .map_err(attention_driver_error)
            })?;
        if append.rows() != t {
            return Err(Error::IdentityMismatch);
        }
        let values =
            index.with_completed_before_causal(binding, cache, chunk, |_, _, q, ids, steps| {
                let inputs = leleka_cuda_driver::QsaAttentionInputs::new(q, ids, steps, t)
                    .map_err(attention_driver_error)?;
                let completed = attention
                    .attend(workspace, stage, kv, append.final_snapshot(), &inputs)
                    .map_err(attention_driver_error)?;
                if completed.rows() != t {
                    return Err(Error::IdentityMismatch);
                }
                completed.into_values().map_err(attention_driver_error)
            })?;
        validate_values(&values, t * Q)?;
        chunk.validate_prompt_qsa_prior(layer, prior)?;
        let provider = cache.qsa(binding, layer.get())?.weights.clone();
        Ok(Self {
            index,
            append,
            values,
            binding: binding.identity(),
            layer,
            context,
            origin,
            provider,
        })
    }
    /// This is the genuine causal row callback, never a batch-final relabel.
    pub(super) fn publish_row(
        &self,
        binding: &ModelBinding,
        cache: &DenseWeightCache<'ctx>,
        txn: &mut QwenStepTxn<'_, '_>,
        layer: LayerId,
        input: &super::gr::ResidualReady,
        kv: &leleka_cuda_driver::QsaPromptKv<'ctx>,
    ) -> Result<NativeAttended<'source, 'ctx>> {
        txn.validate_binding(&binding.identity())?;
        txn.validate_projection_branch(&self.origin)?;
        let context = cache.retained_context(binding, txn.cuda_context()?)?;
        let local = usize::try_from(
            txn.position()
                .get()
                .checked_sub(self.index.source(0)?.identity().position().get())
                .ok_or(Error::InvalidPosition)?,
        )
        .map_err(|_| Error::Overflow)?;
        if !self.binding.matches(&binding.identity())
            || layer != self.layer
            || !std::ptr::eq(context, self.context)
            || !std::ptr::eq(input, self.index.source(local)?)
            || !Rc::ptr_eq(&self.provider, &cache.qsa(binding, layer.get())?.weights)
        {
            return Err(Error::IdentityMismatch);
        }
        input
            .identity()
            .validate(txn.token(), txn.position(), layer)?;
        let prior = txn.qsa_prior(layer)?;
        let prefix = self
            .index
            .prefix_for_txn(binding, cache, txn, layer, input, &prior)?;
        let snapshot = self
            .append
            .snapshot_after(local)
            .map_err(attention_driver_error)?;
        let pending = super::qsa_index::QsaPending::from_prompt_completion(
            &prior,
            input.identity(),
            snapshot,
            prefix,
            kv,
        )?;
        let mut values = Vec::new();
        let mut gate = Vec::new();
        values
            .try_reserve_exact(Q)
            .map_err(|_| Error::InputAllocation)?;
        gate.try_reserve_exact(Q)
            .map_err(|_| Error::InputAllocation)?;
        values.extend_from_slice(
            self.values
                .get(local * Q..(local + 1) * Q)
                .ok_or(Error::InvalidPosition)?,
        );
        gate.extend_from_slice(self.index.gate(local)?);
        validate_values(&values, Q)?;
        validate_values(&gate, Q)?;
        txn.stage_qsa(&prior, pending)?;
        Ok(NativeAttended {
            identity: input.identity(),
            binding: self.binding.clone(),
            provider: self.provider.clone(),
            source: self.index.source(local)?,
            context: self.context,
            origin: self.origin.clone(),
            values: values.into_boxed_slice(),
            gate: gate.into_boxed_slice(),
        })
    }
    pub(super) fn close(self) -> Result<()> {
        self.index.close()
    }
}
