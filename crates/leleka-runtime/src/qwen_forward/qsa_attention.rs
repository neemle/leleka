//! Selected qsa_attend baseline over the exact candidate FP16 cache.
#![allow(dead_code)]
use super::contract::{Error, LayerId, Result, Stage, TokenLayer};
use super::dense_weight_cache::DenseWeightCache;
use super::qsa_index::{
    QsaPrepared, admit_budget, allocate, download, driver_error, project, project_cached_out,
    release, upload, upload_bytes, validate_values,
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
    pub(super) fn decode(
        binding: &ModelBinding,
        layer: LayerId,
        prepared: QsaPrepared,
        txn: &mut QwenStepTxn,
        cache: Option<&DenseWeightCache<'_>>,
    ) -> Result<QsaReady> {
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

#[cfg(all(test, target_os = "linux", target_arch = "x86_64"))]
#[path = "qsa_attention_reuse_gpu.rs"]
mod retained_gpu_tests;
