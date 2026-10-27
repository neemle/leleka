//! Sealed dense draft attention and an immutable, uncommitted K/V candidate.
#![allow(dead_code)]
use super::moe_weight_cache::MoeWeightCache;
use super::{
    contract::{Error, Result, Stage},
    mtp::{
        DenseKv, MtpFrame, MtpSession, f32_weights, preflight, project, project_attention_output,
        reserve,
    },
    mtp_gr::MtpAttentionRead,
    qsa_index::{
        allocate, binding_error, download, download_bytes, driver_error, release, upload,
        upload_bytes, validate_values,
    },
    session::QwenSession,
};
use crate::model_binding::qwen4exp_input::{ModelBinding, MtpKind, MtpRole};
use leleka_cuda_driver::{Context, DeviceBuffer};
use std::{cell::Cell, rc::Rc};
const N: usize = 2560;
const Q: usize = 24 * 256;
const KV: usize = 2 * 256;
const HALF_CELL: usize = KV * 2;
const WINDOW: usize = 32768;

/// Carries pending K/V only. Attention success cannot commit a draft position.
pub(super) struct MtpAttentionReady {
    frame: MtpFrame,
    output: Box<[f32]>,
    streams: Box<[f32]>,
    inject: [f32; 4],
    pending: DenseKv,
}
impl MtpAttentionReady {
    pub(super) fn frame(&self) -> &MtpFrame {
        &self.frame
    }
    pub(super) fn output(&self) -> &[f32] {
        &self.output
    }
    pub(super) fn streams(&self) -> &[f32] {
        &self.streams
    }
    pub(super) fn inject(&self) -> &[f32] {
        &self.inject
    }
    pub(super) fn pending_kv(&self) -> &DenseKv {
        &self.pending
    }
    pub(super) fn into_pending_kv(self) -> DenseKv {
        self.pending
    }
}
pub(super) struct MtpAttentionStage;
impl MtpAttentionStage {
    pub(super) fn run(
        binding: &ModelBinding,
        input: &MtpAttentionRead,
        draft: &MtpSession,
        session: &QwenSession<'_>,
        cache: &MoeWeightCache<'_>,
        failed: Rc<Cell<bool>>,
    ) -> Result<MtpAttentionReady> {
        input.frame().validate(binding, session)?;
        let prior = draft.prior(input.frame())?;
        validate_values(input.mixed(), N)?;
        validate_values(input.streams(), 4 * N)?;
        validate_values(input.inject(), 4)?;
        let geometry = geometry(input.frame().position().get())?;
        let pack = binding.mtp_weights().map_err(binding_error)?;
        // All exact descriptors and opaque prior admitted before row access/CUDA.
        for (role, expected) in [
            (MtpRole::KeyProjection, (MtpKind::Q8_0, KV, N)),
            (MtpRole::ValueProjection, (MtpKind::Q8_0, KV, N)),
            (MtpRole::QueryProjection, (MtpKind::Q8_0, 2 * Q, N)),
            (MtpRole::AttentionOutput, (MtpKind::Q8_0, N, Q)),
            (MtpRole::KeyNorm, (MtpKind::F32, 1, 256)),
            (MtpRole::QueryNorm, (MtpKind::F32, 1, 256)),
        ] {
            if pack.dense_shape(binding, role).map_err(binding_error)? != expected {
                return Err(Error::InvalidDimension);
            }
        }
        let context = session.mtp_context()?;
        let ring_enabled = cache.has_mtp_kv_ring()?;
        let temporary_bytes = if ring_enabled {
            geometry
                .device_bytes
                .checked_sub(2 * geometry.half_bytes)
                .ok_or(Error::Overflow)?
        } else {
            geometry.device_bytes
        };
        preflight(context, temporary_bytes)?;
        // Preserve the source K/V-before-query sequence. No indexer, sparse
        // selection, rotation/INT8/Q4 cache, or target QSA state is substituted.
        let k = project(
            context,
            binding,
            MtpRole::KeyProjection,
            input.mixed(),
            cache,
        )?;
        let v = project(
            context,
            binding,
            MtpRole::ValueProjection,
            input.mixed(),
            cache,
        )?;
        let kgamma = f32_weights(binding, MtpRole::KeyNorm, cache)?;
        let (_, _, _, kw) = cache.mtp_matrix(binding, context, MtpRole::KeyNorm)?;
        let k = norm_rope(context, &k, &kgamma, kw, geometry.position, false)?;
        let (key, value) = pack_kv(context, &k, &v)?;
        let pending = prior.append(input.frame(), key, value)?;
        let host_window = if ring_enabled {
            cache.prepare_mtp_kv(binding, context, &pending, input.frame())?;
            None
        } else {
            let window = pending.window(input.frame())?;
            validate_window(&window.0, &window.1, &geometry)?;
            Some(window)
        };
        let full = project(
            context,
            binding,
            MtpRole::QueryProjection,
            input.mixed(),
            cache,
        )?;
        let (q, gate) = split(context, &full)?;
        let qgamma = f32_weights(binding, MtpRole::QueryNorm, cache)?;
        let (_, _, _, qw) = cache.mtp_matrix(binding, context, MtpRole::QueryNorm)?;
        let q = norm_rope(context, &q, &qgamma, qw, geometry.position, true)?;
        let attention = if let Some((keys, values)) = host_window {
            attend_retained(context, &q, &keys, &values, &geometry, failed)?
        } else {
            attend_ring_retained(
                context,
                &q,
                &geometry,
                failed,
                binding,
                cache,
                &pending,
                input.frame(),
            )?
        };
        let gated = MtpGated {
            frame: input.frame().clone(),
            numeric: gate_retained(context, attention, &gate)?,
        };
        let result = project_attention_output(context, binding, session, &gated, cache);
        let cleanup = gated.close();
        let output = result?;
        cleanup?;
        validate_values(&output, N)?;
        input.frame().validate(binding, session)?;
        draft.prior(input.frame())?;
        let mut streams = reserve(4 * N)?;
        streams.extend_from_slice(input.streams());
        let inject = input
            .inject()
            .try_into()
            .map_err(|_| Error::InvalidDimension)?;
        Ok(MtpAttentionReady {
            frame: input.frame().clone(),
            output,
            streams: streams.into_boxed_slice(),
            inject,
            pending,
        })
    }
}
/// Actual scalar K/V cell, reusable by the closed prefill coverage owner.
/// No causal prior is needed: keys/values depend only on this authenticated row.
pub(super) fn produce_kv_cell(
    binding: &ModelBinding,
    input: &MtpAttentionRead,
    session: &QwenSession<'_>,
    cache: &MoeWeightCache<'_>,
) -> Result<PackedKv> {
    input.frame().validate(binding, session)?;
    validate_values(input.mixed(), N)?;
    validate_values(input.streams(), 4 * N)?;
    validate_values(input.inject(), 4)?;
    let geometry = geometry(input.frame().position().get())?;
    let pack = binding.mtp_weights().map_err(binding_error)?;
    for (role, expected) in [
        (MtpRole::KeyProjection, (MtpKind::Q8_0, KV, N)),
        (MtpRole::ValueProjection, (MtpKind::Q8_0, KV, N)),
        (MtpRole::KeyNorm, (MtpKind::F32, 1, 256)),
    ] {
        if pack.dense_shape(binding, role).map_err(binding_error)? != expected {
            return Err(Error::InvalidDimension);
        }
    }
    let context = session.mtp_context()?;
    preflight(context, 2 * 1024 * 1024)?;
    let k = project(
        context,
        binding,
        MtpRole::KeyProjection,
        input.mixed(),
        cache,
    )?;
    let v = project(
        context,
        binding,
        MtpRole::ValueProjection,
        input.mixed(),
        cache,
    )?;
    let kgamma = f32_weights(binding, MtpRole::KeyNorm, cache)?;
    let (_, _, _, kw) = cache.mtp_matrix(binding, context, MtpRole::KeyNorm)?;
    let k = norm_rope(context, &k, &kgamma, kw, geometry.position, false)?;
    let result = pack_kv(context, &k, &v)?;
    input.frame().validate(binding, session)?;
    Ok(result)
}
// Only the real attention/gate helpers can construct these numeric owners.
// Host readbacks are canonical finite witnesses of these exact buffers.
pub(super) struct MtpGated<'ctx> {
    frame: MtpFrame,
    numeric: RetainedGated<'ctx>,
}
impl MtpGated<'_> {
    pub(super) fn validate(&self, binding: &ModelBinding, session: &QwenSession<'_>) -> Result<()> {
        self.frame.validate(binding, session)
    }
    pub(super) fn numeric(&self) -> &RetainedGated<'_> {
        &self.numeric
    }
    fn close(self) -> Result<()> {
        self.numeric.close()
    }
}
struct RetainedAttended<'ctx> {
    context: &'ctx Context<'ctx>,
    buffer: Option<DeviceBuffer<'ctx>>,
    values: Box<[f32]>,
    failed: Rc<Cell<bool>>,
}
impl RetainedAttended<'_> {
    fn values(&self) -> &[f32] {
        &self.values
    }
    #[cfg(test)]
    fn close(mut self) -> Result<()> {
        close_transport(self.buffer.take(), &self.failed)
    }
}
impl Drop for RetainedAttended<'_> {
    fn drop(&mut self) {
        let _ = release_transport([self.buffer.take()], &self.failed);
    }
}
pub(super) struct RetainedGated<'ctx> {
    context: &'ctx Context<'ctx>,
    buffer: Option<DeviceBuffer<'ctx>>,
    values: Box<[f32]>,
    failed: Rc<Cell<bool>>,
}
impl RetainedGated<'_> {
    pub(super) fn values(&self) -> &[f32] {
        &self.values
    }
    pub(super) fn buffer(&self, context: &Context<'_>) -> Result<&DeviceBuffer<'_>> {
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
        validate_values(self.values(), Q)?;
        Ok(buffer)
    }
    pub(super) fn failure_flag(&self) -> &Cell<bool> {
        &self.failed
    }
    pub(super) fn close(mut self) -> Result<()> {
        close_transport(self.buffer.take(), &self.failed)
    }
}
impl Drop for RetainedGated<'_> {
    fn drop(&mut self) {
        let _ = release_transport([self.buffer.take()], &self.failed);
    }
}
fn release_transport<const C: usize>(
    buffers: [Option<DeviceBuffer<'_>>; C],
    failed: &Cell<bool>,
) -> Result<()> {
    let mut error = None;
    for buffer in buffers.into_iter().flatten() {
        if let Err(e) = buffer.release().map_err(attention_driver_error) {
            failed.set(true);
            error.get_or_insert(e);
        }
    }
    error.map_or(Ok(()), Err)
}
fn close_transport(buffer: Option<DeviceBuffer<'_>>, failed: &Cell<bool>) -> Result<()> {
    let primary = failed.get().then_some(Error::CudaExecution);
    let cleanup = release_transport([buffer], failed);
    primary.map_or(cleanup, Err)
}
fn note_transport<T>(result: &Result<T>, failed: &Cell<bool>) {
    if result.as_ref().is_err_and(|e| *e == Error::CudaExecution) {
        failed.set(true);
    }
}
fn upload_transport<'ctx>(
    context: &'ctx Context<'ctx>,
    bytes: &[u8],
    failed: &Cell<bool>,
) -> Result<DeviceBuffer<'ctx>> {
    if failed.get() {
        return Err(Error::CudaExecution);
    }
    let mut buffer = context
        .allocate(bytes.len())
        .map_err(attention_driver_error)?;
    let copy = buffer.copy_from(bytes).map_err(attention_driver_error);
    note_transport(&copy, failed);
    if let Err(primary) = copy {
        let _ = release_transport([Some(buffer)], failed);
        return Err(primary);
    }
    Ok(buffer)
}
fn upload_transport_f32<'ctx>(
    context: &'ctx Context<'ctx>,
    values: &[f32],
    failed: &Cell<bool>,
) -> Result<DeviceBuffer<'ctx>> {
    let mut bytes = reserve(values.len().checked_mul(4).ok_or(Error::Overflow)?)?;
    for value in values {
        bytes.extend_from_slice(&value.to_le_bytes());
    }
    upload_transport(context, &bytes, failed)
}
fn attend_retained<'ctx>(
    context: &'ctx Context<'ctx>,
    query: &[f32],
    keys: &[u8],
    values: &[u8],
    geometry: &DenseGeometry,
    failed: Rc<Cell<bool>>,
) -> Result<RetainedAttended<'ctx>> {
    if failed.get() {
        return Err(Error::CudaExecution);
    }
    validate_values(query, Q)?;
    validate_window(keys, values, geometry)?;
    preflight(context, geometry.device_bytes)?;
    let (mut q, mut k, mut v, mut y) = (None, None, None, None);
    let result = (|| {
        q = Some(upload_transport_f32(context, query, &failed)?);
        k = Some(upload_transport(context, keys, &failed)?);
        v = Some(upload_transport(context, values, &failed)?);
        y = Some(allocate(context, Q)?);
        context
            .mtp_dense_attend_f16(
                q.as_ref().ok_or(Error::CudaExecution)?,
                k.as_ref().ok_or(Error::CudaExecution)?,
                v.as_ref().ok_or(Error::CudaExecution)?,
                y.as_mut().ok_or(Error::CudaExecution)?,
                geometry.position,
            )
            .map_err(attention_driver_error)?;
        download(y.as_ref().ok_or(Error::CudaExecution)?, Q)
    })();
    note_transport(&result, &failed);
    let cleanup = release_transport([q, k, v], &failed);
    if result.is_err() || cleanup.is_err() {
        let y_cleanup = release_transport([y], &failed);
        let _ = result?;
        cleanup?;
        y_cleanup?;
        return Err(Error::CudaExecution);
    }
    Ok(RetainedAttended {
        context,
        buffer: y,
        values: result?,
        failed,
    })
}
// Numeric query/attend/gate/output remains the existing sequence. Only the
// canonical K/V ownership moves to the actor's bounded transport mirror.
#[allow(clippy::too_many_arguments)]
fn attend_ring_retained<'ctx>(
    context: &'ctx Context<'ctx>,
    query: &[f32],
    geometry: &DenseGeometry,
    failed: Rc<Cell<bool>>,
    binding: &ModelBinding,
    cache: &MoeWeightCache<'_>,
    pending: &DenseKv,
    frame: &MtpFrame,
) -> Result<RetainedAttended<'ctx>> {
    if failed.get() {
        return Err(Error::CudaExecution);
    }
    validate_values(query, Q)?;
    preflight(
        context,
        geometry
            .device_bytes
            .checked_sub(2 * geometry.half_bytes)
            .ok_or(Error::Overflow)?,
    )?;
    let (mut q, mut y) = (None, None);
    let result = (|| {
        q = Some(upload_transport_f32(context, query, &failed)?);
        y = Some(allocate(context, Q)?);
        cache.attend_mtp_kv(
            binding,
            context,
            pending,
            frame,
            q.as_ref().ok_or(Error::CudaExecution)?,
            y.as_mut().ok_or(Error::CudaExecution)?,
        )?;
        download(y.as_ref().ok_or(Error::CudaExecution)?, Q)
    })();
    note_transport(&result, &failed);
    let cleanup = release_transport([q], &failed);
    if result.is_err() || cleanup.is_err() {
        let y_cleanup = release_transport([y], &failed);
        let _ = result?;
        cleanup?;
        y_cleanup?;
        return Err(Error::CudaExecution);
    }
    Ok(RetainedAttended {
        context,
        buffer: y,
        values: result?,
        failed,
    })
}
fn gate_retained<'ctx>(
    context: &'ctx Context<'ctx>,
    mut attended: RetainedAttended<'ctx>,
    gate: &[f32],
) -> Result<RetainedGated<'ctx>> {
    let failed = Rc::clone(&attended.failed);
    let (mut gate_buffer, mut gated) = (None, None);
    let result = (|| {
        if !std::ptr::eq(attended.context, context) {
            return Err(Error::IdentityMismatch);
        }
        if failed.get() {
            return Err(Error::CudaExecution);
        }
        validate_values(attended.values(), Q)?;
        validate_values(gate, Q)?;
        let source = attended.buffer.as_ref().ok_or(Error::CudaExecution)?;
        if source.len() != Q * 4 {
            return Err(Error::InvalidDimension);
        }
        gate_buffer = Some(upload_transport_f32(context, gate, &failed)?);
        gated = Some(allocate(context, Q)?);
        context
            .qsa_gate_f32(
                source,
                gate_buffer.as_ref().ok_or(Error::CudaExecution)?,
                gated.as_mut().ok_or(Error::CudaExecution)?,
            )
            .map_err(attention_driver_error)?;
        download(gated.as_ref().ok_or(Error::CudaExecution)?, Q)
    })();
    note_transport(&result, &failed);
    let cleanup = release_transport([attended.buffer.take(), gate_buffer], &failed);
    if result.is_err() || cleanup.is_err() {
        let gated_cleanup = release_transport([gated], &failed);
        let _ = result?;
        cleanup?;
        gated_cleanup?;
        return Err(Error::CudaExecution);
    }
    Ok(RetainedGated {
        context,
        buffer: gated,
        values: result?,
        failed,
    })
}

fn attention_driver_error(error: leleka_cuda_driver::Error) -> Error {
    match driver_error(error) {
        Error::Unsupported(_) => Error::Unsupported(Stage::QsaAttention),
        other => other,
    }
}
struct DenseGeometry {
    position: u32,
    width: usize,
    half_bytes: usize,
    scratch: usize,
    device_bytes: usize,
}
fn geometry(position: u64) -> Result<DenseGeometry> {
    if position >= crate::qwen_forward::contract::serving_cells() {
        return Err(Error::InvalidPosition);
    }
    let position = u32::try_from(position).map_err(|_| Error::InvalidPosition)?;
    let width = usize::try_from(position)
        .map_err(|_| Error::Overflow)?
        .checked_add(1)
        .ok_or(Error::Overflow)?
        .min(WINDOW);
    let half_bytes = width.checked_mul(HALF_CELL).ok_or(Error::Overflow)?;
    let scratch = width
        .div_ceil(64)
        .checked_mul(24)
        .and_then(|n| n.checked_mul(256 + 2))
        .and_then(|n| n.checked_mul(4))
        .and_then(|n| n.checked_add(256))
        .ok_or(Error::Overflow)?;
    // Two causal half windows + exact driver chunk/merge scratch + Q/output;
    // 2MiB covers all fixed norm/split/pack/gate and bounded projection tiles.
    let device_bytes = half_bytes
        .checked_mul(2)
        .and_then(|n| n.checked_add(scratch))
        .and_then(|n| n.checked_add(2 * Q * 4))
        .and_then(|n| n.checked_add(2 * 1024 * 1024))
        .ok_or(Error::Overflow)?;
    Ok(DenseGeometry {
        position,
        width,
        half_bytes,
        scratch,
        device_bytes,
    })
}
fn validate_window(keys: &[u8], values: &[u8], geometry: &DenseGeometry) -> Result<()> {
    if keys.len() != geometry.half_bytes || values.len() != geometry.half_bytes {
        return Err(Error::InvalidDimension);
    }
    for bytes in [keys, values] {
        if bytes
            .as_chunks::<2>()
            .0
            .iter()
            .any(|word| u16::from_le_bytes(*word) & 0x7c00 == 0x7c00)
        {
            return Err(Error::NonFinite);
        }
    }
    Ok(())
}
fn norm_rope(
    context: &Context<'_>,
    values: &[f32],
    gamma: &[f32],
    gamma_device: &DeviceBuffer<'_>,
    position: u32,
    query: bool,
) -> Result<Box<[f32]>> {
    let count = if query { Q } else { KV };
    validate_values(values, count)?;
    validate_values(gamma, 256)?;
    let x = upload(context, values)?;
    let mut norm = allocate(context, count)?;
    let mut rope = allocate(context, count)?;
    let result: Result<Box<[f32]>> = (|| {
        if query {
            context.qsa_norm_q(&x, gamma_device, &mut norm)
        } else {
            context.qsa_norm_k(&x, gamma_device, &mut norm)
        }
        .map_err(attention_driver_error)?;
        download(&norm, count)?;
        if query {
            context.qsa_rope_q(&norm, position, &mut rope)
        } else {
            context.qsa_rope_k(&norm, position, &mut rope)
        }
        .map_err(attention_driver_error)?;
        download(&rope, count)
    })();
    let cleanup = release([x, norm, rope]);
    let result = result?;
    cleanup?;
    Ok(result)
}
type PackedKv = (Box<[u8]>, Box<[u8]>);
fn pack_kv(context: &Context<'_>, k: &[f32], v: &[f32]) -> Result<PackedKv> {
    validate_values(k, KV)?;
    validate_values(v, KV)?;
    let k = upload(context, k)?;
    let v = upload(context, v)?;
    let mut key = context
        .allocate(HALF_CELL)
        .map_err(attention_driver_error)?;
    let mut value = context
        .allocate(HALF_CELL)
        .map_err(attention_driver_error)?;
    let result: Result<PackedKv> = (|| {
        context
            .qsa_pack_kv(&k, &v, &mut key, &mut value)
            .map_err(attention_driver_error)?;
        Ok((
            download_bytes(&key, HALF_CELL)?,
            download_bytes(&value, HALF_CELL)?,
        ))
    })();
    let cleanup = release([k, v, key, value]);
    let result = result?;
    cleanup?;
    Ok(result)
}
type QGate = (Box<[f32]>, Box<[f32]>);
fn split(context: &Context<'_>, full: &[f32]) -> Result<QGate> {
    validate_values(full, 2 * Q)?;
    let full = upload(context, full)?;
    let mut q = allocate(context, Q)?;
    let mut gate = allocate(context, Q)?;
    let result: Result<QGate> = (|| {
        context
            .qsa_split_q_gate(&full, &mut q, &mut gate)
            .map_err(attention_driver_error)?;
        Ok((download(&q, Q)?, download(&gate, Q)?))
    })();
    let cleanup = release([full, q, gate]);
    let result = result?;
    cleanup?;
    Ok(result)
}
fn attend(
    context: &Context<'_>,
    q: &[f32],
    keys: &[u8],
    values: &[u8],
    geometry: &DenseGeometry,
) -> Result<Box<[f32]>> {
    validate_values(q, Q)?;
    validate_window(keys, values, geometry)?;
    // Actual current allocation accounting includes every live caller buffer;
    // the safe facade additionally charges all internal scratch allocations.
    preflight(context, geometry.device_bytes)?;
    let q = upload(context, q)?;
    let keys = upload_bytes(context, keys)?;
    let values = upload_bytes(context, values)?;
    let mut out = allocate(context, Q)?;
    let result: Result<Box<[f32]>> = (|| {
        context
            .mtp_dense_attend_f16(&q, &keys, &values, &mut out, geometry.position)
            .map_err(attention_driver_error)?;
        download(&out, Q)
    })();
    let cleanup = release([q, keys, values, out]);
    let result = result?;
    cleanup?;
    Ok(result)
}
fn apply_gate(context: &Context<'_>, values: &[f32], gate: &[f32]) -> Result<Box<[f32]>> {
    validate_values(values, Q)?;
    validate_values(gate, Q)?;
    let x = upload(context, values)?;
    let gate = upload(context, gate)?;
    let mut out = allocate(context, Q)?;
    let result: Result<Box<[f32]>> = (|| {
        context
            .qsa_gate_f32(&x, &gate, &mut out)
            .map_err(attention_driver_error)?;
        download(&out, Q)
    })();
    let cleanup = release([x, gate, out]);
    let result = result?;
    cleanup?;
    Ok(result)
}
#[cfg(test)]
#[path = "mtp_attention_reuse_gpu.rs"]
mod reuse_gpu_tests;

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn mtp_attention_new_causal_geometry_and_budget_boundaries() {
        for (position, width, half_bytes, scratch) in [
            (0, 1, 1024, 25024),
            (62, 63, 64512, 25024),
            (63, 64, 65536, 25024),
            (64, 65, 66560, 49792),
            (32766, 32767, 33553408, 12681472),
            (32767, 32768, 33554432, 12681472),
            (32768, 32768, 33554432, 12681472),
            (262143, 32768, 33554432, 12681472),
        ] {
            let g = geometry(position).unwrap();
            assert_eq!(
                (g.width, g.half_bytes, g.scratch),
                (width, half_bytes, scratch)
            );
            assert_eq!(g.device_bytes, 2 * half_bytes + scratch + 49152 + 2097152);
        }
        for position in [crate::qwen_forward::contract::serving_cells(), u32::MAX as u64, u64::MAX] {
            assert!(matches!(geometry(position), Err(Error::InvalidPosition)));
        }
    }
    #[test]
    fn mtp_attention_new_window_shape_halfdomains_and_caller_preservation() {
        let g = geometry(0).unwrap();
        let mut keys = vec![0u8; 1024];
        let mut values = vec![0u8; 1024];
        for (i, word) in [0x0001u16, 0x8000, 0x0400, 0x7bff].into_iter().enumerate() {
            keys[2 * i..2 * i + 2].copy_from_slice(&word.to_le_bytes());
            values[1022 - 2 * i..1024 - 2 * i].copy_from_slice(&word.to_le_bytes());
        }
        assert!(validate_window(&keys, &values, &g).is_ok());
        assert_eq!(
            validate_window(&keys[..1023], &values, &g),
            Err(Error::InvalidDimension)
        );
        for word in [0x7c00u16, 0xfc00, 0x7e00] {
            let mut bad = values.clone();
            bad[1022..].copy_from_slice(&word.to_le_bytes());
            let before = bad.clone();
            assert_eq!(validate_window(&keys, &bad, &g), Err(Error::NonFinite));
            assert_eq!(bad, before);
        }
    }
}
