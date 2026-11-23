//! The MTP draft attention stage: runs one dense draft attention row over the read of the source row and returns
//! `MtpAttentionReady`, which carries a pending K/V cell and never commits a draft position. Admits every pinned
//! descriptor before CUDA work, produces the K/V cell and Q and gate of the row, and owns the retained attended and
//! gated buffers until they are closed.

use super::{
    Cell, Context, DenseGeometry, DenseKv, DeviceBuffer, Error, KV, KvWindow, ModelBinding, MoeWeightCache,
    MtpAttentionRead, MtpAttentionReady, MtpAttentionStage, MtpFrame, MtpGated, MtpKind, MtpRole, MtpSession,
    MtpStepOwners, N, NormGamma, PackedKv, Q, QGate, QwenSession, Rc, Result, RetainedAttended, RetainedGated,
    RingSource, attend_retained, attend_ring_retained, binding_error, close_transport, f32_weights, gate_retained,
    geometry, norm_rope, pack_kv, preflight, project, project_attention_output, release_transport, reserve, split,
    validate_values, validate_window,
};

impl MtpAttentionReady {
    pub(in super::super) fn frame(&self) -> &MtpFrame {
        &self.frame
    }
    pub(in super::super) fn output(&self) -> &[f32] {
        &self.output
    }
    pub(in super::super) fn streams(&self) -> &[f32] {
        &self.streams
    }
    pub(in super::super) fn inject(&self) -> &[f32] {
        &self.inject
    }
    pub(in super::super) fn pending_kv(&self) -> &DenseKv {
        &self.pending
    }
    pub(in super::super) fn into_pending_kv(self) -> DenseKv {
        self.pending
    }
}
fn validate_read_values(input: &MtpAttentionRead) -> Result<()> {
    validate_values(input.mixed(), N)?;
    validate_values(input.streams(), 4 * N)?;
    validate_values(input.inject(), 4)
}
/// Every exact descriptor of the pinned pack admitted before row access/CUDA.
fn check_roles(binding: &ModelBinding, expected: &[(MtpRole, (MtpKind, usize, usize))]) -> Result<()> {
    let pack = binding.mtp_weights().map_err(binding_error)?;
    for (role, expected) in expected {
        if pack.dense_shape(binding, *role).map_err(binding_error)? != *expected {
            return Err(Error::InvalidDimension);
        }
    }
    Ok(())
}
/// The K/V projections, K norm/rope and the packed half-precision cell of one row; the source K/V-before-query
/// sequence. No indexer, sparse selection, rotation/INT8/Q4 cache, or target QSA state is substituted.
fn packed_kv(
    context: &Context<'_>,
    binding: &ModelBinding,
    input: &MtpAttentionRead,
    (position, cache): (u32, &MoeWeightCache<'_>),
) -> Result<PackedKv> {
    let k = project(context, binding, MtpRole::KeyProjection, input.mixed(), cache)?;
    let v = project(context, binding, MtpRole::ValueProjection, input.mixed(), cache)?;
    let kgamma = f32_weights(binding, MtpRole::KeyNorm, cache)?;
    let (_, _, _, kw) = cache.mtp_matrix(binding, context, MtpRole::KeyNorm)?;
    let k = norm_rope(context, &k, NormGamma { host: &kgamma, device: kw }, position, false)?;
    pack_kv(context, &k, &v)
}
/// Q and its gate: the query projection split, then the Q norm/rope.
fn query_gate(
    context: &Context<'_>,
    binding: &ModelBinding,
    input: &MtpAttentionRead,
    (position, cache): (u32, &MoeWeightCache<'_>),
) -> Result<QGate> {
    let full = project(context, binding, MtpRole::QueryProjection, input.mixed(), cache)?;
    let (q, gate) = split(context, &full)?;
    let qgamma = f32_weights(binding, MtpRole::QueryNorm, cache)?;
    let (_, _, _, qw) = cache.mtp_matrix(binding, context, MtpRole::QueryNorm)?;
    Ok((norm_rope(context, &q, NormGamma { host: &qgamma, device: qw }, position, true)?, gate))
}
/// Frame, prior and descriptor admission, then the context and the budget of the temporary buffers.
fn admit_run<'a, 'd>(
    binding: &ModelBinding,
    input: &MtpAttentionRead,
    (draft, session): (&'a MtpSession, &'a QwenSession<'d>),
    cache: &MoeWeightCache<'_>,
) -> Result<(&'a DenseKv, DenseGeometry, &'a Context<'d>, bool)> {
    input.frame().validate(binding, session)?;
    let prior = draft.prior(input.frame())?;
    validate_read_values(input)?;
    let geometry = geometry(input.frame().position().get(), binding.input_constants().bound_cells())?;
    check_roles(
        binding,
        &[
            (MtpRole::KeyProjection, (MtpKind::Q8_0, KV, N)),
            (MtpRole::ValueProjection, (MtpKind::Q8_0, KV, N)),
            (MtpRole::QueryProjection, (MtpKind::Q8_0, 2 * Q, N)),
            (MtpRole::AttentionOutput, (MtpKind::Q8_0, N, Q)),
            (MtpRole::KeyNorm, (MtpKind::F32, 1, 256)),
            (MtpRole::QueryNorm, (MtpKind::F32, 1, 256)),
        ],
    )?;
    let context = session.mtp_context()?;
    let ring_enabled = cache.has_mtp_kv_ring()?;
    preflight(context, temporary_bytes(&geometry, ring_enabled)?)?;
    Ok((prior, geometry, context, ring_enabled))
}
fn temporary_bytes(geometry: &DenseGeometry, ring_enabled: bool) -> Result<usize> {
    if ring_enabled {
        geometry.device_bytes.checked_sub(2 * geometry.half_bytes).ok_or(Error::Overflow)
    } else {
        Ok(geometry.device_bytes)
    }
}
/// The host half windows of the candidate, or none when the actor's bounded ring mirrors them.
fn host_window(
    (binding, context, cache): (&ModelBinding, &Context<'_>, &MoeWeightCache<'_>),
    (pending, frame, geometry): (&DenseKv, &MtpFrame, &DenseGeometry),
    ring_enabled: bool,
) -> Result<Option<PackedKv>> {
    if ring_enabled {
        cache.prepare_mtp_kv(binding, context, pending, frame)?;
        return Ok(None);
    }
    let window = pending.window(frame)?;
    validate_window(&window.0, &window.1, geometry)?;
    Ok(Some(window))
}
/// Attention output through the closed AttentionOutput consumer; the gated owner is closed after use.
fn gated_output<'ctx>(
    context: &'ctx Context<'ctx>,
    (binding, session, cache): (&ModelBinding, &QwenSession<'_>, &MoeWeightCache<'_>),
    frame: &MtpFrame,
    (attention, gate): (RetainedAttended<'ctx>, &[f32]),
) -> Result<Box<[f32]>> {
    let gated = MtpGated { frame: frame.clone(), numeric: gate_retained(context, attention, gate)? };
    let result = project_attention_output(context, binding, session, &gated, cache);
    let cleanup = gated.close();
    let output = result?;
    cleanup?;
    validate_values(&output, N)?;
    Ok(output)
}
fn attend_selected<'ctx>(
    context: &'ctx Context<'ctx>,
    q: &[f32],
    window: Option<PackedKv>,
    (geometry, failed): (&DenseGeometry, Rc<Cell<bool>>),
    ring: RingSource<'_, '_>,
) -> Result<RetainedAttended<'ctx>> {
    match window {
        Some((keys, values)) => {
            attend_retained(context, q, KvWindow { keys: &keys, values: &values }, geometry, failed)
        }
        None => attend_ring_retained(context, q, geometry, failed, ring),
    }
}
fn revalidate(
    binding: &ModelBinding,
    input: &MtpAttentionRead,
    (draft, session): (&MtpSession, &QwenSession<'_>),
) -> Result<()> {
    input.frame().validate(binding, session)?;
    draft.prior(input.frame())?;
    Ok(())
}
fn ready(input: &MtpAttentionRead, output: Box<[f32]>, pending: DenseKv) -> Result<MtpAttentionReady> {
    let mut streams = reserve(4 * N)?;
    streams.extend_from_slice(input.streams());
    let inject = input.inject().try_into().map_err(|_| Error::InvalidDimension)?;
    Ok(MtpAttentionReady { frame: input.frame().clone(), output, streams: streams.into_boxed_slice(), inject, pending })
}
impl MtpAttentionStage {
    pub(in super::super) fn run(
        owners: MtpStepOwners<'_, '_, '_>,
        input: &MtpAttentionRead,
        draft: &MtpSession,
        failed: Rc<Cell<bool>>,
    ) -> Result<MtpAttentionReady> {
        let MtpStepOwners { binding, session, cache } = owners;
        let (prior, geometry, context, ring_enabled) = admit_run(binding, input, (draft, session), cache)?;
        let (key, value) = packed_kv(context, binding, input, (geometry.position, cache))?;
        let pending = prior.append(input.frame(), key, value)?;
        let window = host_window((binding, context, cache), (&pending, input.frame(), &geometry), ring_enabled)?;
        let (q, gate) = query_gate(context, binding, input, (geometry.position, cache))?;
        let attended = (&geometry, failed);
        let ring = RingSource { binding, cache, pending: &pending, frame: input.frame() };
        let attention = attend_selected(context, &q, window, attended, ring)?;
        let output = gated_output(context, (binding, session, cache), input.frame(), (attention, &gate))?;
        revalidate(binding, input, (draft, session))?;
        ready(input, output, pending)
    }
}
/// Actual scalar K/V cell, reusable by the closed prefill coverage owner.
/// No causal prior is needed: keys/values depend only on this authenticated row.
pub(in super::super) fn produce_kv_cell(
    binding: &ModelBinding,
    input: &MtpAttentionRead,
    session: &QwenSession<'_>,
    cache: &MoeWeightCache<'_>,
) -> Result<PackedKv> {
    input.frame().validate(binding, session)?;
    validate_read_values(input)?;
    let geometry = geometry(input.frame().position().get(), binding.input_constants().bound_cells())?;
    check_roles(
        binding,
        &[
            (MtpRole::KeyProjection, (MtpKind::Q8_0, KV, N)),
            (MtpRole::ValueProjection, (MtpKind::Q8_0, KV, N)),
            (MtpRole::KeyNorm, (MtpKind::F32, 1, 256)),
        ],
    )?;
    let context = session.mtp_context()?;
    preflight(context, 2 * 1024 * 1024)?;
    let result = packed_kv(context, binding, input, (geometry.position, cache))?;
    input.frame().validate(binding, session)?;
    Ok(result)
}
impl MtpGated<'_> {
    pub(in super::super) fn validate(&self, binding: &ModelBinding, session: &QwenSession<'_>) -> Result<()> {
        self.frame.validate(binding, session)
    }
    pub(in super::super) fn numeric(&self) -> &RetainedGated<'_> {
        &self.numeric
    }
    pub(super) fn close(self) -> Result<()> {
        self.numeric.close()
    }
}
impl RetainedAttended<'_> {
    pub(super) fn values(&self) -> &[f32] {
        &self.values
    }
    #[cfg(test)]
    pub(super) fn close(mut self) -> Result<()> {
        close_transport(self.buffer.take(), &self.failed)
    }
}
impl Drop for RetainedAttended<'_> {
    fn drop(&mut self) {
        let _ = release_transport([self.buffer.take()], &self.failed);
    }
}
impl RetainedGated<'_> {
    pub(in super::super) fn values(&self) -> &[f32] {
        &self.values
    }
    pub(in super::super) fn buffer(&self, context: &Context<'_>) -> Result<&DeviceBuffer<'_>> {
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
    pub(in super::super) fn failure_flag(&self) -> &Cell<bool> {
        &self.failed
    }
    pub(in super::super) fn close(mut self) -> Result<()> {
        close_transport(self.buffer.take(), &self.failed)
    }
}
impl Drop for RetainedGated<'_> {
    fn drop(&mut self) {
        let _ = release_transport([self.buffer.take()], &self.failed);
    }
}
