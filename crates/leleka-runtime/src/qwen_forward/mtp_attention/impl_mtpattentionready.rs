//! Moved out of the parent module by STRA-338: impl MtpAttentionReady, impl MtpAttentionStage, fn produce_kv_cell, impl MtpGated, impl RetainedAttended, impl Drop_for_RetainedAttended ....

#[allow(unused_imports)]
use super::*;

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
impl MtpAttentionStage {
    pub(in super::super) fn run(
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
pub(in super::super) fn produce_kv_cell(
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
