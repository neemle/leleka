//! Moved out of the parent module by STRA-338: impl QsaReady, impl QsaAttentionStage, impl QsaGated, fn decode_cached.

#[allow(unused_imports)]
use super::*;

impl QsaReady {
    pub(in super::super) fn identity(&self) -> TokenLayer {
        self.identity
    }
    pub(in super::super) fn output(&self) -> &[f32] {
        &self.output
    }
    pub(in super::super) fn validate_origin(&self, binding: &BindingIdentity, layer: LayerId) -> Result<()> {
        if !self.binding.matches(binding) || self.identity.layer() != layer {
            return Err(Error::IdentityMismatch);
        }
        Ok(())
    }
}
impl QsaAttentionStage {
    #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    pub(in super::super) fn decode_native<'ctx>(
        binding: &ModelBinding,
        layer: LayerId,
        input: &super::super::gr::ResidualReady,
        txn: &mut QwenStepTxn<'_, '_>,
        cache: &DenseWeightCache<'ctx>,
    ) -> Result<QsaReady> {
        let context = cache.retained_context(binding, txn.cuda_context()?)?;
        let mut resources = cache.native_qsa(binding, context)?;
        let mut workspace = cache
            .native_batch_workspace(binding, context)?
            .ok_or(Error::IdentityMismatch)?;
        let slot = super::super::qsa_native_resources::NativeQsaResources::layer_slot(layer.get())?;
        let super::super::qsa_native_resources::NativeQsaResources {
            index,
            stage,
            decode,
            gate,
            kv,
            ..
        } = &mut *resources;
        let kv = kv.get_mut(slot).ok_or(Error::InvalidLayer)?;
        let prior = txn.native_qsa_prior(layer, kv)?;
        let selected = super::super::qsa_decode_index::QsaDecodeIndex::prepare(
            binding,
            cache,
            txn,
            layer,
            input,
            &prior,
            index.as_mut().ok_or(Error::IdentityMismatch)?,
            &mut workspace,
        )?;
        let completed = super::super::qsa_decode_attention::complete(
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
    pub(in super::super) fn decode(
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
impl<'ctx> QsaGated<'ctx> {
    pub(in super::super) fn buffer(&self, context: &Context<'_>) -> Result<&DeviceBuffer<'ctx>> {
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
    pub(in super::super) fn values(&self) -> &[f32] {
        &self.values
    }
    pub(super) fn close(mut self) -> Result<()> {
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
pub(super) fn decode_cached(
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
