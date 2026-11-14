//! `QsaReady` (the output of one attention layer step) and the `QsaAttentionStage` decode entry points: native decode
//! on the device, the selected-cache path and the uncached host path. Only the native completion reaches the pending
//! journal; the joint transaction still owns publication.

#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
use super::super::{
    qsa_decode_attention::{DecodeStep, NativeDecodeAttentionRow, NativeDecodeDevices, complete},
    qsa_decode_index::{DecodeStepOwners, QsaDecodeIndex},
    qsa_index::QsaPrior,
    qsa_native_resources::NativeQsaResources,
    qsa_prompt_index::PromptIndexDevices,
};
use super::{
    BindingIdentity, Context, DenseWeightCache, DeviceBuffer, Error, LayerId, ModelBinding, Q, QsaAttentionStage,
    QsaGated, QsaMatrixRole, QsaPrepared, QsaReady, QwenStepTxn, Result, SelectedKvBytes, TokenLayer, admit_budget,
    allocate, attend_retained, attention_driver_error, decode_selected_cached, download, gate_retained, project,
    project_cached_out, release, upload, upload_bytes, validate_values,
};
#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
use leleka_cuda_driver::NativeBatchWorkspace;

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
        let mut workspace = cache.native_batch_workspace(binding, context)?.ok_or(Error::IdentityMismatch)?;
        let slot = NativeQsaResources::layer_slot(layer.get())?;
        let owners = (&mut *resources, &mut *workspace);
        let (prior, completed) = Self::complete_native(binding, (layer, slot), input, (txn, cache), owners)?;
        let (identity, output, pending) =
            completed.into_parts(DecodeStepOwners { binding, cache, txn }, layer, input)?;
        // Only the actual native completion can reach the canonical pending
        // journal. The ordinary joint transaction still owns publication.
        txn.stage_qsa(&prior, pending)?;
        Ok(QsaReady { identity, binding: binding.identity(), output })
    }
    /// The native index selection and attention of the layer's slot: the prior it started from and the completed row.
    #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    fn complete_native<'source, 'ctx>(
        binding: &ModelBinding,
        (layer, slot): (LayerId, usize),
        input: &'source super::super::gr::ResidualReady,
        (txn, cache): (&mut QwenStepTxn<'_, '_>, &DenseWeightCache<'ctx>),
        (resources, workspace): (&mut NativeQsaResources<'ctx>, &mut NativeBatchWorkspace<'ctx>),
    ) -> Result<(QsaPrior, NativeDecodeAttentionRow<'source, 'ctx>)> {
        let NativeQsaResources { index, stage, decode, gate, kv, .. } = resources;
        let kv = kv.get_mut(slot).ok_or(Error::InvalidLayer)?;
        let prior = txn.native_qsa_prior(layer, kv)?;
        let index = index.as_mut().ok_or(Error::IdentityMismatch)?;
        let owners = DecodeStepOwners { binding, cache, txn };
        let devices = PromptIndexDevices { owner: index, workspace: &mut *workspace };
        let selected = QsaDecodeIndex::prepare(owners, layer, input, &prior, devices)?;
        let devices = NativeDecodeDevices::bind(decode, kv, stage, gate, workspace)?;
        let step = DecodeStep { layer, input, prior: &prior };
        let completed = complete(DecodeStepOwners { binding, cache, txn }, step, selected, devices)?;
        Ok((prior, completed))
    }
    pub(in super::super) fn decode(
        binding: &ModelBinding,
        layer: LayerId,
        prepared: QsaPrepared,
        txn: &mut QwenStepTxn,
        cache: Option<&DenseWeightCache<'_>>,
    ) -> Result<QsaReady> {
        #[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
        let _owner_wall_scope =
            crate::qwen_forward::owner_wall_profile::Scope::begin(crate::qwen_forward::owner_wall_profile::Stage::Qsa);
        let width = Self::admit_decode(binding, layer, &prepared, txn)?;
        // Only the explicitly constructed selected cache enters this lossless byte path.
        if let Some(cache) = cache
            && cache.has_qsa_selected()
            && let Some(ready) = Self::decode_selected(binding, layer, &prepared, txn, cache)?
        {
            return Ok(ready);
        }
        // Checked host page lookup copies canonical halfwords, never computes attention.
        let (k, v) = prepared.selected_kv()?;
        let context = txn.cuda_context()?;
        admit_budget(context)?;
        if let Some(cache) = cache {
            return decode_cached(binding, &prepared, context, cache, SelectedKvBytes { keys: &k, values: &v, width });
        }
        Self::decode_host(binding, &prepared, context, (&k, &v), width)
    }
    /// The selected cache's lossless byte path, when the cache holds a selected cache for the layer.
    fn decode_selected(
        binding: &ModelBinding,
        layer: LayerId,
        prepared: &QsaPrepared,
        txn: &mut QwenStepTxn,
        cache: &DenseWeightCache<'_>,
    ) -> Result<Option<QsaReady>> {
        let context = txn.cuda_context()?;
        admit_budget(context)?;
        let Some(mut selected) = cache.qsa_selected(binding, layer.get(), context)? else { return Ok(None) };
        decode_selected_cached(binding, prepared, context, cache, &mut selected).map(Some)
    }
    /// The prepared product is the step's own and carries a legal selection; returns the selection width.
    pub(super) fn admit_decode(
        binding: &ModelBinding,
        layer: LayerId,
        prepared: &QsaPrepared,
        txn: &mut QwenStepTxn,
    ) -> Result<u32> {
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
        Ok(width)
    }
    /// The uncached path: everything uploaded per call, attended, gated and projected by the binding's own matrix.
    fn decode_host(
        binding: &ModelBinding,
        prepared: &QsaPrepared,
        context: &Context<'_>,
        (k, v): (&[u8], &[u8]),
        width: u32,
    ) -> Result<QsaReady> {
        let attended = Self::attend_uncached(context, prepared, (k, v), width)?;
        let activation = Self::gate_uncached(context, prepared, &attended)?;
        let layer =
            crate::qwen_forward::qsa_index::QsaLayerProjection { context, binding, weights: prepared.weights() };
        let output = project(layer, QsaMatrixRole::Out, &activation, None)?;
        validate_values(&output, 2560)?;
        Ok(QsaReady { identity: prepared.identity(), binding: binding.identity(), output })
    }
    fn attend_uncached(
        context: &Context<'_>,
        prepared: &QsaPrepared,
        (k, v): (&[u8], &[u8]),
        width: u32,
    ) -> Result<Box<[f32]>> {
        let q = upload(context, prepared.q())?;
        let k = upload_bytes(context, k)?;
        let v = upload_bytes(context, v)?;
        let mut y = allocate(context, Q)?;
        context
            .qsa_attend(&q, leleka_cuda_driver::QsaPackedKv { key: &k, value: &v }, &mut y, width)
            .map_err(attention_driver_error)?;
        // Refuse failure-only NaN before a following gate could mask it.
        let attended = download(&y, Q)?;
        release([q, k, v, y])?;
        Ok(attended)
    }
    fn gate_uncached(context: &Context<'_>, prepared: &QsaPrepared, attended: &[f32]) -> Result<Box<[f32]>> {
        let a = upload(context, attended)?;
        let gate = upload(context, prepared.gate())?;
        let mut gated = allocate(context, Q)?;
        context.qsa_gate_f32(&a, &gate, &mut gated).map_err(attention_driver_error)?;
        let activation = download(&gated, Q)?;
        release([a, gate, gated])?;
        Ok(activation)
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
        let cleanup = self.buffer.take().map_or(Ok(()), |v| v.release().map_err(attention_driver_error));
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
    kv: SelectedKvBytes<'_>,
) -> Result<QsaReady> {
    let context = cache.retained_context(binding, context)?;
    let failed = cache.transport_failure_flag(binding, context)?;
    let attended = attend_retained(context, prepared.q(), kv, failed)?;
    let gated = gate_retained(context, attended, prepared.gate())?;
    let result = project_cached_out(context, binding, prepared.weights(), &gated, cache);
    let cleanup = gated.close();
    let output = result?;
    cleanup?;
    validate_values(&output, 2560)?;
    Ok(QsaReady { identity: prepared.identity(), binding: binding.identity(), output })
}
