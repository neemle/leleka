//! Weight bindings of the Original verifier window that the dense cache owns: the hyper-connection weights
//! of the 48 layers, the final mixer and the PLE block (`OriginalVerifyGrBinding`), and the QSA norms and
//! indexer projections of the twelve QSA layers (`OriginalVerifyQsaBinding`). They are shared handles
//! (`DeviceRef`) to the cache's own allocations: the very buffers the prompt path reads, so the window and the
//! prefill cannot disagree about a weight, and a held assembly keeps them alive without borrowing the cache.
//! Native MMVQ projections are `original_verify_projections`; router and shared experts live in the MoE cache
//! (`cache_original_verify`).
use super::{
    BoundLayerKind, DenseWeightCache, DeviceRef, Error, GrResident, GrRole, ModelBinding, QsaMatrixKind, QsaMatrixRole,
    Rc, Result, driver_error,
};
use leleka_cuda_driver::{
    HcHalfBuffers, HcLayerBuffers, HcOutputBuffers, OriginalVerifyGeometry, OriginalVerifyGrBinding,
    OriginalVerifyQsaBinding, OriginalVerifyQsaLayerWeights, PleBuffers, PleKeyBuffer,
};

impl<'ctx> DenseWeightCache<'ctx> {
    /// The handles of a hyper-connection entry's present buffers (norm, down, up, inject), owner checked.
    fn gr_handles(&self, entry: &GrResident) -> Result<[Option<DeviceRef<'ctx>>; 4]> {
        if !Rc::ptr_eq(&self.owner, &entry.owner) {
            return Err(Error::IdentityMismatch);
        }
        let mut handles: [Option<DeviceRef<'ctx>>; 4] = Default::default();
        for (handle, slot) in handles.iter_mut().zip(entry.buffers) {
            *handle = slot.map(|index| self.handle(index)).transpose()?;
        }
        Ok(handles)
    }
    fn verify_gr_half(&self, binding: &ModelBinding, role: GrRole) -> Result<HcHalfBuffers<'ctx>> {
        let entry = self.gr(binding, role)?;
        let [norm, down, up, inject] = self.gr_handles(entry)?;
        Ok(HcHalfBuffers {
            norm: norm.ok_or(Error::IdentityMismatch)?,
            down: down.ok_or(Error::IdentityMismatch)?,
            up: up.ok_or(Error::IdentityMismatch)?,
            inject: inject.ok_or(Error::IdentityMismatch)?,
        })
    }
    fn verify_gr_output(&self, binding: &ModelBinding) -> Result<HcOutputBuffers<'ctx>> {
        let entry = self.gr(binding, GrRole::Final)?;
        let [norm, down, up, _] = self.gr_handles(entry)?;
        Ok(HcOutputBuffers {
            norm: norm.ok_or(Error::IdentityMismatch)?,
            down: down.ok_or(Error::IdentityMismatch)?,
            up: up.ok_or(Error::IdentityMismatch)?,
        })
    }
    fn verify_ple_buffers(
        &self,
        binding: &ModelBinding,
        ple_scratch: &DeviceRef<'ctx>,
        ple_history: &DeviceRef<'ctx>,
    ) -> Result<PleBuffers<'ctx>> {
        let ple = self.ple(binding, self.context)?;
        // the size checks of the accessors stay; the handles come from the same slots
        self.ple_key(ple)?;
        self.ple_value(ple)?;
        let [norm_key, norm_query, norm_conv, conv1d] = self.handles(self.ple_aux_slots(ple)?)?;
        Ok(PleBuffers {
            key: PleKeyBuffer::Bf16(self.handle(ple.key)?),
            value: self.handle(ple.value)?,
            norm_key,
            norm_query,
            norm_conv,
            conv1d,
            scratch: ple_scratch.clone(),
            history: ple_history.clone(),
        })
    }
    /// `hc_*` weights of every layer half, the `output_hc_*` mixer and the PLE block. `ple_history` must be
    /// the buffer the verify journal snapshots; `ple_scratch` at least `PLE_SCRATCH_BYTES`.
    pub(in crate::qwen_forward) fn original_verify_gr(
        &self,
        binding: &ModelBinding,
        ple_scratch: &DeviceRef<'ctx>,
        ple_history: &DeviceRef<'ctx>,
    ) -> Result<OriginalVerifyGrBinding<'ctx>> {
        self.check(binding)?;
        let mut layers = Vec::new();
        layers.try_reserve_exact(48).map_err(|_| Error::InputAllocation)?;
        for layer in 0..48u32 {
            layers.push(HcLayerBuffers {
                attention: self.verify_gr_half(binding, GrRole::Attention(layer))?,
                ffn: self.verify_gr_half(binding, GrRole::Ffn(layer))?,
            });
        }
        let output = self.verify_gr_output(binding)?;
        let ple = self.verify_ple_buffers(binding, ple_scratch, ple_history)?;
        OriginalVerifyGrBinding::new(self.context, layers, output, Some(ple)).map_err(driver_error)
    }

    fn verify_qsa_layer(&self, binding: &ModelBinding, layer: u32) -> Result<OriginalVerifyQsaLayerWeights<'ctx>> {
        let entry = self.qsa(binding, layer)?;
        // norms: [q, k, index q, index k]; the index-k gamma belongs to the journal
        let [attn_q_norm, attn_k_norm, index_q_norm, _] = self.handles(self.qsa_norm_slots(entry)?)?;
        let (index_k, kind_k) = self.qsa_matrix_slot(entry, QsaMatrixRole::IndexK)?;
        let (index_q, kind_q) = self.qsa_matrix_slot(entry, QsaMatrixRole::IndexQ)?;
        if kind_k != QsaMatrixKind::Bf16 || kind_q != QsaMatrixKind::Bf16 {
            return Err(Error::Unsupported(crate::qwen_forward::contract::Stage::QsaIndex));
        }
        Ok(OriginalVerifyQsaLayerWeights {
            attn_q_norm,
            attn_k_norm,
            index_q_norm,
            index_k_proj: self.handle(index_k)?,
            index_q_proj: self.handle(index_q)?,
        })
    }
    /// The twelve QSA layers' Q/K norms, indexer Q norm and the BF16 indexer K/Q projections.
    pub(in crate::qwen_forward) fn original_verify_qsa(
        &self,
        binding: &ModelBinding,
        geometry: &OriginalVerifyGeometry,
    ) -> Result<OriginalVerifyQsaBinding<'ctx>> {
        self.check(binding)?;
        let mut layers = Vec::new();
        layers.try_reserve_exact(12).map_err(|_| Error::InputAllocation)?;
        for layer in binding.ordered_layers() {
            if layer.kind() != BoundLayerKind::Qsa {
                continue;
            }
            layers.push(self.verify_qsa_layer(binding, layer.index())?);
        }
        let layers: [OriginalVerifyQsaLayerWeights<'ctx>; 12] =
            layers.try_into().map_err(|_| Error::InvalidDimension)?;
        OriginalVerifyQsaBinding::new(self.context, *geometry, layers).map_err(driver_error)
    }
    /// The router matrix of `layer` for the verifier window's MoE binding (a shared handle).
    pub(in crate::qwen_forward) fn router_handle(&self, binding: &ModelBinding, layer: u32) -> Result<DeviceRef<'ctx>> {
        self.check(binding)?;
        self.hit()?;
        self.handle(*self.router.get(layer as usize).ok_or(Error::InvalidLayer)?)
    }
}
