//! Weight bindings of the Original verifier window that the dense cache owns: the hyper-connection weights
//! of the 48 layers, the final mixer and the PLE block (`OriginalVerifyGrBinding`), and the QSA norms and
//! indexer projections of the twelve QSA layers (`OriginalVerifyQsaBinding`). They are the cache's own
//! allocations, borrowed for the lifetime of a decode phase: the very buffers the prompt path reads, so the
//! window and the prefill cannot disagree about a weight. Native MMVQ projections are
//! `original_verify_projections`; router and shared experts live in the MoE cache (`cache_original_verify`).
use super::*;
use leleka_cuda_driver::{
    HcHalfBuffers, HcLayerBuffers, HcOutputBuffers, OriginalVerifyGeometry, OriginalVerifyGrBinding,
    OriginalVerifyQsaBinding, OriginalVerifyQsaLayerWeights, PleBuffers, PleKeyBuffer,
};

impl<'ctx> DenseWeightCache<'ctx> {
    fn verify_gr_half<'a>(&'a self, binding: &ModelBinding, role: GrRole) -> Result<HcHalfBuffers<'a, 'ctx>> {
        let entry = self.gr(binding, role)?;
        let [norm, down, up, inject] = self.gr_buffers(entry)?;
        Ok(HcHalfBuffers {
            norm: norm.ok_or(Error::IdentityMismatch)?,
            down: down.ok_or(Error::IdentityMismatch)?,
            up: up.ok_or(Error::IdentityMismatch)?,
            inject: inject.ok_or(Error::IdentityMismatch)?,
        })
    }
    fn verify_gr_output<'a>(&'a self, binding: &ModelBinding) -> Result<HcOutputBuffers<'a, 'ctx>> {
        let entry = self.gr(binding, GrRole::Final)?;
        let [norm, down, up, _] = self.gr_buffers(entry)?;
        Ok(HcOutputBuffers {
            norm: norm.ok_or(Error::IdentityMismatch)?,
            down: down.ok_or(Error::IdentityMismatch)?,
            up: up.ok_or(Error::IdentityMismatch)?,
        })
    }
    fn verify_ple_buffers<'a>(
        &'a self,
        binding: &ModelBinding,
        ple_scratch: &'a DeviceBuffer<'ctx>,
        ple_history: &'a DeviceBuffer<'ctx>,
    ) -> Result<PleBuffers<'a, 'ctx>> {
        let ple = self.ple(binding, self.context)?;
        let [norm_key, norm_query, norm_conv, conv1d] = self.ple_aux(ple)?;
        Ok(PleBuffers {
            key: PleKeyBuffer::Bf16(self.ple_key(ple)?),
            value: self.ple_value(ple)?,
            norm_key,
            norm_query,
            norm_conv,
            conv1d,
            scratch: ple_scratch,
            history: ple_history,
        })
    }
    /// `hc_*` weights of every layer half, the `output_hc_*` mixer and the PLE block. `ple_history` must be
    /// the buffer the verify journal snapshots; `ple_scratch` at least `PLE_SCRATCH_BYTES`.
    pub(in crate::qwen_forward) fn original_verify_gr<'a>(
        &'a self,
        binding: &ModelBinding,
        ple_scratch: &'a DeviceBuffer<'ctx>,
        ple_history: &'a DeviceBuffer<'ctx>,
    ) -> Result<OriginalVerifyGrBinding<'a, 'ctx>> {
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

    fn verify_qsa_layer<'a>(
        &'a self,
        binding: &ModelBinding,
        layer: u32,
    ) -> Result<OriginalVerifyQsaLayerWeights<'a, 'ctx>> {
        let entry = self.qsa(binding, layer)?;
        // norms: [q, k, index q, index k]; the index-k gamma belongs to the journal
        let norms = self.qsa_norms(entry)?;
        let (index_k, kind_k) = self.qsa_matrix(entry, QsaMatrixRole::IndexK)?;
        let (index_q, kind_q) = self.qsa_matrix(entry, QsaMatrixRole::IndexQ)?;
        if kind_k != QsaMatrixKind::Bf16 || kind_q != QsaMatrixKind::Bf16 {
            return Err(Error::Unsupported(crate::qwen_forward::contract::Stage::QsaIndex));
        }
        Ok(OriginalVerifyQsaLayerWeights {
            attn_q_norm: norms[0],
            attn_k_norm: norms[1],
            index_q_norm: norms[2],
            index_k_proj: index_k,
            index_q_proj: index_q,
        })
    }
    /// The twelve QSA layers' Q/K norms, indexer Q norm and the BF16 indexer K/Q projections.
    pub(in crate::qwen_forward) fn original_verify_qsa<'a>(
        &'a self,
        binding: &ModelBinding,
        geometry: &OriginalVerifyGeometry,
    ) -> Result<OriginalVerifyQsaBinding<'a, 'ctx>> {
        self.check(binding)?;
        let mut layers = Vec::new();
        layers.try_reserve_exact(12).map_err(|_| Error::InputAllocation)?;
        for layer in binding.ordered_layers() {
            if layer.kind() != BoundLayerKind::Qsa {
                continue;
            }
            layers.push(self.verify_qsa_layer(binding, layer.index())?);
        }
        let layers: [OriginalVerifyQsaLayerWeights<'a, 'ctx>; 12] =
            layers.try_into().map_err(|_| Error::InvalidDimension)?;
        OriginalVerifyQsaBinding::new(self.context, *geometry, layers).map_err(driver_error)
    }
}
