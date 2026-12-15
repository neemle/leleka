use crate::{Error, Result};

/// Process-wide Original configuration fixed before any capture. The selected
/// mode17 values are `WindowPolicy::mode17()`; anything the recorder cannot
/// reproduce literally is refused by `validate_selected`, never approximated.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WindowPolicy {
    /// STRATA_DEC_BATCH (default on): one multi-row launch where the single-row
    /// arithmetic is identical.
    pub dec_batch: bool,
    pub native_router: bool,
    pub native_combine: bool,
    /// `expert_layout().native`: GGUF-format experts (else S2 Q8_0 scaled).
    pub native_experts: bool,
    /// `Verifier::set_pcie_mode`: 0 DMA to staging, 1 mapped arena, 2 copy kernel.
    pub pcie_mode: u8,
    /// STRATA_VERIFY_DEVICE_PLAN (E-6): resident-only layers planned on the device.
    pub device_plan: bool,
    /// A control vector covering any layer.
    pub cvec: bool,
    /// KV formats other than the canonical INT8 pools (q4 / hybrid / rotated).
    pub non_int8_kv: bool,
    /// Keyless / traced / layer-split variants.
    pub variant: bool,
    /// Process-wide MMVQ column layout (`native_mmvq_set_multi_exact`, `STRATA_OLD_IQ_MMVQ`), fixed before capture.
    pub dispatch: crate::NativeHeadDispatch,
    /// `layer_set_native_bf16` (`--native-bf16`): router logits through the pinned BF16 MMVF.
    pub native_bf16: bool,
    /// `shared_expert_set_native_bf16` (`--native-bf16-extra`): the shared expert's scalar gate through MMVF.
    pub native_bf16_extra: bool,
    /// `gr_set_native_mmvf` (`--native`): the final residual write and the head mix.
    pub native_mmvf: bool,
    /// `ple_set_native_bf16` + `ple_set_native_postops` (`--native`).
    pub native_ple: bool,
    /// `fused_gr_variant()` the card's `fused_gr_check` settled on (`STRATA_HC_SPLIT`: unset = staged).
    pub(crate) gr_variant: crate::original_verify::gr::GrVariant,
    /// Process-wide QSA branch configuration (native QSA / RoPE, INT8 streamed KV, multi-query scores).
    pub qsa: crate::original_verify::qsa::OriginalVerifyQsaPolicy,
    /// sm_120 `GU_SWIGLU` (`sm120_gu_swiglu.cu`): gate/up, SwiGLU and q8_1 of the routed experts in one launch where
    /// the layer's gate/up format has the fused kernel. Off in `mode17()`; `record_literal_window` resolves it from the
    /// card and `LELEKA_SM120_GU_SWIGLU`.
    pub gu_swiglu: bool,
    /// The parts of the graph that run on the side streams (`SIDE_MIXER` and the shared-expert fork).
    pub side: crate::original_verify::sm120::SideBranches,
    pub ffn: crate::original_verify::ffn::FfnSwitches,
    /// Every routed expert of every layer is in the VRAM tier (the placement keeps the whole set): `post` records only
    /// the plan wait, the VRAM groups and the combine, which reads the VRAM hits (`hit_out`) in place. The PCIe and CPU
    /// legs (copy waits, PCIe groups, CPU wait, mapped row copy, hit add) are not recorded; the host refuses any plan
    /// with a PCIe or CPU entry for such a window (`OriginalVerifyCpuSink::require_resident_only`).
    pub resident_only: bool,
}
impl WindowPolicy {
    pub const fn mode17() -> Self {
        Self {
            dec_batch: true,
            native_router: true,
            native_combine: true,
            native_experts: true,
            pcie_mode: 0,
            device_plan: false,
            cvec: false,
            non_int8_kv: false,
            variant: false,
            dispatch: crate::NativeHeadDispatch { multi_exact: true, old_iq: false },
            native_bf16: true,
            native_bf16_extra: true,
            native_mmvf: true,
            native_ple: true,
            gr_variant: crate::original_verify::gr::GrVariant::Staged,
            qsa: crate::original_verify::qsa::OriginalVerifyQsaPolicy::mode17(),
            gu_swiglu: false,
            side: crate::original_verify::sm120::SideBranches::NONE,
            ffn: crate::original_verify::ffn::FfnSwitches::NONE,
            resident_only: false,
        }
    }
    pub fn validate_selected(&self) -> Result<()> {
        if self.pcie_mode > 2 {
            return Err(Error::InvalidQwenShape);
        }
        // the FFN switches rewrite the CPU leg's row copy and hit add, which a resident-only window does not record
        if self.resident_only && (self.ffn.wait_m_rows || self.ffn.hits_in_combine) {
            return Err(Error::UnsupportedQwenOperation);
        }
        if self.device_plan || self.cvec || self.non_int8_kv || self.variant {
            return Err(Error::UnsupportedQwenOperation);
        }
        self.qsa.validate()
    }
}
