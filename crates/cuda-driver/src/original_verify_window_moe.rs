//! MoE / FFN producers of the Verifier window (child of `original_verify`): the FFN half of
//! `pre` and `post` of `Verifier::record_window` (engine/strata/src/core/verify.cpp) as pure launch plans
//! over sealed assets.
//!
//! ```text
//! pre  : gr_read_group(1) | router | doorbell (bound elsewhere) | shared expert | expert-input quantization
//! post : wait plan (bound) | grouped experts VRAM | wait (bound) | grouped experts PCIe | wait (bound)
//!        | copy cpu rows (bound) | hit add | combine
//! ```
//!
//! Every producer returns the launches of its Strata call in the Original's order, with the Original's
//! grids, blocks and argument lists; nothing is substituted:
//!
//! * `router`: batched (`dec_batch && n > 1 && native_router`): `bf16_gemv_fp32_mmvf_multi` +
//!   `native_router_top10_multi` (`route<<<n, (32, 8)>>>`); otherwise per token `moe_route`
//!   (`project_bf16` = `bf16_gemv_fp32_mmvf` under `--native-bf16`, then `native_router_top10` or the generic
//!   `router_top10_kernel<<<1, 512, 6656>>>`).
//! * `shared_expert`: `f32_to_bf16_bulk`, then `shared_expert_multi` = q8_1 quantize, native MMVQ gate and up,
//!   `native_swiglu_kernel`, quantize, native MMVQ down, the scalar gate (`bf16_gemv_fp32_mmvf(_multi)` +
//!   `native_scalar_sigmoid(_multi)_kernel` under `--native-bf16-extra`, else `scalar_gate_kernel`) and
//!   `scale_rows_kernel`.
//! * `quantize_expert_input`: `quantize_q8_1_rows` (native experts). The S2 Q8_0 scaled experts
//!   (`quantize_q8_0_scaled` + `moe_grouped_s2`) have no window owner and fail closed.
//! * `expert_groups`: `native_expert_grouped` = gate/up kernel, `swiglu_entries_kernel`,
//!   `quantize_q8_1_kernel`, down kernel, per (gate/up, down) format of the layer.
//! * `hit_add`: `moe_hit_add` (`add_hits_kernel`).
//! * `combine`: `native_moe_combine_multi` (batched) / `native_moe_combine` / `moe_combine` per token.
//!
//! The gate/up and down grouped kernels are TEMPLATES no sealed PTX instantiates for the target's formats;
//! they live in the new source `original_verify_window_moe_experts.cu` (PTX compiled with nvcc 13.2.86 and sealed
//! on 2026-10-15). An asset whose bytes stop matching its pin makes the expert producers fail closed with the
//! asset's refusal text. GPU load is verified separately by the host smokes; no numerical claim.
use super::kernels::{A, ArenaMap, AssetSpec, Launch, LaunchExtent};
use super::proj::{
    self, Bf16GemvExtents, MmvqExtents, NativeWeight, StridedRows, plan_bf16_gemv, plan_mmvq, plan_quantize_q8_1,
};
use super::window_plan::{PlanLayout, WINDOW_LAYERS};
use super::window_record::{ExpertTier, Rows};
use super::{OriginalVerifyGeometry, admit, handle};
use crate::native_head::native_head_row_bytes;
use crate::{Context, DeviceBuffer, Error, NativeHeadDispatch, Result};

macro_rules! unavailable {
    ($producer:literal, $why:literal) => {
        Err(Error::InvalidDriverValue(concat!("Original verifier producer unavailable: ", $producer, ": ", $why)))
    };
}

// ---------------------------------------------------------------------------------------------
// Sealed assets
// ---------------------------------------------------------------------------------------------

const E_TO_BF16: &str =
    "_ZN6strata7kernels61_GLOBAL__N__c914d947_28_mtp_original_full_element_cu_4a5c8c9814to_bf16_kernelEPKfPtl";
/// `elementwise.cu` (`f32_to_bf16_bulk`).
pub(crate) static ELEMENT: AssetSpec = AssetSpec {
    name: "mtp_original_full_element.ptx",
    ptx: include_bytes!("mtp_original_full_element.ptx"),
    sha: [
        143, 223, 223, 142, 246, 22, 105, 140, 18, 48, 31, 125, 244, 113, 111, 192, 34, 191, 52, 180, 25, 9, 158, 76,
        151, 39, 41, 146, 11, 213, 244, 167,
    ],
    entries: &[E_TO_BF16],
    unsealed: "Original verifier asset unsealed: mtp_original_full_element.ptx (f32_to_bf16_bulk)",
};

const E_ROUTE: &str = "mtp_full_route";
/// `native_router.cu` (`native_router_top10(_multi)`).
pub(crate) static ROUTER: AssetSpec = AssetSpec {
    name: "mtp_original_full_router.ptx",
    ptx: include_bytes!("mtp_original_full_router.ptx"),
    sha: [
        190, 110, 60, 145, 228, 246, 131, 20, 100, 245, 153, 55, 135, 240, 191, 249, 105, 188, 93, 40, 57, 95, 36, 34,
        107, 136, 103, 107, 48, 105, 168, 203,
    ],
    entries: &[E_ROUTE],
    unsealed: "Original verifier asset unsealed: mtp_original_full_router.ptx (native router top-10)",
};

const E_ROUTER_TOP10: &str = concat!(
    "_ZN6strata7kernels67_GLOBAL__N__bb863e17_34_mtp_original_full_router_legacy_cu_731ba72319router_top10_",
    "kernelEPKfiiiPiPf"
);
/// `router_top10.cu` (`router_top10`, the generic router when the native one is off).
pub(crate) static ROUTER_LEGACY: AssetSpec = AssetSpec {
    name: "mtp_original_full_router_legacy.ptx",
    ptx: include_bytes!("mtp_original_full_router_legacy.ptx"),
    sha: [
        165, 132, 18, 36, 151, 87, 204, 53, 30, 184, 51, 46, 128, 126, 121, 241, 179, 218, 88, 101, 87, 77, 15, 183,
        23, 158, 245, 88, 223, 112, 175, 36,
    ],
    entries: &[E_ROUTER_TOP10],
    unsealed: "Original verifier asset unsealed: mtp_original_full_router_legacy.ptx (router_top10)",
};

const E_NATIVE_SWIGLU: &str =
    "_ZN6strata7kernels60_GLOBAL__N__f559df67_27_mtp_original_full_shared_cu_0708558f20native_swiglu_kernelEPKfS3_Pfi";
const E_SCALAR_GATE: &str =
    "_ZN6strata7kernels60_GLOBAL__N__f559df67_27_mtp_original_full_shared_cu_0708558f18scalar_gate_kernelEPKtS3_Pfi";
const E_SIGMOID: &str =
    "_ZN6strata7kernels60_GLOBAL__N__f559df67_27_mtp_original_full_shared_cu_0708558f28native_scalar_sigmoid_kernelEPf";
const E_SIGMOID_MULTI: &str = concat!(
    "_ZN6strata7kernels60_GLOBAL__N__f559df67_27_mtp_original_full_shared_cu_0708558f34native_scalar_sigmoid_multi_",
    "kernelEPf"
);
const E_SCALE_ROWS: &str =
    "_ZN6strata7kernels60_GLOBAL__N__f559df67_27_mtp_original_full_shared_cu_0708558f17scale_rows_kernelEPfPKfi";
const E_MOE_COMBINE: &str = concat!(
    "_ZN6strata7kernels60_GLOBAL__N__f559df67_27_mtp_original_full_shared_cu_0708558f18moe_combine_kernelEPKfS3_S3_",
    "Pfiii"
);
/// `shared_expert.cu` (the Original TU: `shared_expert_multi`'s kernels and `moe_combine`).
pub(crate) static SHARED: AssetSpec = AssetSpec {
    name: "mtp_original_full_shared.ptx",
    ptx: include_bytes!("mtp_original_full_shared.ptx"),
    sha: [
        179, 111, 67, 38, 146, 228, 63, 121, 72, 162, 83, 140, 34, 202, 181, 94, 246, 124, 98, 91, 141, 68, 97, 198,
        124, 162, 162, 117, 25, 185, 224, 240,
    ],
    entries: &[E_NATIVE_SWIGLU, E_SCALAR_GATE, E_SIGMOID, E_SIGMOID_MULTI, E_SCALE_ROWS, E_MOE_COMBINE],
    unsealed: "Original verifier asset unsealed: mtp_original_full_shared.ptx (shared expert)",
};

const E_SWIGLU_ENTRIES: &str = concat!(
    "_ZN6strata7kernels65_GLOBAL__N__a184a76c_28_mtp_original_full_head_iq_cu_934c6f21_28421swiglu_entries_",
    "kernelEPKfS3_Pfx"
);
const E_QUANTIZE_Q8_1: &str = concat!(
    "_ZN6strata7kernels65_GLOBAL__N__a184a76c_28_mtp_original_full_head_iq_cu_934c6f21_28420quantize_q8_1_",
    "kernelEPKfP10block_q8_1x"
);
/// `iq_kernels.cu`: the entry-wise SwiGLU and the q8_1 quantizer of `native_expert_grouped` /
/// `quantize_q8_1_rows`. The same PTX file as `proj::HEAD_IQ` (same pin); `proj` names only the MMVQ heads,
/// so the window's MoE owns this entry list under a distinct asset name (the lead's loader must key modules by
/// this name or union the entry lists of both specs).
pub(crate) static HEAD_IQ_EXPERT: AssetSpec = AssetSpec {
    name: "mtp_original_full_head_iq.ptx#window-moe",
    ptx: include_bytes!("mtp_original_full_head_iq.ptx"),
    sha: [
        229, 116, 82, 204, 172, 119, 42, 138, 138, 119, 37, 59, 198, 201, 100, 235, 183, 188, 97, 253, 178, 233, 117,
        39, 169, 119, 95, 140, 207, 60, 59, 159,
    ],
    entries: &[E_SWIGLU_ENTRIES, E_QUANTIZE_Q8_1],
    unsealed: "Original verifier asset unsealed: mtp_original_full_head_iq.ptx (expert swiglu / q8_1 quantize)",
};

const E_ADD_HITS: &str =
    "_ZN6strata7kernels56_GLOBAL__N__2b3d023b_23_mtp_original_full_s2_cu_9e2602a815add_hits_kernelEPfPKfPKiS6_i";
/// `s2_expert_grouped.cu` (`moe_hit_add`).
pub(crate) static S2_HITS: AssetSpec = AssetSpec {
    name: "mtp_original_full_s2.ptx",
    ptx: include_bytes!("mtp_original_full_s2.ptx"),
    sha: [
        251, 185, 23, 213, 144, 234, 128, 51, 138, 123, 223, 7, 178, 202, 109, 69, 143, 167, 39, 99, 186, 39, 158, 87,
        107, 204, 30, 236, 136, 54, 253, 85,
    ],
    entries: &[E_ADD_HITS],
    unsealed: "Original verifier asset unsealed: mtp_original_full_s2.ptx (moe_hit_add)",
};

const E_COMBINE: &str = "mtp_full_combine";
/// `native_moe.cu` (`native_moe_combine(_multi)`).
pub(crate) static COMBINE: AssetSpec = AssetSpec {
    name: "mtp_original_full_combine.ptx",
    ptx: include_bytes!("mtp_original_full_combine.ptx"),
    sha: [
        34, 83, 254, 45, 100, 19, 80, 244, 68, 90, 10, 105, 196, 160, 252, 34, 184, 92, 47, 255, 202, 124, 189, 83,
        111, 254, 93, 41, 18, 248, 31, 183,
    ],
    entries: &[E_COMBINE],
    unsealed: "Original verifier asset unsealed: mtp_original_full_combine.ptx (native MoE combine)",
};

/// ggml types of `STRATA_GU_FMTS` (gate/up) and `STRATA_D_FMTS` (down) in iq_kernels.cu, with the kernel
/// each launches from the new source (`window_moe_gu_<T>` / `window_moe_down_<T>`).
const GU_ENTRIES: &[(u32, &str)] = &[
    (16, "window_moe_gu_16"),
    (17, "window_moe_gu_17"),
    (18, "window_moe_gu_18"),
    (21, "window_moe_gu_21"),
    (22, "window_moe_gu_22"),
    (23, "window_moe_gu_23"),
    (29, "window_moe_gu_29"),
    (42, "window_moe_gu_42"),
    (12, "window_moe_gu_12"),
    (13, "window_moe_gu_13"),
    (8, "window_moe_gu_8"),
];
const DOWN_ENTRIES: &[(u32, &str)] = &[
    (20, "window_moe_down_20"),
    (23, "window_moe_down_23"),
    (42, "window_moe_down_42"),
    (7, "window_moe_down_7"),
    (8, "window_moe_down_8"),
];
const EXPERT_ENTRIES: &[&str] = &[
    "window_moe_gu_16",
    "window_moe_gu_17",
    "window_moe_gu_18",
    "window_moe_gu_21",
    "window_moe_gu_22",
    "window_moe_gu_23",
    "window_moe_gu_29",
    "window_moe_gu_42",
    "window_moe_gu_12",
    "window_moe_gu_13",
    "window_moe_gu_8",
    "window_moe_down_20",
    "window_moe_down_23",
    "window_moe_down_42",
    "window_moe_down_7",
    "window_moe_down_8",
];
/// The grouped native-expert gate/up and down kernels (new source `original_verify_window_moe_experts.cu`: the
/// `native_gu(_multi)_kernel<T>` / `native_down(_multi)_kernel<T>` templates instantiated for the target's formats;
/// PTX compiled with nvcc 13.2.86 and sealed on 2026-10-15).
pub(crate) static EXPERTS: AssetSpec = AssetSpec {
    name: "original_verify_window_moe_experts.ptx",
    ptx: include_bytes!("original_verify_window_moe_experts.ptx"),
    sha: [
        36, 210, 140, 205, 156, 58, 91, 190, 219, 235, 147, 59, 79, 235, 55, 111, 132, 10, 116, 226, 26, 68, 130, 23,
        72, 140, 6, 238, 35, 130, 17, 87,
    ],
    entries: EXPERT_ENTRIES,
    unsealed: concat!(
        "Original verifier asset unsealed: original_verify_window_moe_experts.ptx (grouped native expert gate/up and ",
        "down)"
    ),
};

/// The verify window's PCIe staging copy over the three-span expert source (`original_verify_window_pcie.cu`:
/// `fetch_blobs_kernel` reading the gate/up/down aliases of each PCIe expert; PTX compiled with nvcc 13.2.86 for
/// sm_120, sm_86 companion in `sm86_table`), launched only by windows recorded with `pcie_mode` 2.
pub(crate) static PCIE: AssetSpec = AssetSpec {
    name: "original_verify_window_pcie.ptx",
    ptx: include_bytes!("original_verify_window_pcie.ptx"),
    sha: [
        203, 235, 50, 63, 118, 71, 104, 47, 238, 158, 211, 241, 47, 183, 183, 165, 179, 235, 25, 47, 33, 102, 198, 236,
        150, 184, 29, 85, 195, 186, 185, 209,
    ],
    entries: &["verify_fetch_spans_kernel"],
    unsealed: "Original verifier asset unsealed: original_verify_window_pcie.ptx (PCIe span staging copy)",
};

/// Alternative PCIe staging copy kernels (`original_verify_window_pcie_fast.cu`, claude/decode-parity): several 16-byte
/// loads in flight per thread. Loaded and launched only when `LELEKA_PCIE_KERNEL` names one (no sm_86 companion yet).
pub(crate) static PCIE_FAST: AssetSpec = AssetSpec {
    name: "original_verify_window_pcie_fast.ptx",
    ptx: include_bytes!("original_verify_window_pcie_fast.ptx"),
    sha: [
        116, 7, 133, 159, 141, 136, 129, 102, 63, 58, 100, 110, 190, 40, 140, 49, 19, 140, 206, 50, 39, 193, 197, 217,
        226, 229, 146, 100, 142, 215, 122, 234,
    ],
    entries: &[
        "verify_fetch_spans_k1u4_kernel",
        "verify_fetch_spans_k1u8_kernel",
        "verify_fetch_spans_k1u16_kernel",
        "verify_fetch_spans_k2u4_kernel",
        "verify_fetch_spans_k2u8_kernel",
        "verify_fetch_spans_k2u16_kernel",
    ],
    unsealed: "Original verifier asset unsealed: original_verify_window_pcie_fast.ptx (alternative PCIe staging copy)",
};

// ---------------------------------------------------------------------------------------------
// Configuration, formats, addresses
// ---------------------------------------------------------------------------------------------

/// Process-wide Original knobs the MoE kernels depend on (fixed before any capture). `mode17()` is the
/// selected `--native` preset of generate.cpp: native router / combine / experts, `native_bf16` and
/// `native_bf16_extra` both on, default native-head dispatch.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct MoeKnobs {
    /// `native_router_enabled()`: the fused 512x10 router (else the generic `router_top10`).
    pub native_router: bool,
    /// `native_moe_combine_enabled()` (else `moe_combine`).
    pub native_combine: bool,
    /// `expert_layout().native` (GGUF-format experts; else S2 Q8_0 scaled, refused).
    pub native_experts: bool,
    /// `layer_set_native_bf16` (`--native-bf16`): router logits through `bf16_gemv_fp32_mmvf` for single rows.
    pub native_bf16: bool,
    /// `shared_expert_set_native_bf16` (`--native-bf16-extra`): the shared expert's scalar gate through MMVF.
    pub native_bf16_extra: bool,
    /// `native_mmvq` dispatch of the shared expert's projections.
    pub dispatch: NativeHeadDispatch,
    /// sm_120 `GU_SWIGLU` (`original_verify_window_sm120.rs`): the fused gate/up + SwiGLU + q8_1 kernel for the
    /// formats that have one.
    pub gu_swiglu: bool,
}

/// `NativeExpertLayout` of one layer (`native_expert_layout`): `[gate rows | up rows | down rows]`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct ExpertBlob {
    pub gu_type: u32,
    pub d_type: u32,
    pub n_embd: usize,
    pub n_ff: usize,
    pub gu_row: usize,
    pub d_row: usize,
    pub up_off: usize,
    pub down_off: usize,
    pub bytes: usize,
}

/// `expert_layout().fmt[l]`: the (gate/up, down) ggml types of each of the 48 layers' routed experts.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OriginalVerifyExpertFormats {
    formats: [(u32, u32); WINDOW_LAYERS],
    n_embd: usize,
    n_ff: usize,
}

/// Device addresses of one layer's MoE weights (what the pure planners consume).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct MoeLayerAddrs {
    /// `ffn_gate_inp.weight`: bf16 `[experts][n_embd]`.
    pub router: u64,
    /// `ffn_gate_inp_shexp.weight`: bf16 `[n_embd]`.
    pub gate_inp_shexp: u64,
    pub gate_shexp: NativeWeight,
    pub up_shexp: NativeWeight,
    pub down_shexp: NativeWeight,
}

/// One layer's MoE weights as the runtime hands them over.
pub struct OriginalVerifyMoeLayerWeights<'a, 'ctx> {
    pub router: &'a DeviceBuffer<'ctx>,
    pub gate_inp_shexp: &'a DeviceBuffer<'ctx>,
    pub gate_shexp: &'a DeviceBuffer<'ctx>,
    pub gate_shexp_type: u32,
    pub up_shexp: &'a DeviceBuffer<'ctx>,
    pub up_shexp_type: u32,
    pub down_shexp: &'a DeviceBuffer<'ctx>,
    pub down_shexp_type: u32,
}

/// The router and shared-expert weights of all 48 layers plus the routed experts' formats. Construction
/// validates context equality and the exact byte size of every tensor; the accessors yield addresses.
pub struct OriginalVerifyMoeBinding<'a, 'ctx> {
    layers: Vec<OriginalVerifyMoeLayerWeights<'a, 'ctx>>,
    formats: OriginalVerifyExpertFormats,
    n_embd: usize,
    n_ff: usize,
    experts: usize,
}

#[cfg(test)]
#[path = "original_verify_window_moe/tests.rs"]
mod tests;

#[path = "original_verify_window_moe/pcie_fast_kernel_fn.rs"]
mod pcie_fast_kernel_fn;
#[allow(unused_imports)]
use pcie_fast_kernel_fn::align256;
#[allow(unused_imports)]
pub(crate) use pcie_fast_kernel_fn::assets;
#[allow(unused_imports)]
use pcie_fast_kernel_fn::check_rows;
#[allow(unused_imports)]
use pcie_fast_kernel_fn::d_qk;
#[allow(unused_imports)]
use pcie_fast_kernel_fn::expert_blob;
#[allow(unused_imports)]
use pcie_fast_kernel_fn::f32s;
#[allow(unused_imports)]
use pcie_fast_kernel_fn::gu_qk;
#[allow(unused_imports)]
use pcie_fast_kernel_fn::items;
#[allow(unused_imports)]
pub(crate) use pcie_fast_kernel_fn::pcie_fast_kernel;
#[allow(unused_imports)]
use pcie_fast_kernel_fn::plan_word;
#[allow(unused_imports)]
pub(crate) use pcie_fast_kernel_fn::shared_attributes;
#[path = "original_verify_window_moe/plan_f32_to_bf16_fn.rs"]
mod plan_f32_to_bf16_fn;
#[allow(unused_imports)]
pub(crate) use plan_f32_to_bf16_fn::BatchedRows;
#[allow(unused_imports)]
pub(crate) use plan_f32_to_bf16_fn::expert_scratch;
#[allow(unused_imports)]
use plan_f32_to_bf16_fn::plan_f32_to_bf16;
#[allow(unused_imports)]
pub(crate) use plan_f32_to_bf16_fn::plan_quantize_expert_input;
#[allow(unused_imports)]
use plan_f32_to_bf16_fn::plan_route;
#[allow(unused_imports)]
pub(crate) use plan_f32_to_bf16_fn::plan_router;
#[allow(unused_imports)]
pub(crate) use plan_f32_to_bf16_fn::plan_shared_expert;
#[path = "original_verify_window_moe/plan_expert_groups_fn.rs"]
mod plan_expert_groups_fn;
#[allow(unused_imports)]
pub(crate) use plan_expert_groups_fn::ExpertGroupSite;
#[allow(unused_imports)]
pub(crate) use plan_expert_groups_fn::plan_combine;
#[allow(unused_imports)]
pub(crate) use plan_expert_groups_fn::plan_expert_groups;
#[allow(unused_imports)]
pub(crate) use plan_expert_groups_fn::plan_hit_add;
