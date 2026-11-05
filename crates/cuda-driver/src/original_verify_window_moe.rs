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
use super::kernels::{A, ArenaMap, AssetSpec, Launch};
use super::proj::{self, NativeWeight, plan_bf16_gemv, plan_mmvq, plan_quantize_q8_1};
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
    sha: [143,223,223,142,246,22,105,140,18,48,31,125,244,113,111,192,34,191,52,180,25,9,158,76,151,39,41,146,11,213,244,167],
    entries: &[E_TO_BF16],
    unsealed: "Original verifier asset unsealed: mtp_original_full_element.ptx (f32_to_bf16_bulk)",
};

const E_ROUTE: &str = "mtp_full_route";
/// `native_router.cu` (`native_router_top10(_multi)`).
pub(crate) static ROUTER: AssetSpec = AssetSpec {
    name: "mtp_original_full_router.ptx",
    ptx: include_bytes!("mtp_original_full_router.ptx"),
    sha: [190,110,60,145,228,246,131,20,100,245,153,55,135,240,191,249,105,188,93,40,57,95,36,34,107,136,103,107,48,105,168,203],
    entries: &[E_ROUTE],
    unsealed: "Original verifier asset unsealed: mtp_original_full_router.ptx (native router top-10)",
};

const E_ROUTER_TOP10: &str =
    "_ZN6strata7kernels67_GLOBAL__N__bb863e17_34_mtp_original_full_router_legacy_cu_731ba72319router_top10_kernelEPKfiiiPiPf";
/// `router_top10.cu` (`router_top10`, the generic router when the native one is off).
pub(crate) static ROUTER_LEGACY: AssetSpec = AssetSpec {
    name: "mtp_original_full_router_legacy.ptx",
    ptx: include_bytes!("mtp_original_full_router_legacy.ptx"),
    sha: [165,132,18,36,151,87,204,53,30,184,51,46,128,126,121,241,179,218,88,101,87,77,15,183,23,158,245,88,223,112,175,36],
    entries: &[E_ROUTER_TOP10],
    unsealed: "Original verifier asset unsealed: mtp_original_full_router_legacy.ptx (router_top10)",
};

const E_NATIVE_SWIGLU: &str =
    "_ZN6strata7kernels60_GLOBAL__N__f559df67_27_mtp_original_full_shared_cu_0708558f20native_swiglu_kernelEPKfS3_Pfi";
const E_SCALAR_GATE: &str =
    "_ZN6strata7kernels60_GLOBAL__N__f559df67_27_mtp_original_full_shared_cu_0708558f18scalar_gate_kernelEPKtS3_Pfi";
const E_SIGMOID: &str =
    "_ZN6strata7kernels60_GLOBAL__N__f559df67_27_mtp_original_full_shared_cu_0708558f28native_scalar_sigmoid_kernelEPf";
const E_SIGMOID_MULTI: &str =
    "_ZN6strata7kernels60_GLOBAL__N__f559df67_27_mtp_original_full_shared_cu_0708558f34native_scalar_sigmoid_multi_kernelEPf";
const E_SCALE_ROWS: &str =
    "_ZN6strata7kernels60_GLOBAL__N__f559df67_27_mtp_original_full_shared_cu_0708558f17scale_rows_kernelEPfPKfi";
const E_MOE_COMBINE: &str =
    "_ZN6strata7kernels60_GLOBAL__N__f559df67_27_mtp_original_full_shared_cu_0708558f18moe_combine_kernelEPKfS3_S3_Pfiii";
/// `shared_expert.cu` (the Original TU: `shared_expert_multi`'s kernels and `moe_combine`).
pub(crate) static SHARED: AssetSpec = AssetSpec {
    name: "mtp_original_full_shared.ptx",
    ptx: include_bytes!("mtp_original_full_shared.ptx"),
    sha: [179,111,67,38,146,228,63,121,72,162,83,140,34,202,181,94,246,124,98,91,141,68,97,198,124,162,162,117,25,185,224,240],
    entries: &[E_NATIVE_SWIGLU, E_SCALAR_GATE, E_SIGMOID, E_SIGMOID_MULTI, E_SCALE_ROWS, E_MOE_COMBINE],
    unsealed: "Original verifier asset unsealed: mtp_original_full_shared.ptx (shared expert)",
};

const E_SWIGLU_ENTRIES: &str =
    "_ZN6strata7kernels65_GLOBAL__N__a184a76c_28_mtp_original_full_head_iq_cu_934c6f21_28421swiglu_entries_kernelEPKfS3_Pfx";
const E_QUANTIZE_Q8_1: &str =
    "_ZN6strata7kernels65_GLOBAL__N__a184a76c_28_mtp_original_full_head_iq_cu_934c6f21_28420quantize_q8_1_kernelEPKfP10block_q8_1x";
/// `iq_kernels.cu`: the entry-wise SwiGLU and the q8_1 quantizer of `native_expert_grouped` /
/// `quantize_q8_1_rows`. The same PTX file as `proj::HEAD_IQ` (same pin); `proj` names only the MMVQ heads,
/// so the window's MoE owns this entry list under a distinct asset name (the lead's loader must key modules by
/// this name or union the entry lists of both specs).
pub(crate) static HEAD_IQ_EXPERT: AssetSpec = AssetSpec {
    name: "mtp_original_full_head_iq.ptx#window-moe",
    ptx: include_bytes!("mtp_original_full_head_iq.ptx"),
    sha: [229,116,82,204,172,119,42,138,138,119,37,59,198,201,100,235,183,188,97,253,178,233,117,39,169,119,95,140,207,60,59,159],
    entries: &[E_SWIGLU_ENTRIES, E_QUANTIZE_Q8_1],
    unsealed: "Original verifier asset unsealed: mtp_original_full_head_iq.ptx (expert swiglu / q8_1 quantize)",
};

const E_ADD_HITS: &str =
    "_ZN6strata7kernels56_GLOBAL__N__2b3d023b_23_mtp_original_full_s2_cu_9e2602a815add_hits_kernelEPfPKfPKiS6_i";
/// `s2_expert_grouped.cu` (`moe_hit_add`).
pub(crate) static S2_HITS: AssetSpec = AssetSpec {
    name: "mtp_original_full_s2.ptx",
    ptx: include_bytes!("mtp_original_full_s2.ptx"),
    sha: [251,185,23,213,144,234,128,51,138,123,223,7,178,202,109,69,143,167,39,99,186,39,158,87,107,204,30,236,136,54,253,85],
    entries: &[E_ADD_HITS],
    unsealed: "Original verifier asset unsealed: mtp_original_full_s2.ptx (moe_hit_add)",
};

const E_COMBINE: &str = "mtp_full_combine";
/// `native_moe.cu` (`native_moe_combine(_multi)`).
pub(crate) static COMBINE: AssetSpec = AssetSpec {
    name: "mtp_original_full_combine.ptx",
    ptx: include_bytes!("mtp_original_full_combine.ptx"),
    sha: [34,83,254,45,100,19,80,244,68,90,10,105,196,160,252,34,184,92,47,255,202,124,189,83,111,254,93,41,18,248,31,183],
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
    "window_moe_gu_16", "window_moe_gu_17", "window_moe_gu_18", "window_moe_gu_21", "window_moe_gu_22",
    "window_moe_gu_23", "window_moe_gu_29", "window_moe_gu_42", "window_moe_gu_12", "window_moe_gu_13",
    "window_moe_gu_8", "window_moe_down_20", "window_moe_down_23", "window_moe_down_42", "window_moe_down_7",
    "window_moe_down_8",
];
/// The grouped native-expert gate/up and down kernels (new source `original_verify_window_moe_experts.cu`: the
/// `native_gu(_multi)_kernel<T>` / `native_down(_multi)_kernel<T>` templates instantiated for the target's formats;
/// PTX compiled with nvcc 13.2.86 and sealed on 2026-10-15).
pub(crate) static EXPERTS: AssetSpec = AssetSpec {
    name: "original_verify_window_moe_experts.ptx",
    ptx: include_bytes!("original_verify_window_moe_experts.ptx"),
    sha: [36, 210, 140, 205, 156, 58, 91, 190, 219, 235, 147, 59, 79, 235, 55, 111, 132, 10, 116, 226, 26, 68, 130, 23, 72, 140, 6, 238, 35, 130, 17, 87],
    entries: EXPERT_ENTRIES,
    unsealed: "Original verifier asset unsealed: original_verify_window_moe_experts.ptx (grouped native expert gate/up and down)",
};

/// The verify window's PCIe staging copy over the three-span expert source (`original_verify_window_pcie.cu`:
/// `fetch_blobs_kernel` reading the gate/up/down aliases of each PCIe expert; PTX compiled with nvcc 13.2.86 for
/// sm_120, sm_86 companion in `sm86_table`), launched only by windows recorded with `pcie_mode` 2.
pub(crate) static PCIE: AssetSpec = AssetSpec {
    name: "original_verify_window_pcie.ptx",
    ptx: include_bytes!("original_verify_window_pcie.ptx"),
    sha: [203, 235, 50, 63, 118, 71, 104, 47, 238, 158, 211, 241, 47, 183, 183, 165, 179, 235, 25, 47, 33, 102, 198, 236, 150, 184, 29, 85, 195, 186, 185, 209],
    entries: &["verify_fetch_spans_kernel"],
    unsealed: "Original verifier asset unsealed: original_verify_window_pcie.ptx (PCIe span staging copy)",
};

/// Alternative PCIe staging copy kernels (`original_verify_window_pcie_fast.cu`, claude/decode-parity): several 16-byte
/// loads in flight per thread. Loaded and launched only when `LELEKA_PCIE_KERNEL` names one (no sm_86 companion yet).
pub(crate) static PCIE_FAST: AssetSpec = AssetSpec {
    name: "original_verify_window_pcie_fast.ptx",
    ptx: include_bytes!("original_verify_window_pcie_fast.ptx"),
    sha: [116, 7, 133, 159, 141, 136, 129, 102, 63, 58, 100, 110, 190, 40, 140, 49, 19, 140, 206, 50, 39, 193, 197, 217, 226, 229, 146, 100, 142, 215, 122, 234],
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

/// `LELEKA_PCIE_KERNEL` = `k1u4|k1u8|k1u16|k2u4|k2u8|k2u16` selects an alternative staging copy kernel of the copy-kernel
/// PCIe mode (default: the sealed `verify_fetch_spans_kernel`); `LELEKA_PCIE_GRID=BLOCKSxTHREADS` its launch shape
/// (default 384x256, the Original's `48 * 8` blocks of 256).
pub(crate) fn pcie_fast_kernel() -> Option<(&'static str, [u32; 3], [u32; 3])> {
    static CHOICE: std::sync::OnceLock<Option<(&'static str, [u32; 3], [u32; 3])>> = std::sync::OnceLock::new();
    *CHOICE.get_or_init(|| {
        let name = match std::env::var("LELEKA_PCIE_KERNEL").ok()?.as_str() {
            "k1u4" => "verify_fetch_spans_k1u4_kernel",
            "k1u8" => "verify_fetch_spans_k1u8_kernel",
            "k1u16" => "verify_fetch_spans_k1u16_kernel",
            "k2u4" => "verify_fetch_spans_k2u4_kernel",
            "k2u8" => "verify_fetch_spans_k2u8_kernel",
            "k2u16" => "verify_fetch_spans_k2u16_kernel",
            _ => return None,
        };
        let (blocks, threads) = std::env::var("LELEKA_PCIE_GRID")
            .ok()
            .and_then(|v| {
                let (b, t) = v.split_once('x')?;
                Some((b.parse::<u32>().ok()?, t.parse::<u32>().ok()?))
            })
            .filter(|&(b, t)| (1..=4096).contains(&b) && (32..=1024).contains(&t) && t % 32 == 0)
            .unwrap_or((48 * 8, 256));
        Some((name, [blocks, 1, 1], [threads, 1, 1]))
    })
}

/// Every module the MoE producers may launch from (the lead loads them all before capture).
pub(crate) fn assets() -> Vec<&'static AssetSpec> {
    vec![
        &proj::HEAD_NATIVE,
        &proj::HEAD_IQ,
        &proj::BF16,
        &ELEMENT,
        &ROUTER,
        &ROUTER_LEGACY,
        &SHARED,
        &HEAD_IQ_EXPERT,
        &S2_HITS,
        &COMBINE,
        &EXPERTS,
        &PCIE,
    ]
    .into_iter()
    .chain(pcie_fast_kernel().map(|_| &PCIE_FAST))
    .collect()
}

/// Kernels of the MoE family that need `MAX_DYNAMIC_SHARED_SIZE` raised before capture: none (the generic
/// router uses 6656 bytes, every other kernel static shared memory only).
pub(crate) fn shared_attributes(_knobs: &MoeKnobs) -> Vec<(&'static AssetSpec, &'static str, usize)> {
    Vec::new()
}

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
    /// sm_120 `GU_SWIGLU` (`original_verify_window_sm120.rs`): the fused gate/up + SwiGLU + q8_1 kernel for the formats that have one.
    pub gu_swiglu: bool,
}
impl MoeKnobs {
    pub(crate) fn mode17() -> Self {
        Self {
            native_router: true,
            native_combine: true,
            native_experts: true,
            native_bf16: true,
            native_bf16_extra: true,
            dispatch: NativeHeadDispatch::default(),
            gu_swiglu: false,
        }
    }
}

/// Values per block of the gate/up types `native_expert_grouped` takes (`gu_qk`), 0 for any other.
const fn gu_qk(ty: u32) -> usize {
    match ty {
        16 | 17 | 18 | 21 | 22 | 23 | 29 | 12 | 13 => 256,
        42 => 64,
        8 => 32,
        _ => 0,
    }
}
/// Values per block of the down types (`d_qk`), 0 for any other.
const fn d_qk(ty: u32) -> usize {
    match ty {
        23 => 256,
        42 => 64,
        20 | 7 | 8 => 32,
        _ => 0,
    }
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
impl ExpertBlob {
    /// The by-value 64-byte struct kernel parameter, as its eight little-endian words
    /// (`int gu_type, d_type; int64 n_embd, n_ff; size_t gu_row, d_row, up_off, down_off, bytes`).
    fn words(&self) -> Vec<u64> {
        vec![
            u64::from(self.gu_type) | (u64::from(self.d_type) << 32),
            self.n_embd as u64,
            self.n_ff as u64,
            self.gu_row as u64,
            self.d_row as u64,
            self.up_off as u64,
            self.down_off as u64,
            self.bytes as u64,
        ]
    }
}

/// `native_expert_supported` + `native_expert_layout`.
fn expert_blob(gu_type: u32, d_type: u32, n_embd: usize, n_ff: usize) -> Result<ExpertBlob> {
    let (qg, qd) = (gu_qk(gu_type), d_qk(d_type));
    if qg == 0 || qd == 0 || n_embd % qg != 0 || n_ff % qd != 0 || n_embd % 256 != 0 || (n_ff * n_embd) % 256 != 0 {
        return Err(Error::UnsupportedQwenOperation);
    }
    let gu_row = native_head_row_bytes(gu_type, n_embd)?;
    let d_row = native_head_row_bytes(d_type, n_ff)?;
    let up_off = n_ff.checked_mul(gu_row).ok_or(Error::InvalidSize)?;
    let down_off = up_off.checked_mul(2).ok_or(Error::InvalidSize)?;
    let bytes = n_embd.checked_mul(d_row).and_then(|d| d.checked_add(down_off)).ok_or(Error::InvalidSize)?;
    Ok(ExpertBlob { gu_type, d_type, n_embd, n_ff, gu_row, d_row, up_off, down_off, bytes })
}

/// `expert_layout().fmt[l]`: the (gate/up, down) ggml types of each of the 48 layers' routed experts.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OriginalVerifyExpertFormats {
    formats: [(u32, u32); WINDOW_LAYERS],
    n_embd: usize,
    n_ff: usize,
}
impl OriginalVerifyExpertFormats {
    /// Every pair must be one `native_expert_grouped` has kernels for at these dimensions; anything else
    /// is refused here, before a window is recorded.
    pub fn new(formats: [(u32, u32); WINDOW_LAYERS], n_embd: usize, n_ff: usize) -> Result<Self> {
        for &(gu, d) in &formats {
            expert_blob(gu, d, n_embd, n_ff)?;
        }
        Ok(Self { formats, n_embd, n_ff })
    }
    pub(crate) fn blob(&self, layer: usize) -> Result<ExpertBlob> {
        let &(gu, d) = self.formats.get(layer).ok_or(Error::InvalidQwenShape)?;
        expert_blob(gu, d, self.n_embd, self.n_ff)
    }
    /// `expert_layout().blob_bytes(l)`; the lead compares it with `OriginalVerifyExpertLayout`.
    pub fn blob_bytes(&self, layer: usize) -> Result<usize> {
        Ok(self.blob(layer)?.bytes)
    }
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
impl<'a, 'ctx> OriginalVerifyMoeBinding<'a, 'ctx> {
    pub fn new(
        context: &Context<'_>,
        geometry: &OriginalVerifyGeometry,
        layers: Vec<OriginalVerifyMoeLayerWeights<'a, 'ctx>>,
        formats: OriginalVerifyExpertFormats,
    ) -> Result<Self> {
        let (n_embd, n_ff, experts) = (geometry.n, geometry.ff, geometry.experts);
        if layers.len() != WINDOW_LAYERS || formats.n_embd != n_embd || formats.n_ff != n_ff {
            return Err(Error::InvalidQwenShape);
        }
        let router_bytes = experts.checked_mul(n_embd).and_then(|x| x.checked_mul(2)).ok_or(Error::InvalidSize)?;
        for layer in &layers {
            admit(context, layer.router, router_bytes)?;
            admit(context, layer.gate_inp_shexp, n_embd * 2)?;
            admit(context, layer.gate_shexp, n_ff * native_head_row_bytes(layer.gate_shexp_type, n_embd)?)?;
            admit(context, layer.up_shexp, n_ff * native_head_row_bytes(layer.up_shexp_type, n_embd)?)?;
            admit(context, layer.down_shexp, n_embd * native_head_row_bytes(layer.down_shexp_type, n_ff)?)?;
        }
        Ok(Self { layers, formats, n_embd, n_ff, experts })
    }
    pub fn validate_context(&self, context: &Context<'_>) -> Result<()> {
        for l in &self.layers {
            for b in [l.router, l.gate_inp_shexp, l.gate_shexp, l.up_shexp, l.down_shexp] {
                if !std::ptr::eq(context, b.context) {
                    return Err(Error::ContextMismatch);
                }
            }
        }
        Ok(())
    }
    pub fn formats(&self) -> &OriginalVerifyExpertFormats {
        &self.formats
    }
    /// Re-validates the sizes (a closed or resized buffer fails) and returns the layer's addresses.
    pub(crate) fn addrs(&self, layer: usize) -> Result<MoeLayerAddrs> {
        let l = self.layers.get(layer).ok_or(Error::InvalidQwenShape)?;
        let (n, f) = (self.n_embd, self.n_ff);
        let address = |b: &DeviceBuffer<'_>, bytes: usize| -> Result<u64> {
            if b.len() != bytes {
                return Err(Error::ShapeMismatch { expected: bytes, actual: b.len() });
            }
            Ok(handle(b)?.qwen_address())
        };
        Ok(MoeLayerAddrs {
            router: address(l.router, self.experts * n * 2)?,
            gate_inp_shexp: address(l.gate_inp_shexp, n * 2)?,
            gate_shexp: NativeWeight {
                ty: l.gate_shexp_type,
                data: address(l.gate_shexp, f * native_head_row_bytes(l.gate_shexp_type, n)?)?,
            },
            up_shexp: NativeWeight {
                ty: l.up_shexp_type,
                data: address(l.up_shexp, f * native_head_row_bytes(l.up_shexp_type, n)?)?,
            },
            down_shexp: NativeWeight {
                ty: l.down_shexp_type,
                data: address(l.down_shexp, n * native_head_row_bytes(l.down_shexp_type, f)?)?,
            },
        })
    }
}

// ---------------------------------------------------------------------------------------------
// Planner helpers
// ---------------------------------------------------------------------------------------------

/// Rows `[begin, end)` of a group must lie in the window (`n <= max_t`) and the group must be A or B.
fn check_rows(g: &OriginalVerifyGeometry, rows: Rows) -> Result<usize> {
    if rows.begin >= rows.end || rows.end > g.max_t || rows.group > 1 {
        return Err(Error::InvalidQwenShape);
    }
    Ok(rows.len())
}
/// `n_elems` consecutive `elem`-byte items of a span starting at item `first`.
fn items(arena: &dyn ArenaMap, name: &str, first: usize, count: usize, elem: usize) -> Result<u64> {
    arena.span(name, first * elem, count * elem)
}
fn f32s(arena: &dyn ArenaMap, name: &str, first: usize, count: usize) -> Result<u64> {
    items(arena, name, first, count, 4)
}
/// Word `word` of group `group`'s device plan copy (`plan_ + group * (plan_i32_ + 16)`).
fn plan_word(arena: &dyn ArenaMap, g: &OriginalVerifyGeometry, group: usize, word: usize) -> Result<u64> {
    let layout = PlanLayout::new(g.max_t * g.k);
    if group > 1 || word >= layout.words {
        return Err(Error::InvalidQwenShape);
    }
    arena.span("plan", (group * layout.device_stride() + word) * 4, 4)
}
fn align256(n: usize) -> usize {
    (n + 255) & !255
}

/// `f32_to_bf16_bulk(x, y, count)`: `to_bf16_kernel<<<ceil(count/256), 256>>>(x, y, count)`.
fn plan_f32_to_bf16(x: u64, y: u64, count: usize) -> Result<Launch> {
    Launch::new(
        &ELEMENT,
        E_TO_BF16,
        [count.div_ceil(256) as u32, 1, 1],
        [256, 1, 1],
        0,
        vec![A::P(x), A::P(y), A::I64(count as i64)],
    )
}

// ---------------------------------------------------------------------------------------------
// router
// ---------------------------------------------------------------------------------------------

/// `route<<<tokens, (32, 8)>>>(logits, ids, weights)` (`native_router_top10(_multi)`).
fn plan_route(logits: u64, ids: u64, weights: u64, tokens: usize) -> Result<Launch> {
    Launch::new(
        &ROUTER,
        E_ROUTE,
        [tokens as u32, 1, 1],
        [32, 8, 1],
        0,
        vec![A::P(logits), A::P(ids), A::P(weights)],
    )
}

/// The router of a group: Router logits and top-10 for rows `[tb, te)`.
///
/// `batched` is the recorder's `dec_batch && n > 1 && native_router` (NE == 512, K == 10): ONE logits GEMV
/// reading the weight once (`bf16_gemv_fp32_mmvf_multi`) and one top-10 launch. Otherwise each row runs
/// `moe_route`: `bf16_gemv_fp32_mmvf` (under `--native-bf16`; without it the Original converts the activation
/// with `f32_to_bf16_bulk` and runs `bf16_gemv_split`, which has no sealed owner) and `native_router_top10`,
/// or the generic `router_top10_kernel<<<1, 512, 6656>>>` when the native router is off.
pub(crate) fn plan_router(
    arena: &dyn ArenaMap,
    g: &OriginalVerifyGeometry,
    knobs: &MoeKnobs,
    router: u64,
    rows: Rows,
    batched: bool,
) -> Result<Vec<Launch>> {
    let n = check_rows(g, rows)?;
    let (n_embd, ne, k, tb) = (g.n, g.experts, g.k, rows.begin);
    if ne != 512 || k != 10 {
        return unavailable!("router", "the router kernels are the canonical 512 experts x top-10 only");
    }
    let mixed = |t: usize, c: usize| f32s(arena, "mixed", t * n_embd, c * n_embd);
    let logits = |t: usize, c: usize| f32s(arena, "logits", t * ne, c * ne);
    let ids = |t: usize, c: usize| items(arena, "ids", t * k, c * k, 4);
    let weights = |t: usize, c: usize| f32s(arena, "w", t * k, c * k);
    if batched {
        if n < 2 || !knobs.native_router {
            return Err(Error::InvalidQwenShape);
        }
        let (x, y) = (mixed(tb, n)?, logits(tb, n)?);
        return Ok(vec![
            plan_bf16_gemv(x, n_embd, router, y, ne, n_embd, ne, n)?,
            plan_route(y, ids(tb, n)?, weights(tb, n)?, n)?,
        ]);
    }
    if !knobs.native_bf16 {
        return unavailable!(
            "router",
            "per-row routing without --native-bf16 needs f32_to_bf16_bulk + bf16_gemv_split, which has no sealed owner"
        );
    }
    let mut out = Vec::with_capacity(2 * n);
    for t in rows.begin..rows.end {
        let (x, y) = (mixed(t, 1)?, logits(t, 1)?);
        out.push(plan_bf16_gemv(x, n_embd, router, y, ne, n_embd, ne, 1)?);
        if knobs.native_router {
            out.push(plan_route(y, ids(t, 1)?, weights(t, 1)?, 1)?);
        } else {
            // router_top10(logits, 1, NE, K, ids, weights): threads = min(NE, 512) rounded to a warp,
            // smem = taken (NE rounded to 16) + NE doubles + NE floats.
            let smem = ((ne + 15) & !15) + ne * 8 + ne * 4;
            out.push(Launch::new(
                &ROUTER_LEGACY,
                E_ROUTER_TOP10,
                [1, 1, 1],
                [((ne.min(512) + 31) & !31) as u32, 1, 1],
                smem as u32,
                vec![A::P(y), A::I32(1), A::I32(ne as i32), A::I32(k as i32), A::P(ids(t, 1)?), A::P(weights(t, 1)?)],
            )?);
        }
    }
    Ok(out)
}

// ---------------------------------------------------------------------------------------------
// shared expert
// ---------------------------------------------------------------------------------------------

/// The shared expert of a group: `f32_to_bf16_bulk` of the rows, then `shared_expert_multi(n, xm, sh_bf16,
/// nsw, ffn_gate_inp_shexp, sh_gate, sh_up, sh_g, shared, N, n_ff)`. `dec_batch` is `STRATA_DEC_BATCH`: one
/// contiguous conversion and (under `--native-bf16-extra`, n > 1) one gate GEMV + one sigmoid launch.
pub(crate) fn plan_shared_expert(
    arena: &dyn ArenaMap,
    g: &OriginalVerifyGeometry,
    knobs: &MoeKnobs,
    w: &MoeLayerAddrs,
    rows: Rows,
    dec_batch: bool,
) -> Result<Vec<Launch>> {
    let n = check_rows(g, rows)?;
    let (n_embd, n_ff, tb) = (g.n, g.ff, rows.begin);
    let xm = f32s(arena, "mixed", tb * n_embd, n * n_embd)?;
    let bf16 = |t: usize, c: usize| items(arena, "sh_bf16", t * n_embd, c * n_embd, 2);
    let mut out = Vec::new();
    let tiny = super::chain::flags().tiny;
    // `sh_bf16` is read only by the scalar gate that runs without --native-bf16-extra
    if tiny && knobs.native_bf16_extra {
    } else if dec_batch {
        out.push(plan_f32_to_bf16(xm, bf16(tb, n)?, n * n_embd)?);
    } else {
        for t in rows.begin..rows.end {
            out.push(plan_f32_to_bf16(f32s(arena, "mixed", t * n_embd, n_embd)?, bf16(t, 1)?, n_embd)?);
        }
    }
    // shared_expert_multi
    // `nw.q8_1 = xq_`: first the n activation rows (N values), then the n activated gate rows (n_ff values)
    let xq = arena.span("xq", 0, n * proj::q8_1_row_bytes(n_embd.max(n_ff)))?;
    let gate = f32s(arena, "sh_gate", tb * n_ff, n * n_ff)?;
    let up = f32s(arena, "sh_up", tb * n_ff, n * n_ff)?;
    let gscalar = f32s(arena, "sh_g", tb, n)?;
    let shared = f32s(arena, "shared", tb * n_embd, n * n_embd)?;
    out.push(plan_quantize_q8_1(xm, xq, n_embd, n)?);
    out.push(plan_mmvq(&w.gate_shexp, xq, gate, n_embd, n_ff, n, knobs.dispatch)?);
    out.push(plan_mmvq(&w.up_shexp, xq, up, n_embd, n_ff, n, knobs.dispatch)?);
    let count = n_ff * n;
    out.push(Launch::new(
        &SHARED,
        E_NATIVE_SWIGLU,
        [count.div_ceil(128) as u32, 1, 1],
        [128, 1, 1],
        0,
        vec![A::P(gate), A::P(up), A::P(gate), A::I32(count as i32)],
    )?);
    out.push(plan_quantize_q8_1(gate, xq, n_ff, n)?);
    out.push(plan_mmvq(&w.down_shexp, xq, shared, n_ff, n_embd, n, knobs.dispatch)?);
    if knobs.native_bf16_extra && dec_batch && n > 1 {
        // one GEMV for all rows (outputs identical), one sigmoid launch with thread t = token t
        out.push(plan_bf16_gemv(xm, n_embd, w.gate_inp_shexp, gscalar, 1, n_embd, 1, n)?);
        if !tiny {
            out.push(Launch::new(&SHARED, E_SIGMOID_MULTI, [1, 1, 1], [n as u32, 1, 1], 0, vec![A::P(gscalar)])?);
        }
    } else {
        for t in 0..n {
            let g_t = f32s(arena, "sh_g", tb + t, 1)?;
            if knobs.native_bf16_extra {
                let x_t = f32s(arena, "mixed", (tb + t) * n_embd, n_embd)?;
                out.push(plan_bf16_gemv(x_t, n_embd, w.gate_inp_shexp, g_t, 1, n_embd, 1, 1)?);
                if !tiny {
                    out.push(Launch::new(&SHARED, E_SIGMOID, [1, 1, 1], [1, 1, 1], 0, vec![A::P(g_t)])?);
                }
            } else {
                out.push(Launch::new(
                    &SHARED,
                    E_SCALAR_GATE,
                    [1, 1, 1],
                    [256, 1, 1],
                    0,
                    vec![A::P(bf16(tb + t, 1)?), A::P(w.gate_inp_shexp), A::P(g_t), A::I32(n_embd as i32)],
                )?);
            }
        }
    }
    if tiny && knobs.native_bf16_extra {
        // sigmoid of the gate scalar folded into the row scale (the gate buffer is left raw)
        out.push(Launch::new(
            &super::chain::CHAIN,
            super::chain::E_SCALE_SIGMOID,
            [n_embd.div_ceil(128) as u32, n as u32, 1],
            [128, 1, 1],
            0,
            vec![A::P(shared), A::P(gscalar), A::I32(n_embd as i32)],
        )?);
        return Ok(out);
    }
    out.push(Launch::new(
        &SHARED,
        E_SCALE_ROWS,
        [n_embd.div_ceil(128) as u32, n as u32, 1],
        [128, 1, 1],
        0,
        vec![A::P(shared), A::P(gscalar), A::I32(n_embd as i32)],
    )?);
    Ok(out)
}

// ---------------------------------------------------------------------------------------------
// expert input quantization, grouped experts, hit add, combine
// ---------------------------------------------------------------------------------------------

/// `quantize_q8_1_rows(xm, n, N, nat_xq_ + tb * (N/32) * 36)`: `quantize_q8_1_kernel<<<ceil(n*N/256), 256>>>`.
/// Only the native (GGUF-format) experts; the S2 path (`quantize_q8_0_scaled` into hit_xq / hit_xs) is refused.
pub(crate) fn plan_quantize_expert_input(
    arena: &dyn ArenaMap,
    g: &OriginalVerifyGeometry,
    knobs: &MoeKnobs,
    rows: Rows,
) -> Result<Vec<Launch>> {
    let n = check_rows(g, rows)?;
    if !knobs.native_experts {
        return unavailable!(
            "quantize_expert_input",
            "S2 Q8_0 scaled experts (quantize_q8_0_scaled + moe_grouped_s2) have no window owner"
        );
    }
    let (n_embd, tb) = (g.n, rows.begin);
    let row_bytes = proj::q8_1_row_bytes(n_embd);
    let x = f32s(arena, "mixed", tb * n_embd, n * n_embd)?;
    let y = arena.span("nat_xq", tb * row_bytes, n * row_bytes)?;
    let total = n * n_embd;
    Ok(vec![Launch::new(
        &HEAD_IQ_EXPERT,
        E_QUANTIZE_Q8_1,
        [total.div_ceil(256) as u32, 1, 1],
        [256, 1, 1],
        0,
        vec![A::P(x), A::P(y), A::I64(total as i64)],
    )?])
}

/// Byte offsets inside `hit_scratch_` (`native_expert_grouped`): gate, up, h (each `fa` bytes) then hq.
pub(crate) fn expert_scratch(cap: usize, n_ff: usize) -> (usize, usize) {
    let fa = align256(cap * n_ff * 4);
    let total = 3 * fa + align256(cap * (n_ff / 32) * 36);
    (fa, total)
}

/// `grouped(gp, gs, gn)` of `post`: `native_expert_grouped(L, ...)` for one tier, `L` the layer's native
/// layout and `cap = n * K` groups / entries.
pub(crate) fn plan_expert_groups(
    arena: &dyn ArenaMap,
    g: &OriginalVerifyGeometry,
    knobs: &MoeKnobs,
    formats: &OriginalVerifyExpertFormats,
    layer: usize,
    rows: Rows,
    tier: ExpertTier,
) -> Result<Vec<Launch>> {
    let n = check_rows(g, rows)?;
    if !knobs.native_experts {
        return unavailable!(
            "expert_groups",
            "S2 Q8_0 scaled experts (moe_grouped_s2) have no window owner; only native experts are bound"
        );
    }
    let blob = formats.blob(layer)?;
    if blob.n_embd != g.n || blob.n_ff != g.ff {
        return Err(Error::InvalidQwenShape);
    }
    let gu_entry = GU_ENTRIES.iter().find(|e| e.0 == blob.gu_type).ok_or(Error::UnsupportedQwenOperation)?.1;
    let down_entry = DOWN_ENTRIES.iter().find(|e| e.0 == blob.d_type).ok_or(Error::UnsupportedQwenOperation)?.1;
    let layout = PlanLayout::new(g.max_t * g.k);
    let (ptr_word, start_word, count_word) = match tier {
        ExpertTier::Vram => (layout.ptr, layout.start, layout.counts),
        ExpertTier::Pcie => (layout.ptr2, layout.start2, layout.counts + 2),
    };
    let group = rows.group;
    let grp_ptr = plan_word(arena, g, group, ptr_word)?;
    let grp_start = plan_word(arena, g, group, start_word)?;
    let n_groups = plan_word(arena, g, group, count_word)?;
    let ent_dst = plan_word(arena, g, group, layout.dst)?;
    let ent_tok = plan_word(arena, g, group, layout.tok)?;
    let (n_embd, n_ff, tb) = (g.n, g.ff, rows.begin);
    let cap = n * g.k;
    let row_bytes = proj::q8_1_row_bytes(n_embd);
    let x_q8_1 = arena.span("nat_xq", tb * row_bytes, n * row_bytes)?;
    let (fa, scratch_bytes) = expert_scratch(cap, n_ff);
    let scratch = arena.span("hit_scratch", 0, scratch_bytes)?;
    let (gate, up, h, hq) = (scratch, scratch + fa as u64, scratch + 2 * fa as u64, scratch + 3 * fa as u64);
    let out = f32s(arena, "hit_out", tb * g.k * n_embd, cap * n_embd)?;
    let nh = cap * n_ff;
    let words = blob.words();
    let tiny = super::chain::flags().tiny;
    let swiglu_quant = |tiny: bool| -> Result<Vec<Launch>> {
        if tiny {
            return Ok(vec![Launch::new(
                &super::chain::CHAIN,
                super::chain::E_SWIGLU_QUANT,
                [nh.div_ceil(256) as u32, 1, 1],
                [256, 1, 1],
                0,
                vec![A::P(gate), A::P(up), A::P(h), A::P(hq), A::I64(nh as i64)],
            )?]);
        }
        Ok(vec![
            Launch::new(
                &HEAD_IQ_EXPERT,
                E_SWIGLU_ENTRIES,
                [nh.div_ceil(256) as u32, 1, 1],
                [256, 1, 1],
                0,
                vec![A::P(gate), A::P(up), A::P(h), A::I64(nh as i64)],
            )?,
            Launch::new(
                &HEAD_IQ_EXPERT,
                E_QUANTIZE_Q8_1,
                [nh.div_ceil(256) as u32, 1, 1],
                [256, 1, 1],
                0,
                vec![A::P(h), A::P(hq), A::I64(nh as i64)],
            )?,
        ])
    };
    let mut launches = Vec::with_capacity(4);
    // sm_120 GU_SWIGLU: one launch for gate/up + SwiGLU + q8_1 where the layer's format has the fused kernel (80 dots a row at n_embd 2560, n_ff a multiple of 32)
    let fused = if knobs.gu_swiglu && blob.n_embd == 2560 && blob.n_ff % 32 == 0 { super::sm120::gu_swiglu_entry(blob.gu_type) } else { None };
    if let Some(entry) = fused {
        // upstream's 88-byte NativeExpertLayout: the 64 bytes above, then tail_off, had_block (+ padding) and d_signs, all zero
        let mut fused_words = words.clone();
        fused_words.extend([0u64; 3]);
        launches.push(Launch::new(
            &super::sm120::GU_SWIGLU,
            entry,
            [(n_ff / 32) as u32, cap as u32, 1],
            [512, 1, 1],
            0,
            vec![A::P(grp_ptr), A::P(grp_start), A::P(n_groups), A::P(ent_tok), A::P(x_q8_1), A::Words(fused_words), A::P(hq)],
        )?);
    } else {
    launches.push(Launch::new(
        &EXPERTS,
        gu_entry,
        [(2 * n_ff).div_ceil(8) as u32, cap as u32, 1],
        [256, 1, 1],
        0,
        vec![
            A::P(grp_ptr),
            A::P(grp_start),
            A::P(n_groups),
            A::P(ent_tok),
            A::P(x_q8_1),
            A::Words(words.clone()),
            A::P(gate),
            A::P(up),
        ],
    )?);
    launches.extend(swiglu_quant(tiny)?);
    }
    launches.push(Launch::new(
        &EXPERTS,
        down_entry,
        [n_embd.div_ceil(8) as u32, cap as u32, 1],
        [256, 1, 1],
        0,
        vec![A::P(grp_ptr), A::P(grp_start), A::P(n_groups), A::P(ent_dst), A::P(hq), A::Words(words), A::P(out)],
    )?);
    Ok(launches)
}

/// `moe_hit_add(parts_ + tb*K*N, hit_out, p_dst, p_counts + 1, cap, N)`:
/// `add_hits_kernel<<<(min(ceil(N/256), 8), cap), 256>>>`.
pub(crate) fn plan_hit_add(arena: &dyn ArenaMap, g: &OriginalVerifyGeometry, rows: Rows) -> Result<Vec<Launch>> {
    let n = check_rows(g, rows)?;
    let layout = PlanLayout::new(g.max_t * g.k);
    let (n_embd, k, tb) = (g.n, g.k, rows.begin);
    let cap = n * k;
    let parts = f32s(arena, "parts", tb * k * n_embd, cap * n_embd)?;
    let hit_out = f32s(arena, "hit_out", tb * k * n_embd, cap * n_embd)?;
    let dst = plan_word(arena, g, rows.group, layout.dst)?;
    let count = plan_word(arena, g, rows.group, layout.counts + 1)?;
    Ok(vec![Launch::new(
        &S2_HITS,
        E_ADD_HITS,
        [n_embd.div_ceil(256).min(8) as u32, cap as u32, 1],
        [256, 1, 1],
        0,
        vec![A::P(parts), A::P(hit_out), A::P(dst), A::P(count), A::I32(n_embd as i32)],
    )?])
}

/// The MoE combine of a group. `batched` is the recorder's `dec_batch && n > 1 && native_combine`: ONE
/// `native_moe_combine_multi` launch (`grid.y` = token). Otherwise `moe_combine_parts` per row:
/// `native_moe_combine` (same kernel, one token) or the legacy double-precision `moe_combine`.
pub(crate) fn plan_combine(
    arena: &dyn ArenaMap,
    g: &OriginalVerifyGeometry,
    knobs: &MoeKnobs,
    rows: Rows,
    batched: bool,
) -> Result<Vec<Launch>> {
    let n = check_rows(g, rows)?;
    let (n_embd, k, tb) = (g.n, g.k, rows.begin);
    let native = |parts: u64, w: u64, shared: u64, bo: u64, tokens: usize| {
        Launch::new(
            &COMBINE,
            E_COMBINE,
            [n_embd.div_ceil(256) as u32, tokens as u32, 1],
            [256, 1, 1],
            0,
            vec![A::P(parts), A::P(w), A::P(shared), A::P(bo), A::I64(n_embd as i64), A::I32(k as i32)],
        )
    };
    if batched {
        if n < 2 || !knobs.native_combine {
            return Err(Error::InvalidQwenShape);
        }
        return Ok(vec![native(
            f32s(arena, "parts", tb * k * n_embd, n * k * n_embd)?,
            f32s(arena, "w", tb * k, n * k)?,
            f32s(arena, "shared", tb * n_embd, n * n_embd)?,
            f32s(arena, "bo", tb * n_embd, n * n_embd)?,
            n,
        )?]);
    }
    let mut out = Vec::with_capacity(n);
    for t in rows.begin..rows.end {
        let parts = f32s(arena, "parts", t * k * n_embd, k * n_embd)?;
        let w = f32s(arena, "w", t * k, k)?;
        let shared = f32s(arena, "shared", t * n_embd, n_embd)?;
        let bo = f32s(arena, "bo", t * n_embd, n_embd)?;
        if knobs.native_combine {
            out.push(native(parts, w, shared, bo, 1)?);
        } else {
            out.push(Launch::new(
                &SHARED,
                E_MOE_COMBINE,
                [n_embd.div_ceil(128) as u32, 1, 1],
                [128, 1, 1],
                0,
                vec![A::P(parts), A::P(w), A::P(shared), A::P(bo), A::I32(n_embd as i32), A::I32(k as i32), A::I32(1)],
            )?);
        }
    }
    Ok(out)
}

#[cfg(test)]
#[path = "original_verify_window_moe/tests.rs"]
mod tests;
