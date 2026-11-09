//! QSA attention-layer producers of the Verifier window (child of `original_verify`).
//!
//! These are the launch plans of the QSA branch of `Verifier::record_window` (verify.cpp, the
//! `pre` lambda), except the projections the lead records with `proj` (`native_quantize_q8_1`
//! and `native_mmvq`): indexer k projection, K norm + RoPE, K/V append into the streamed INT8
//! pools, q/gate split, q norm + RoPE, indexer q projection + norm + RoPE, block scores and
//! top-k, device-side KV streaming resolve, batched decode attention and the output gate. The
//! tail snapshot and the indexer append stay with the retained QSA journal.
//!
//! Every plan is pure (addresses in, `Launch`es out) and drives the genuine sealed kernel with
//! the Original grid, block, shared memory, argument order and strides:
//!
//! * norm / RoPE: `qsa_decode_rms` / `qsa_decode_rope` (Original `native_qsa::norm<256>` and
//!   `native_rope::apply<false>`, compiled with `--use_fast_math` like Original); the RoPE entry
//!   follows whatever argument list the committed PTX declares (ROPE-ARGS ABI 1).
//! * q/gate split: Original uses a `cudaMemcpy2DAsync` node; the plan launches the sealed
//!   `qsa_split_q` copy kernel instead. Both move the identical 32-bit words
//!   (`q[t][h][d] = qfull[t][h][0][d]`), so the bytes are bit-identical.
//! * gate: Original `native_qsa.cu` `gate` under `--use_fast_math`; no sealed PTX holds it with the
//!   Original ABI, so `original_verify_window_qsa_gate.cu` carries it (PTX compiled with nvcc 13.2.86 and sealed on
//!   2026-10-15).
//! * K/V append: `mtp_original_append` (Original `kv_append_q8_kernel`, step driven).
//! * scores / top-k / resolve / attention: `qsa_decode_scores` (Original
//!   `block_scores_multi_kernel`, the Original dispatch for 1..=8 queries), `qsa_topk_ref`,
//!   `leleka_qsa_resolve` + `leleka_qsa_miss_copy`, `leleka_qsa_decode_chunk` / `_merge`.
use super::kernels::{A, ArenaMap, AssetSpec, Launch, LaunchExtent};
use super::proj::{self, Bf16GemvExtents, StridedRows, plan_bf16_gemv};
use super::window_record::Rows;
use super::{OriginalVerifyGeometry, admit, handle};
use crate::qsa_index_ffi::{RopeAbi, rope_abi};
use crate::{Context, DeviceBuffer, Error, Result};

/// `EPS` of verify.cpp (RMS epsilon of every QSA norm).
const EPS: f32 = 1e-6;
/// `QsaShapes::page_size` of the real artifact: one page = one indexer block.
const PAGE_SIZE: i32 = 4;
/// Original `MQ`: queries at most for the multi-query block score kernel.
const SCORE_MAX_QUERIES: usize = 8;
const ATTN_CHUNK: usize = 64;

const DECODE_POSTOPS_ENTRIES: &[&str] = &["qsa_decode_rms", "qsa_decode_rope"];
const SPLIT_ENTRIES: &[&str] = &["qsa_split_q"];
const KV_APPEND_ENTRIES: &[&str] = &["mtp_original_append"];
const SCORE_SINGLE: &str =
    "_ZN6strata7kernels56_GLOBAL__N__2c1021f8_20_qsa_prompt_select_cu_6d57069d_8319block_scores_kernelEPKfS3_S3_PKilPf";
const SELECT_ENTRIES: &[&str] = &["qsa_decode_scores", "qsa_topk_ref", SCORE_SINGLE];
const RESOLVER_ENTRIES: &[&str] = &["leleka_qsa_resolve", "leleka_qsa_miss_copy"];
const ATTENTION_ENTRIES: &[&str] = &["leleka_qsa_decode_chunk", "leleka_qsa_decode_merge"];
const GATE_ENTRIES: &[&str] = &["verify_window_qsa_gate"];

/// Literal Original `native_qsa::norm<256>` and `native_rope::apply<false>`, `--use_fast_math`.
pub(crate) static DECODE_POSTOPS: AssetSpec = AssetSpec {
    name: "qsa_decode_postops.ptx",
    ptx: include_bytes!("qsa_decode_postops.ptx"),
    sha: [
        253, 118, 230, 248, 69, 87, 215, 242, 166, 42, 197, 110, 22, 213, 228, 247, 136, 98, 231, 86, 239, 152, 82,
        176, 77, 89, 25, 153, 33, 58, 81, 25,
    ],
    entries: DECODE_POSTOPS_ENTRIES,
    unsealed: "Original verifier asset unsealed: qsa_decode_postops.ptx (QSA RMS norm / RoPE)",
};
/// `qsa_split_q`: the q half of `qfull` (the q/gate split copy).
pub(crate) static SPLIT: AssetSpec = AssetSpec {
    name: "qsa_prompt_postops.ptx",
    ptx: include_bytes!("qsa_prompt_postops.ptx"),
    sha: [
        72, 106, 115, 176, 107, 58, 52, 242, 152, 245, 126, 146, 194, 12, 200, 57, 77, 197, 157, 123, 216, 75, 92, 204,
        248, 218, 83, 170, 80, 129, 172, 159,
    ],
    entries: SPLIT_ENTRIES,
    unsealed: "Original verifier asset unsealed: qsa_prompt_postops.ptx (QSA q/gate split)",
};
/// Original `kv_append_q8_kernel` (precise flags).
pub(crate) static KV_APPEND: AssetSpec = AssetSpec {
    name: "mtp_original_kv.ptx",
    ptx: include_bytes!("mtp_original_kv.ptx"),
    sha: [
        224, 193, 255, 16, 211, 212, 188, 248, 253, 51, 105, 113, 48, 121, 178, 50, 230, 44, 219, 44, 58, 52, 95, 174,
        196, 157, 30, 102, 118, 63, 145, 31,
    ],
    entries: KV_APPEND_ENTRIES,
    unsealed: "Original verifier asset unsealed: mtp_original_kv.ptx (INT8 KV append)",
};
/// Original `block_scores_multi_kernel` / `block_scores_kernel` / `block_topk_kernel`.
pub(crate) static SELECT: AssetSpec = AssetSpec {
    name: "qsa_prompt_select.ptx",
    ptx: include_bytes!("qsa_prompt_select.ptx"),
    sha: [
        30, 53, 81, 71, 68, 33, 98, 41, 176, 207, 251, 79, 69, 210, 241, 63, 37, 203, 149, 243, 119, 163, 12, 28, 1,
        37, 67, 219, 245, 58, 28, 45,
    ],
    entries: SELECT_ENTRIES,
    unsealed: "Original verifier asset unsealed: qsa_prompt_select.ptx (QSA block scores / top-k)",
};
/// Original `kv_stream.cu` `resolve_kernel` + `copy_kernel`.
pub(crate) static RESOLVER: AssetSpec = AssetSpec {
    name: "qsa_prompt_resolver.ptx",
    ptx: include_bytes!("qsa_prompt_resolver.ptx"),
    sha: [
        141, 62, 203, 174, 203, 242, 132, 69, 186, 100, 72, 91, 223, 243, 217, 26, 33, 216, 123, 133, 213, 147, 154, 1,
        82, 239, 47, 36, 20, 72, 14, 34,
    ],
    entries: RESOLVER_ENTRIES,
    unsealed: "Original verifier asset unsealed: qsa_prompt_resolver.ptx (KV streaming resolve)",
};
/// Original `attn_chunk_kernel<1>` + `attn_merge_kernel` (batched form).
pub(crate) static ATTENTION: AssetSpec = AssetSpec {
    name: "mtp_original_full_attention.ptx",
    ptx: include_bytes!("mtp_original_full_attention.ptx"),
    sha: [
        63, 178, 53, 202, 64, 93, 36, 195, 184, 208, 236, 70, 97, 29, 157, 100, 1, 3, 183, 26, 101, 133, 153, 35, 25,
        79, 2, 240, 107, 72, 47, 108,
    ],
    entries: ATTENTION_ENTRIES,
    unsealed: "Original verifier asset unsealed: mtp_original_full_attention.ptx (QSA decode attention)",
};
/// Original `native_qsa.cu` `gate` under `--use_fast_math`. NEW source; PTX compiled with nvcc 13.2.86 and sealed on
/// 2026-10-15.
pub(crate) static GATE: AssetSpec = AssetSpec {
    name: "original_verify_window_qsa_gate.ptx",
    ptx: include_bytes!("original_verify_window_qsa_gate.ptx"),
    sha: [
        16, 128, 124, 76, 98, 216, 191, 75, 231, 92, 251, 26, 80, 119, 252, 62, 0, 220, 143, 64, 234, 102, 155, 34,
        220, 255, 123, 120, 83, 171, 121, 73,
    ],
    entries: GATE_ENTRIES,
    unsealed: "Original verifier asset unsealed: original_verify_window_qsa_gate.ptx (QSA output gate, \
               native_qsa.cu --use_fast_math)",
};

/// The decode top-k on a thread-block cluster (`qsa_cluster.cu`, Strata `block_topk_cluster_kernel`; row 2.5 of
/// docs/upstream-port-plan.md): the same ids as `qsa_topk_ref`, 8 CTAs of 1,024 threads per query instead of one CTA of
/// 256. sm_90+ only, launched with `cuLaunchKernelEx`.
pub(crate) static CLUSTER: AssetSpec = AssetSpec {
    name: "qsa_cluster.ptx",
    ptx: crate::qsa_cluster::PTX,
    sha: crate::qsa_cluster::PIN.ptx_sha256,
    entries: CLUSTER_ENTRIES,
    unsealed: "Original verifier asset unsealed: qsa_cluster.ptx (decode QSA top-k on a thread-block cluster)",
};
const CLUSTER_ENTRIES: &[&str] = &["leleka_qsa_topk_cluster"];
/// The queries a cluster launch takes (upstream `CL_MAXQ`); a window has at most 8.
const CLUSTER_MAX_QUERIES: usize = 16;

macro_rules! refuse {
    ($why:literal) => {
        Error::InvalidDriverValue(concat!("Original verifier producer unavailable: qsa: ", $why))
    };
}

/// Process-wide Original configuration of the QSA branch, fixed before capture. `mode17()` is the selected
/// policy (native QSA and native RoPE on, canonical INT8 streamed KV); every other variant is refused.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct OriginalVerifyQsaPolicy {
    /// `native_qsa_enabled()`.
    pub native_qsa: bool,
    /// `native_rope_enabled()`.
    pub native_rope: bool,
    /// `st.kv_int8`.
    pub kv_int8: bool,
    /// `st.kv_q4`.
    pub kv_q4: bool,
    /// `st.kv_hybrid` (K8V4).
    pub kv_hybrid: bool,
    /// `st.kv_rot` (rotated K/V).
    pub kv_rot: bool,
    /// `st.without_key` (keyless).
    pub without_key: bool,
    /// `trace_h_` / `trace_q_h_` (keyless trace copies).
    pub trace: bool,
    /// `st.kv_mode == 1`: the pool is streamed (resident pages + host copy + device resolver).
    pub kv_streamed: bool,
    /// `STRATA_SCORES_MULTI` (default on): the multi-query block score kernel for at most 8 queries.
    pub scores_multi: bool,
    /// The decode top-k as a cluster of 8 CTAs per query (`qsa_cluster.cu`, sm_90+; upstream `STRATA_QSA_CLUSTER`): the
    /// same ids as
    /// `qsa_topk_ref`. Off in `mode17()` (the Original's launch list); the serve stack turns it on and
    /// `record_literal_window` turns it off again on a card below sm_90.
    pub cluster_topk: bool,
    /// The decode attention of upstream's `STRATA_ATTN_DAILY` (`sm120_attn_daily.cu`): bitwise the same partials and
    /// merge as the Original's chunk and merge kernels. Off in `mode17()`; `record_literal_window` resolves it from the
    /// card and `LELEKA_SM120_ATTN_DAILY`.
    pub attn_daily: bool,
    /// `LELEKA_SM120_FUSED_QSA_PRELUDE` (`fused_prelude.rs`): the K/V rows and the indexer rows
    /// (with the tail snapshot) of a layer as one launch each, bitwise the same cells. Off in `mode17()`;
    /// `record_literal_window` resolves it from the card, the environment and the seal of its two modules.
    pub fused_prelude: bool,
}

/// The resolved `rope_scaling()` constants of the window (`OriginalVerifyRope` without its tables).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct QsaRope {
    pub theta_scale: f32,
    pub freq_scale: f32,
    pub corr_low: f32,
    pub corr_high: f32,
    pub ext_factor: f32,
    pub mscale: f32,
}

/// The RoPE correction dimension range `[low, high]` of the scaling (`corr_low`, `corr_high` of `rope_scaling()`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RopeCorrectionRange {
    pub low: f32,
    pub high: f32,
}

/// The rows of `width` floats at device address `data` that one in-place RoPE rotates (and the RMS norm before it).
#[derive(Clone, Copy, Debug)]
pub(crate) struct RopeRows {
    pub data: u64,
    pub rows: usize,
    pub width: usize,
}

/// Fixed device addresses of one layer's streamed INT8 KV and index keys (what Original reads from `QsaState`):
/// `st.k_q/v_q/k_scale/v_scale`, `st.page_table`, `st.host`, `st.map` and `st.idx_pooled/idx_dead`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct OriginalVerifyQsaKvBinding {
    /// Resident pools `[k_q, v_q, k_scale, v_scale]`.
    pub resident: [u64; 4],
    /// `st.page_table`.
    pub table: u64,
    /// Host (pinned, device mapped) copy `[k_q, v_q, k_scale, v_scale]` = `st.host`.
    pub host: [u64; 4],
    /// `st.map`: `[table, slot_block, slot_stamp, slot_ref, ctl, miss_block, miss_slot]`.
    pub resolver: [u64; 7],
    /// `st.map.n_slots`: the resident pages of the streamed pool (`--kv-resident` / 4).
    pub slots: usize,
    /// `st.idx_pooled` and its byte length.
    pub pooled: u64,
    pub pooled_bytes: usize,
    /// `st.idx_dead` and its byte length.
    pub dead: u64,
    pub dead_bytes: usize,
}

/// The weights of one QSA layer that the window producers read directly.
pub struct OriginalVerifyQsaLayerWeights<'a, 'ctx> {
    /// `attn_q_norm.weight`, F32 `[head_dim]`.
    pub attn_q_norm: &'a DeviceBuffer<'ctx>,
    /// `attn_k_norm.weight`, F32 `[head_dim]`.
    pub attn_k_norm: &'a DeviceBuffer<'ctx>,
    /// `indexer.q_norm.weight`, F32 `[index_dim]`.
    pub index_q_norm: &'a DeviceBuffer<'ctx>,
    /// `indexer.k_proj.weight`, BF16 `[index_dim][n_embd]`.
    pub index_k_proj: &'a DeviceBuffer<'ctx>,
    /// `indexer.q_proj.weight`, BF16 `[index_heads * index_dim][n_embd]`.
    pub index_q_proj: &'a DeviceBuffer<'ctx>,
}
/// Device addresses of one layer's weights, after byte-exact admission.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct QsaWeightAddrs {
    pub q_norm: u64,
    pub k_norm: u64,
    pub index_q_norm: u64,
    pub index_k_proj: u64,
    pub index_q_proj: u64,
}
/// The 12 QSA layers' direct weight operands. The index key norm gamma and the index images live in
/// `OriginalVerifyQsaJournal`; the K/V and quantized projections are `proj`/mmvq operands.
pub struct OriginalVerifyQsaBinding<'a, 'ctx> {
    context: &'ctx Context<'ctx>,
    geometry: OriginalVerifyGeometry,
    layers: [OriginalVerifyQsaLayerWeights<'a, 'ctx>; 12],
}

/// Everything one window's QSA plans need: arena, geometry, policy and RoPE constants.
pub struct QsaWindow<'a> {
    arena: &'a dyn ArenaMap,
    g: OriginalVerifyGeometry,
    policy: OriginalVerifyQsaPolicy,
    rope: QsaRope,
}
/// One layer's operands (weights and fixed KV/index addresses).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct QsaLayerAddrs {
    pub weights: QsaWeightAddrs,
    pub kv: OriginalVerifyQsaKvBinding,
}

struct Span {
    tb: usize,
    n: usize,
}

#[cfg(test)]
#[path = "original_verify_window_qsa/tests.rs"]
mod tests;

#[path = "original_verify_window_qsa/assets.rs"]
mod assets;
#[allow(unused_imports)]
pub(crate) use assets::assets;
#[allow(unused_imports)]
pub(crate) use assets::cluster_assets;
#[allow(unused_imports)]
pub(crate) use assets::daily_assets;
#[allow(unused_imports)]
use assets::declared_i32;
#[allow(unused_imports)]
use assets::grid_u32;
#[allow(unused_imports)]
use assets::max_blocks;
#[allow(unused_imports)]
use assets::scratch_floats;
#[allow(unused_imports)]
pub(crate) use assets::shared_attributes;
#[path = "original_verify_window_qsa/fused_prelude.rs"]
pub(crate) mod fused_prelude;
#[path = "original_verify_window_qsa/qsa_window.rs"]
mod qsa_window;
