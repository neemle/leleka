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
//!   Original ABI, so `original_verify_window_qsa_gate.cu` carries it (PTX compiled with nvcc 13.2.86 and sealed on 2026-10-15).
//! * K/V append: `mtp_original_append` (Original `kv_append_q8_kernel`, step driven).
//! * scores / top-k / resolve / attention: `qsa_decode_scores` (Original
//!   `block_scores_multi_kernel`, the Original dispatch for 1..=8 queries), `qsa_topk_ref`,
//!   `leleka_qsa_resolve` + `leleka_qsa_miss_copy`, `leleka_qsa_decode_chunk` / `_merge`.
use super::kernels::{A, ArenaMap, AssetSpec, Launch};
use super::proj::{self, plan_bf16_gemv};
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
        253, 118, 230, 248, 69, 87, 215, 242, 166, 42, 197, 110, 22, 213, 228, 247, 136, 98, 231,
        86, 239, 152, 82, 176, 77, 89, 25, 153, 33, 58, 81, 25,
    ],
    entries: DECODE_POSTOPS_ENTRIES,
    unsealed: "Original verifier asset unsealed: qsa_decode_postops.ptx (QSA RMS norm / RoPE)",
};
/// `qsa_split_q`: the q half of `qfull` (the q/gate split copy).
pub(crate) static SPLIT: AssetSpec = AssetSpec {
    name: "qsa_prompt_postops.ptx",
    ptx: include_bytes!("qsa_prompt_postops.ptx"),
    sha: [
        72, 106, 115, 176, 107, 58, 52, 242, 152, 245, 126, 146, 194, 12, 200, 57, 77, 197, 157,
        123, 216, 75, 92, 204, 248, 218, 83, 170, 80, 129, 172, 159,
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
        141, 62, 203, 174, 203, 242, 132, 69, 186, 100, 72, 91, 223, 243, 217, 26, 33, 216, 123, 133, 213, 147, 154,
        1, 82, 239, 47, 36, 20, 72, 14, 34,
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
/// Original `native_qsa.cu` `gate` under `--use_fast_math`. NEW source; PTX compiled with nvcc 13.2.86 and sealed on 2026-10-15.
pub(crate) static GATE: AssetSpec = AssetSpec {
    name: "original_verify_window_qsa_gate.ptx",
    ptx: include_bytes!("original_verify_window_qsa_gate.ptx"),
    sha: [16, 128, 124, 76, 98, 216, 191, 75, 231, 92, 251, 26, 80, 119, 252, 62, 0, 220, 143, 64, 234, 102, 155, 34, 220, 255, 123, 120, 83, 171, 121, 73],
    entries: GATE_ENTRIES,
    unsealed: "Original verifier asset unsealed: original_verify_window_qsa_gate.ptx (QSA output gate, native_qsa.cu --use_fast_math)",
};

/// The decode top-k on a thread-block cluster (`qsa_cluster.cu`, Strata `block_topk_cluster_kernel`; row 2.5 of docs/upstream-port-plan.md): the
/// same ids as `qsa_topk_ref`, 8 CTAs of 1,024 threads per query instead of one CTA of 256. sm_90+ only, launched with `cuLaunchKernelEx`.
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

/// Every module a QSA producer may launch from; the lead preloads them before capture. The cluster module is not in this list: it is
/// loaded only when the policy asks for the cluster top-k (`cluster_assets`), since a card below sm_90 cannot load it.
pub(crate) fn assets() -> Vec<&'static AssetSpec> {
    vec![&proj::BF16, &DECODE_POSTOPS, &SPLIT, &KV_APPEND, &SELECT, &RESOLVER, &ATTENTION, &GATE]
}
/// The modules of the cluster top-k, when the policy uses it.
pub(crate) fn cluster_assets(policy: &OriginalVerifyQsaPolicy) -> Vec<&'static AssetSpec> {
    if policy.cluster_topk { vec![&CLUSTER] } else { Vec::new() }
}
/// The sm_120 decode attention module, when the policy uses it.
pub(crate) fn daily_assets(policy: &OriginalVerifyQsaPolicy) -> Vec<&'static AssetSpec> {
    if policy.attn_daily { vec![&super::sm120::ATTN_DAILY] } else { Vec::new() }
}

/// No QSA kernel needs more than the 48 KiB static shared memory (chunk kernel: 15.5 KiB, multi-query
/// scores: 16.5 KiB), so no `cuFuncSetAttribute(MAX_DYNAMIC_SHARED_SIZE)` is required; the cluster top-k holds the keys of
/// ceil(max_blocks / 8) blocks in dynamic shared memory next to ~19 KiB of static, past the 48 KiB limit, and opts in once here.
pub(crate) fn shared_attributes(policy: &OriginalVerifyQsaPolicy, g: &OriginalVerifyGeometry) -> Vec<(&'static AssetSpec, &'static str, usize)> {
    if policy.cluster_topk {
        vec![(&CLUSTER, CLUSTER_ENTRIES[0], crate::qsa_cluster::dynamic_smem(max_blocks(g)) as usize)]
    } else {
        Vec::new()
    }
}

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
    /// The decode top-k as a cluster of 8 CTAs per query (`qsa_cluster.cu`, sm_90+; upstream `STRATA_QSA_CLUSTER`): the same ids as
    /// `qsa_topk_ref`. Off in `mode17()` (the Original's launch list); the serve stack turns it on and `record_literal_window` turns it
    /// off again on a card below sm_90.
    pub cluster_topk: bool,
    /// The decode attention of upstream's `STRATA_ATTN_DAILY` (`sm120_attn_daily.cu`): bitwise the same partials and merge as the Original's chunk
    /// and merge kernels. Off in `mode17()`; `record_literal_window` resolves it from the card and `LELEKA_SM120_ATTN_DAILY`.
    pub attn_daily: bool,
}
impl OriginalVerifyQsaPolicy {
    pub const fn mode17() -> Self {
        Self {
            native_qsa: true,
            native_rope: true,
            kv_int8: true,
            kv_q4: false,
            kv_hybrid: false,
            kv_rot: false,
            without_key: false,
            trace: false,
            kv_streamed: true,
            scores_multi: true,
            cluster_topk: false,
            attn_daily: false,
        }
    }
    /// Refuse every variant that has no genuine sealed owner, with its reason.
    pub fn validate(&self) -> Result<()> {
        if !self.native_qsa {
            return Err(refuse!("native QSA is off (rms_norm_weighted / qsa_gate_apply_f32 have no sealed owner)"));
        }
        if !self.native_rope {
            return Err(refuse!("native RoPE is off (rope_neox_apply with the session cos/sin tables has no sealed owner)"));
        }
        if self.kv_q4 || self.kv_hybrid || self.kv_rot {
            return Err(refuse!("q4 / K8V4 / rotated KV has no sealed append, fwht or attention owner"));
        }
        if !self.kv_int8 {
            return Err(refuse!("the FP16 KV pool has no sealed append or attention owner"));
        }
        if self.without_key {
            return Err(refuse!("keyless QSA (keyless_route_query, V-only attention) has no sealed owner"));
        }
        if self.trace {
            return Err(refuse!("the keyless trace copies are not part of the selected window"));
        }
        if !self.kv_streamed {
            return Err(refuse!("only the streamed KV state (resident pool + host copy + resolver) is owned"));
        }
        Ok(())
    }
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
impl QsaRope {
    /// The Original default: identity scaling at `freq_base` 1e7 (`powf(1e7f, -2/64)`).
    pub fn new(theta_scale: f32, freq_scale: f32, corr_low: f32, corr_high: f32, ext_factor: f32, mscale: f32) -> Result<Self> {
        for v in [theta_scale, freq_scale, corr_low, corr_high, ext_factor, mscale] {
            if !v.is_finite() {
                return Err(Error::InvalidQwenShape);
            }
        }
        if theta_scale <= 0.0 || freq_scale <= 0.0 || ext_factor < 0.0 || mscale <= 0.0 {
            return Err(Error::InvalidQwenShape);
        }
        Ok(Self { theta_scale, freq_scale, corr_low, corr_high, ext_factor, mscale })
    }
    /// From the journal's resolved Original constants. Table variants have no sealed kernel here.
    pub fn from_rope(rope: &crate::OriginalVerifyRope<'_, '_>) -> Result<Self> {
        if rope.positions.is_some() {
            return Err(refuse!("an M-RoPE position table needs the mtab variant of native_rope (no sealed kernel)"));
        }
        if rope.angles.is_some() {
            return Err(refuse!("STRATA_ROPE_TABLE angles need native_rope apply<true> (no sealed kernel)"));
        }
        Self::new(rope.theta_scale, rope.freq_scale, rope.corr_low, rope.corr_high, rope.ext_factor, rope.magnitude)
    }
    /// The identity constants `(1, 0, 0, 0, 1)` the frozen RoPE PTX bakes.
    pub fn is_identity(&self) -> bool {
        self.freq_scale == 1.0 && self.corr_low == 0.0 && self.corr_high == 0.0 && self.ext_factor == 0.0 && self.mscale == 1.0
    }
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
impl OriginalVerifyQsaKvBinding {
    /// Read the fixed addresses of QSA layer `layer` from the retained journal (nothing is changed).
    pub(crate) fn from_journal(qsa: &crate::OriginalVerifyQsaJournal<'_, '_>, layer: usize) -> Result<Self> {
        let a = qsa.window_addresses(layer)?;
        Ok(Self {
            resident: a.resident,
            table: a.table,
            host: a.host,
            resolver: a.resolver,
            slots: a.slots,
            pooled: a.pooled,
            pooled_bytes: a.pooled_bytes,
            dead: a.dead,
            dead_bytes: a.dead_bytes,
        })
    }
    /// Byte-exact structural admission against the window geometry.
    pub fn validate(&self, g: &OriginalVerifyGeometry) -> Result<()> {
        let all = self.resident.iter().chain(&self.host).chain(&self.resolver).chain([&self.pooled, &self.dead]);
        if all.clone().any(|&a| a == 0 || a % 16 != 0) {
            return Err(Error::InvalidQwenShape);
        }
        if self.table != self.resolver[0] || self.slots < leleka_context::geometry::RESOLVE_BLOCK || self.slots > i32::MAX as usize / 4 {
            return Err(Error::InvalidQwenShape);
        }
        // pairwise distinct owners (the page table is the resolver's first word)
        let mut seen: Vec<u64> = all.copied().collect();
        seen.sort_unstable();
        if seen.windows(2).any(|w| w[0] == w[1]) {
            return Err(Error::OutputAliasesInput);
        }
        // The serving index image holds one pooled key row per completed block plus the partial one
        // (`pooled_rows() = max_cells / index_block + 1`); the scratch arrays use two more rows
        // (`max_blocks`) but they live in the arena, not in the index image.
        let pooled_need = (g.max_cells / g.index_block + 1) * g.index_dim * 4;
        if self.pooled_bytes < pooled_need || self.dead_bytes != g.index_dim * 4 {
            return Err(Error::ShapeMismatch { expected: pooled_need, actual: self.pooled_bytes });
        }
        Ok(())
    }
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
impl<'a, 'ctx> OriginalVerifyQsaBinding<'a, 'ctx> {
    pub fn new(
        context: &'ctx Context<'ctx>,
        geometry: OriginalVerifyGeometry,
        layers: [OriginalVerifyQsaLayerWeights<'a, 'ctx>; 12],
    ) -> Result<Self> {
        geometry.validate()?;
        let this = Self { context, geometry, layers };
        this.validate_context(context)?;
        Ok(this)
    }
    fn sizes(g: &OriginalVerifyGeometry) -> [usize; 5] {
        [g.head_dim * 4, g.head_dim * 4, g.index_dim * 4, g.index_dim * g.n * 2, g.index_heads * g.index_dim * g.n * 2]
    }
    /// Context equality, exact byte sizes and pairwise disjoint weights for all 12 layers.
    pub fn validate_context(&self, context: &Context<'_>) -> Result<()> {
        if !std::ptr::eq(context, self.context) {
            return Err(Error::ContextMismatch);
        }
        let sizes = Self::sizes(&self.geometry);
        let mut spans = Vec::with_capacity(60);
        for w in &self.layers {
            let bufs = [w.attn_q_norm, w.attn_k_norm, w.index_q_norm, w.index_k_proj, w.index_q_proj];
            for (b, bytes) in bufs.into_iter().zip(sizes) {
                admit(context, b, bytes)?;
                spans.push((handle(b)?, bytes));
            }
        }
        for (i, (a, an)) in spans.iter().enumerate() {
            if spans[i + 1..].iter().any(|(b, bn)| a.overlaps(*an, *b, *bn)) {
                return Err(Error::OutputAliasesInput);
            }
        }
        Ok(())
    }
    /// The admitted addresses of QSA layer `q` (0..12).
    pub fn addrs(&self, q: usize) -> Result<QsaWeightAddrs> {
        let w = self.layers.get(q).ok_or(Error::InvalidQwenShape)?;
        let s = Self::sizes(&self.geometry);
        Ok(QsaWeightAddrs {
            q_norm: admit(self.context, w.attn_q_norm, s[0])?,
            k_norm: admit(self.context, w.attn_k_norm, s[1])?,
            index_q_norm: admit(self.context, w.index_q_norm, s[2])?,
            index_k_proj: admit(self.context, w.index_k_proj, s[3])?,
            index_q_proj: admit(self.context, w.index_q_proj, s[4])?,
        })
    }
}

fn max_blocks(g: &OriginalVerifyGeometry) -> usize {
    g.max_cells / g.index_block + 2
}
fn scratch_floats(g: &OriginalVerifyGeometry) -> usize {
    g.selection.div_ceil(ATTN_CHUNK) * g.heads * (g.head_dim + 2) + 64
}
fn declared_i32(v: usize) -> Result<i32> {
    i32::try_from(v).map_err(|_| Error::InvalidSize)
}
fn grid_u32(v: usize) -> Result<u32> {
    u32::try_from(v).map_err(|_| Error::InvalidSize)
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

impl<'a> QsaWindow<'a> {
    pub fn new(
        arena: &'a dyn ArenaMap,
        geometry: OriginalVerifyGeometry,
        policy: OriginalVerifyQsaPolicy,
        rope: QsaRope,
    ) -> Result<Self> {
        policy.validate()?;
        geometry.validate()?;
        if geometry.index_block != PAGE_SIZE as usize || geometry.selection != 2051 {
            return Err(Error::InvalidQwenShape);
        }
        Ok(Self { arena, g: geometry, policy, rope })
    }
    fn span(&self, name: &str, offset: usize, bytes: usize) -> Result<u64> {
        self.arena.span(name, offset, bytes)
    }
    fn rows(&self, q: usize, rows: Rows, batched: Option<bool>) -> Result<Span> {
        if q >= 12 || rows.begin >= rows.end || rows.end > self.g.max_t {
            return Err(Error::InvalidQwenShape);
        }
        // the recorder passes `dec_batch && n > 1`; a batched launch of one row cannot exist
        if batched == Some(true) && rows.len() < 2 {
            return Err(Error::InvalidQwenShape);
        }
        Ok(Span { tb: rows.begin, n: rows.len() })
    }
    fn rms(&self, data: u64, gamma: u64, rows: usize, cols: usize) -> Result<Launch> {
        Launch::new(
            &DECODE_POSTOPS,
            "qsa_decode_rms",
            [grid_u32(rows)?, 1, 1],
            [256, 1, 1],
            0,
            vec![A::P(data), A::P(gamma), A::P(data), A::I32(declared_i32(cols)?), A::F32(EPS)],
        )
    }
    fn rope_with(&self, abi: RopeAbi, data: u64, rows: usize, width: usize, positions: u64) -> Result<Launch> {
        if positions % 4 != 0 || rows == 0 || rows > 65535 || (width != 128 && width != 256) {
            return Err(Error::InvalidQwenShape);
        }
        let r = &self.rope;
        let mut args = vec![
            A::P(data),
            A::P(data),
            A::I32(declared_i32(rows)?),
            A::I32(declared_i32(width)?),
            A::F32(r.theta_scale),
            A::P(positions),
        ];
        match abi {
            RopeAbi::Frozen if !r.is_identity() => {
                return Err(refuse!("scaled RoPE needs the regenerated qsa_decode_postops.ptx (ROPE-ARGS ABI 1)"));
            }
            RopeAbi::Frozen => {}
            RopeAbi::Extended => {
                args.extend([A::F32(r.freq_scale), A::F32(r.corr_low), A::F32(r.corr_high), A::F32(r.ext_factor), A::F32(r.mscale)])
            }
        }
        // native_rope_apply: dim3 grid((head_dim / 2 + 127) / 128, rows), 128 threads
        Launch::new(&DECODE_POSTOPS, "qsa_decode_rope", [grid_u32((width / 2).div_ceil(128))?, grid_u32(rows)?, 1], [128, 1, 1], 0, args)
    }
    fn rope(&self, data: u64, rows: usize, width: usize, positions: u64) -> Result<Launch> {
        self.rope_with(rope_abi()?, data, rows, width, positions)
    }
    /// `norm_rope` of verify.cpp: native RMS norm (in place) then native RoPE (in place).
    fn norm_rope(&self, data: u64, gamma: u64, rows: usize, cols: usize, positions: u64) -> Result<[Launch; 2]> {
        Ok([self.rms(data, gamma, rows, cols)?, self.rope(data, rows, cols, positions)?])
    }

    /// `qsa_index_k`: indexer k projection, `idx_raw[q][row] = mixed[row] * indexer.k_proj`.
    pub fn index_k(&self, q: usize, w: &QsaLayerAddrs, rows: Rows, batched: bool) -> Result<Vec<Launch>> {
        let s = self.rows(q, rows, Some(batched))?;
        let g = &self.g;
        let (n_in, id) = (g.n, g.index_dim);
        let gemv = |from: usize, count: usize| -> Result<Launch> {
            let x = self.span("mixed", from * n_in * 4, count * n_in * 4)?;
            let y = self.span("idx_raw_L", (q * g.max_t + from) * id * 4, count * id * 4)?;
            plan_bf16_gemv(x, n_in, w.weights.index_k_proj, y, id, n_in, id, count)
        };
        if batched {
            return Ok(vec![gemv(s.tb, s.n)?]);
        }
        (s.tb..s.tb + s.n).map(|t| gemv(t, 1)).collect()
    }

    /// `qsa_k_norm_rope`: K per-head RMS norm with `attn_k_norm.weight`, then RoPE with the K row positions.
    pub fn k_norm_rope(&self, q: usize, w: &QsaLayerAddrs, rows: Rows, batched: bool) -> Result<Vec<Launch>> {
        let s = self.rows(q, rows, Some(batched))?;
        let g = &self.g;
        let (nkv, hd) = (g.kv_heads, g.head_dim);
        let mut out = Vec::new();
        if batched {
            let data = self.span("kcur", s.tb * nkv * hd * 4, s.n * nkv * hd * 4)?;
            // pos_k = pos_ + MT * NH; rows [t][NKV]
            let pos = self.span("pos", (g.max_t * g.heads + s.tb * nkv) * 4, s.n * nkv * 4)?;
            out.extend(self.norm_rope(data, w.weights.k_norm, s.n * nkv, hd, pos)?);
        } else {
            for t in s.tb..s.tb + s.n {
                let data = self.span("kcur", t * nkv * hd * 4, nkv * hd * 4)?;
                let pos = self.span("pos", t * g.heads * 4, nkv * 4)?;
                out.extend(self.norm_rope(data, w.weights.k_norm, nkv, hd, pos)?);
            }
        }
        Ok(out)
    }

    /// `qsa_kv_append`: one `kv_append_q8_step` per row into the resident pool (if the page is resident)
    /// and the host copy.
    pub fn kv_append(&self, q: usize, w: &QsaLayerAddrs, rows: Rows) -> Result<Vec<Launch>> {
        let s = self.rows(q, rows, None)?;
        let g = &self.g;
        let (nkv, hd) = (g.kv_heads, g.head_dim);
        let kv = &w.kv;
        kv.validate(g)?;
        let mut out = Vec::with_capacity(s.n);
        for t in s.tb..s.tb + s.n {
            let step = self.span("step", t * 16, 16)?;
            let k = self.span("kcur", t * nkv * hd * 4, nkv * hd * 4)?;
            let v = self.span("vcur", t * nkv * hd * 4, nkv * hd * 4)?;
            out.push(Launch::new(
                &KV_APPEND,
                "mtp_original_append",
                [grid_u32(nkv)?, grid_u32(hd / 64)?, 2],
                [64, 1, 1],
                0,
                vec![
                    A::P(kv.resident[0]),
                    A::P(kv.resident[1]),
                    A::P(kv.resident[2]),
                    A::P(kv.resident[3]),
                    A::P(kv.table),
                    A::P(step),
                    A::P(k),
                    A::P(v),
                    A::I32(declared_i32(nkv)?),
                    A::I32(declared_i32(hd)?),
                    A::I32(PAGE_SIZE),
                    A::P(kv.host[0]),
                    A::P(kv.host[1]),
                    A::P(kv.host[2]),
                    A::P(kv.host[3]),
                ],
            )?);
        }
        Ok(out)
    }

    /// `qsa_q_path`: q/gate split, q RMS norm with `attn_q_norm.weight`, RoPE with the query positions.
    pub fn q_path(&self, q: usize, w: &QsaLayerAddrs, rows: Rows, batched: bool) -> Result<Vec<Launch>> {
        let s = self.rows(q, rows, Some(batched))?;
        let g = &self.g;
        let (nh, hd) = (g.heads, g.head_dim);
        let split = |from: usize, count: usize| -> Result<Launch> {
            let qfull = self.span("qfull", from * nh * 2 * hd * 4, count * nh * 2 * hd * 4)?;
            let qcur = self.span("qcur", from * nh * hd * 4, count * nh * hd * 4)?;
            // `cudaMemcpy2DAsync(qcur, HD*4, qfull, HD*2*4, HD*4, count*NH)` as the sealed word copy
            Launch::new(&SPLIT, "qsa_split_q", [grid_u32(count * nh)?, 1, 1], [256, 1, 1], 0, vec![A::P(qfull), A::P(qcur), A::I64(count as i64)])
        };
        let mut out = Vec::new();
        if batched {
            out.push(split(s.tb, s.n)?);
            let data = self.span("qcur", s.tb * nh * hd * 4, s.n * nh * hd * 4)?;
            let pos = self.span("pos", s.tb * nh * 4, s.n * nh * 4)?;
            out.extend(self.norm_rope(data, w.weights.q_norm, s.n * nh, hd, pos)?);
        } else {
            for t in s.tb..s.tb + s.n {
                out.push(split(t, 1)?);
                let data = self.span("qcur", t * nh * hd * 4, nh * hd * 4)?;
                let pos = self.span("pos", t * nh * 4, nh * 4)?;
                out.extend(self.norm_rope(data, w.weights.q_norm, nh, hd, pos)?);
            }
        }
        Ok(out)
    }

    /// `qsa_index_q_path`: indexer query projection, RMS norm with `indexer.q_norm.weight`, RoPE.
    pub fn index_q_path(&self, q: usize, w: &QsaLayerAddrs, rows: Rows, batched: bool) -> Result<Vec<Launch>> {
        let s = self.rows(q, rows, Some(batched))?;
        let g = &self.g;
        let (n_in, iq, id, nh) = (g.n, g.index_heads, g.index_dim, g.heads);
        let gemv = |from: usize, count: usize| -> Result<Launch> {
            let x = self.span("mixed", from * n_in * 4, count * n_in * 4)?;
            let y = self.span("qidx", from * iq * id * 4, count * iq * id * 4)?;
            plan_bf16_gemv(x, n_in, w.weights.index_q_proj, y, iq * id, n_in, iq * id, count)
        };
        let mut out = Vec::new();
        if batched {
            out.push(gemv(s.tb, s.n)?);
            let data = self.span("qidx", s.tb * iq * id * 4, s.n * iq * id * 4)?;
            // pos_i = pos_ + MT * (NH + NKV); rows [t][IQ]
            let pos = self.span("pos", (g.max_t * (nh + g.kv_heads) + s.tb * iq) * 4, s.n * iq * 4)?;
            out.extend(self.norm_rope(data, w.weights.index_q_norm, s.n * iq, id, pos)?);
        } else {
            for t in s.tb..s.tb + s.n {
                out.push(gemv(t, 1)?);
                let data = self.span("qidx", t * iq * id * 4, iq * id * 4)?;
                let pos = self.span("pos", t * nh * 4, iq * 4)?;
                out.extend(self.norm_rope(data, w.weights.index_q_norm, iq, id, pos)?);
            }
        }
        Ok(out)
    }

    /// `qsa_block_scores_topk`: `qsa_block_scores` then `qsa_block_topk` over the window group's queries.
    pub fn block_scores_topk(&self, q: usize, w: &QsaLayerAddrs, rows: Rows) -> Result<Vec<Launch>> {
        let s = self.rows(q, rows, None)?;
        let g = &self.g;
        w.kv.validate(g)?;
        let (mb, cap) = (max_blocks(g), g.selection);
        let qidx = self.span("qidx", s.tb * g.index_heads * g.index_dim * 4, s.n * g.index_heads * g.index_dim * 4)?;
        let steps = self.span("step", s.tb * 16, s.n * 16)?;
        let scores = self.span("scores", s.tb * mb * 4, s.n * mb * 4)?;
        let sel = self.span("sel", s.tb * cap * 4, s.n * cap * 4)?;
        let scored = if self.policy.scores_multi && s.n <= SCORE_MAX_QUERIES {
            // block_scores_multi_kernel<<<256, SCORE_WARPS * 32>>>
            Launch::new(
                &SELECT,
                "qsa_decode_scores",
                [256, 1, 1],
                [256, 1, 1],
                0,
                vec![A::P(w.kv.pooled), A::P(w.kv.dead), A::P(qidx), A::P(steps), A::I32(s.n as i32), A::I64(mb as i64), A::P(scores)],
            )?
        } else {
            // block_scores_kernel<<<(ceil(max_blocks / 8), nq), 256>>>
            Launch::new(
                &SELECT,
                SCORE_SINGLE,
                [grid_u32(mb.div_ceil(8))?, grid_u32(s.n)?, 1],
                [256, 1, 1],
                0,
                vec![A::P(w.kv.pooled), A::P(w.kv.dead), A::P(qidx), A::P(steps), A::I64(mb as i64), A::P(scores)],
            )?
        };
        // Original dispatches the register-resident top-k (`block_topk_reg_kernel`) while max_blocks <=
        // 1024 * 33; Original documents it as selecting the identical ids (same radix rule, ties to the
        // lowest index), and only `block_topk_kernel` is sealed, so that one is always launched.
        let topk = if self.policy.cluster_topk && s.n <= CLUSTER_MAX_QUERIES {
            // block_topk_cluster_kernel<<<(8, nq), 1024, ceil(max_blocks / 8) * 4>>> as a cluster of 8 CTAs: the same ids
            Launch::new(
                &CLUSTER,
                CLUSTER_ENTRIES[0],
                [crate::qsa_cluster::CLUSTER_CTAS, grid_u32(s.n)?, 1],
                [crate::qsa_cluster::BLOCK, 1, 1],
                crate::qsa_cluster::dynamic_smem(mb),
                vec![A::P(scores), A::P(steps), A::I64(mb as i64), A::I64(cap as i64), A::P(sel)],
            )?
            .clustered(crate::qsa_cluster::CLUSTER_CTAS)
        } else {
            Launch::new(
                &SELECT,
                "qsa_topk_ref",
                [grid_u32(s.n)?, 1, 1],
                [256, 1, 1],
                0,
                vec![A::P(scores), A::P(steps), A::I64(mb as i64), A::I64(cap as i64), A::P(sel)],
            )?
        };
        Ok(vec![scored, topk])
    }

    /// `qsa_kv_resolve`: the selections' blocks resident, device side (`kv_stream_resolve`).
    pub fn kv_resolve(&self, q: usize, w: &QsaLayerAddrs, rows: Rows) -> Result<Vec<Launch>> {
        let s = self.rows(q, rows, None)?;
        let g = &self.g;
        w.kv.validate(g)?;
        // each query selects whole 4-cell blocks plus a partial one; all of them must fit the miss arrays
        if s.n * (g.selection.div_ceil(PAGE_SIZE as usize) + 1) > w.kv.slots {
            return Err(refuse!("the window's selections can miss more blocks than the resolver has slots"));
        }
        let ids = self.span("sel", s.tb * g.selection * 4, s.n * g.selection * 4)?;
        let steps = self.span("step", s.tb * 16, s.n * 16)?;
        let r = &w.kv.resolver;
        let mut resolve: Vec<A> = r.iter().map(|&a| A::P(a)).collect();
        resolve.extend([A::P(ids), A::P(steps), A::I32(s.n as i32), A::I64(w.kv.slots as i64)]);
        let mut copy = vec![A::P(r[4]), A::P(r[5]), A::P(r[6])];
        copy.extend(w.kv.host.iter().chain(&w.kv.resident).map(|&a| A::P(a)));
        Ok(vec![
            Launch::new(&RESOLVER, "leleka_qsa_resolve", [1, 1, 1], [1024, 1, 1], 0, resolve)?,
            Launch::new(&RESOLVER, "leleka_qsa_miss_copy", [96, 1, 1], [128, 1, 1], 0, copy)?,
        ])
    }

    /// `qsa_decode_attention`: `qsa_decode_attn_batch` (chunk grid `[chunks, n_head_kv, n]`, merge grid `[n_head, n]`).
    pub fn decode_attention(&self, q: usize, w: &QsaLayerAddrs, rows: Rows) -> Result<Vec<Launch>> {
        let s = self.rows(q, rows, None)?;
        let g = &self.g;
        w.kv.validate(g)?;
        let (nh, nkv, hd, cap) = (g.heads, g.kv_heads, g.head_dim, g.selection);
        let chunks = cap.div_ceil(ATTN_CHUNK);
        let stride = scratch_floats(g);
        let qcur = self.span("qcur", s.tb * nh * hd * 4, s.n * nh * hd * 4)?;
        let ids = self.span("sel", s.tb * cap * 4, s.n * cap * 4)?;
        let steps = self.span("step", s.tb * 16, s.n * 16)?;
        let acc = self.span("attn_scratch", s.tb * stride * 4, s.n * stride * 4)?;
        let part_m = acc + (chunks * nh * hd * 4) as u64;
        let part_l = part_m + (chunks * nh * 4) as u64;
        let attn = self.span("attn", s.tb * nh * hd * 4, s.n * nh * hd * 4)?;
        // 1.0f / sqrtf(256.0f)
        let scale = 1.0f32 / (hd as f32).sqrt();
        let r = &w.kv.resident;
        let (chunk_asset, chunk_entry) = if self.policy.attn_daily {
            (&super::sm120::ATTN_DAILY, super::sm120::E_ATTN_CHUNK_DAILY)
        } else if super::chain::flags().qsa {
            (&super::chain::CHAIN, super::chain::E_QSA_CHUNK)
        } else {
            (&ATTENTION, "leleka_qsa_decode_chunk")
        };
        let chunk = Launch::new(
            chunk_asset,
            chunk_entry,
            [grid_u32(chunks)?, grid_u32(nkv)?, grid_u32(s.n)?],
            [256, 1, 1],
            0,
            vec![
                A::P(qcur),
                A::P(r[0]),
                A::P(r[1]),
                A::P(r[2]),
                A::P(r[3]),
                A::P(w.kv.table),
                A::P(ids),
                A::P(steps),
                A::I32(declared_i32(nkv)?),
                A::I32(PAGE_SIZE),
                A::F32(scale),
                A::P(acc),
                A::P(part_m),
                A::P(part_l),
                A::I32(declared_i32(chunks)?),
                A::I32(declared_i32(cap)?),
                A::I64(stride as i64),
            ],
        )?;
        let merge = if self.policy.attn_daily {
            Launch::new(
                &super::sm120::ATTN_DAILY,
                super::sm120::E_ATTN_MERGE_V2,
                [grid_u32(nh)?, grid_u32(s.n)?, 1],
                [256, 1, 1],
                0,
                vec![A::P(acc), A::P(part_m), A::P(part_l), A::I32(declared_i32(chunks)?), A::P(steps), A::P(attn), A::I64(stride as i64)],
            )?
        } else {
            Launch::new(
                &ATTENTION,
                "leleka_qsa_decode_merge",
                [grid_u32(nh)?, grid_u32(s.n)?, 1],
                [256, 1, 1],
                0,
                vec![A::P(acc), A::P(part_m), A::P(part_l), A::I32(declared_i32(chunks)?), A::P(attn), A::I64(stride as i64)],
            )?
        };
        Ok(vec![chunk, merge])
    }

    /// `qsa_gate`: `native_qsa_gate_apply(attn, qfull, attn32, heads, HD)`; batched = one launch over `n * NH` heads.
    pub fn gate(&self, q: usize, rows: Rows, batched: bool) -> Result<Vec<Launch>> {
        let s = self.rows(q, rows, Some(batched))?;
        let g = &self.g;
        let (nh, hd) = (g.heads, g.head_dim);
        let one = |from: usize, count: usize| -> Result<Launch> {
            let heads = count * nh;
            let attn = self.span("attn", from * nh * hd * 4, count * nh * hd * 4)?;
            let qfull = self.span("qfull", from * nh * 2 * hd * 4, count * nh * 2 * hd * 4)?;
            let out = self.span("attn32", from * nh * hd * 4, count * nh * hd * 4)?;
            Launch::new(
                &GATE,
                "verify_window_qsa_gate",
                [grid_u32((heads * hd).div_ceil(256))?, 1, 1],
                [256, 1, 1],
                0,
                vec![A::P(attn), A::P(qfull), A::P(out), A::I32(declared_i32(heads)?), A::I32(declared_i32(hd)?)],
            )
        };
        if batched {
            return Ok(vec![one(s.tb, s.n)?]);
        }
        (s.tb..s.tb + s.n).map(|t| one(t, 1)).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::super::kernels::{LayoutMap, test_geometry};
    use super::*;

    const BASE: u64 = 0x7000_0000_0000;
    const KV: OriginalVerifyQsaKvBinding = OriginalVerifyQsaKvBinding {
        resident: [0x1_0000_0000, 0x1_1000_0000, 0x1_2000_0000, 0x1_2100_0000],
        table: 0x1_3000_0000,
        host: [0x2_0000_0000, 0x2_1000_0000, 0x2_2000_0000, 0x2_2100_0000],
        resolver: [0x1_3000_0000, 0x1_3100_0000, 0x1_3200_0000, 0x1_3300_0000, 0x1_3400_0000, 0x1_3500_0000, 0x1_3600_0000],
        slots: 8192,
        pooled: 0x1_4000_0000,
        pooled_bytes: 1026 * 512,
        dead: 0x1_4100_0000,
        dead_bytes: 512,
    };
    const W: QsaWeightAddrs = QsaWeightAddrs {
        q_norm: 0x3_0000_0000,
        k_norm: 0x3_0001_0000,
        index_q_norm: 0x3_0002_0000,
        index_k_proj: 0x3_1000_0000,
        index_q_proj: 0x3_2000_0000,
    };
    fn layer() -> QsaLayerAddrs {
        QsaLayerAddrs { weights: W, kv: KV }
    }
    fn identity() -> QsaRope {
        QsaRope::new(0.7498942, 1.0, 0.0, 0.0, 0.0, 1.0).unwrap()
    }
    fn rows(begin: usize, end: usize) -> Rows {
        Rows { begin, end, group: if begin == 0 { 0 } else { 1 } }
    }
    fn setup() -> (LayoutMap, OriginalVerifyGeometry) {
        let g = test_geometry();
        (LayoutMap::new(BASE, g), g)
    }
    fn at(m: &LayoutMap, name: &str, offset: usize) -> u64 {
        BASE + m.layout.span(name).unwrap().offset as u64 + offset as u64
    }
    fn window(m: &LayoutMap, g: OriginalVerifyGeometry) -> QsaWindow<'_> {
        QsaWindow::new(m, g, OriginalVerifyQsaPolicy::mode17(), identity()).unwrap()
    }

    /// `.param` count the PTX declares for `entry`.
    fn declared_params(ptx: &[u8], entry: &str) -> usize {
        let text = String::from_utf8_lossy(ptx);
        let head = format!(".entry {entry}(");
        let at = text.find(&head).unwrap_or_else(|| panic!("{entry} not declared"));
        let rest = &text[at..];
        let end = rest.find("\n)\n").expect("entry parameter list end");
        rest[..end].matches(".param").count()
    }
    fn assert_abi(l: &Launch) {
        assert_eq!(declared_params(l.asset.ptx, l.entry), l.args.len(), "{}", l.label());
    }

    #[test]
    fn sealed_assets_are_pinned_and_export_every_named_entry() {
        for spec in assets() {
            spec.sealed().unwrap_or_else(|e| panic!("{}: {e:?}", spec.name));
            let text = String::from_utf8_lossy(spec.ptx);
            for e in spec.entries {
                assert!(text.contains(&format!(".entry {e}(")), "{} lacks {e}", spec.name);
            }
        }
    }

    #[test]
    fn the_new_gate_asset_is_sealed_with_a_matching_source() {
        // Sealed with nvcc 13.2.86 on 2026-10-15; structure and pin only (no numerical claim).
        GATE.assert_sealed_and_fail_closed();
        assert_eq!(GATE.ptx.iter().filter(|&&b| b == 0).count(), 1);
        let source = include_str!("original_verify_window_qsa_gate.cu");
        for e in GATE.entries {
            assert!(source.contains(&format!("extern \"C\" __global__ void {e}(")), "{e}");
        }
        // the body is the Original `gate`: second half of each [head][2][head_dim] row
        assert!(source.contains("q_full[head * 2 * head_dim + head_dim + channel]"));
        assert!(source.contains("1.0f / (1.0f + expf(-raw))"));
        assert!(include_str!("../../../docs/cuda-seal-plan-additions-window.json").contains("--use_fast_math"));
    }

    #[test]
    fn asset_set_has_distinct_names_and_the_bf16_projection_module() {
        let a = assets();
        let mut names: Vec<&str> = a.iter().map(|s| s.name).collect();
        names.sort_unstable();
        names.dedup();
        assert_eq!(names.len(), a.len());
        assert!(a.iter().any(|s| std::ptr::eq(*s, &proj::BF16)));
        let g = test_geometry();
        assert!(shared_attributes(&OriginalVerifyQsaPolicy::mode17(), &g).is_empty());
        assert!(cluster_assets(&OriginalVerifyQsaPolicy::mode17()).is_empty());
        // the cluster top-k: its module is loaded only on request and opts into the dynamic shared memory of its keys
        let p = OriginalVerifyQsaPolicy { cluster_topk: true, ..OriginalVerifyQsaPolicy::mode17() };
        assert!(cluster_assets(&p).iter().any(|s| std::ptr::eq(*s, &CLUSTER)));
        assert!(!a.iter().any(|s| std::ptr::eq(*s, &CLUSTER)), "the cluster module is not in the always-loaded list");
        let attributes = shared_attributes(&p, &g);
        assert_eq!(attributes.len(), 1);
        assert!(std::ptr::eq(attributes[0].0, &CLUSTER));
        assert_eq!((attributes[0].1, attributes[0].2), ("leleka_qsa_topk_cluster", max_blocks(&g).div_ceil(8) * 4));
        CLUSTER.assert_sealed_and_fail_closed();
    }

    #[test]
    fn the_cluster_policy_replaces_only_the_topk_launch_and_keeps_its_arguments() {
        let (m, g) = setup();
        let reference = window(&m, g).block_scores_topk(0, &layer(), rows(0, 3)).unwrap();
        let p = OriginalVerifyQsaPolicy { cluster_topk: true, ..OriginalVerifyQsaPolicy::mode17() };
        let w = QsaWindow::new(&m, g, p, identity()).unwrap();
        let l = w.block_scores_topk(0, &layer(), rows(0, 3)).unwrap();
        assert_eq!(l.len(), 2);
        assert_eq!(l[0], reference[0], "the scores launch is untouched");
        assert_eq!(l[1].entry, "leleka_qsa_topk_cluster");
        assert_eq!((l[1].grid, l[1].block, l[1].cluster), ([8, 3, 1], [1024, 1, 1], 8));
        assert_eq!(l[1].shared as usize, max_blocks(&g).div_ceil(8) * 4);
        assert_eq!(l[1].args, reference[1].args, "scores, steps, max_blocks, cap, ids as qsa_topk_ref");
        assert_eq!(reference[1].cluster, 0);
        assert_abi(&l[1]);
    }

    #[test]
    fn policy_refuses_every_variant_without_a_sealed_owner() {
        assert!(OriginalVerifyQsaPolicy::mode17().validate().is_ok());
        let base = OriginalVerifyQsaPolicy::mode17();
        let variants: [fn(&mut OriginalVerifyQsaPolicy); 8] = [
            |p| p.native_qsa = false,
            |p| p.native_rope = false,
            |p| p.kv_q4 = true,
            |p| p.kv_hybrid = true,
            |p| p.kv_rot = true,
            |p| p.without_key = true,
            |p| p.trace = true,
            |p| p.kv_streamed = false,
        ];
        let mut seen = std::collections::BTreeSet::new();
        for f in variants {
            let mut p = base;
            f(&mut p);
            match p.validate().unwrap_err() {
                Error::InvalidDriverValue(m) => {
                    assert!(m.starts_with("Original verifier producer unavailable: qsa: "), "{m}");
                    seen.insert(m);
                }
                e => panic!("{e:?}"),
            }
        }
        assert!(seen.len() >= 6, "reasons are specific: {seen:?}");
        let mut fp16 = base;
        fp16.kv_int8 = false;
        assert!(fp16.validate().is_err());
    }

    #[test]
    fn rope_constants_refuse_tables_and_non_finite_values() {
        assert!(QsaRope::new(f32::NAN, 1.0, 0.0, 0.0, 0.0, 1.0).is_err());
        assert!(QsaRope::new(0.7, 0.0, 0.0, 0.0, 0.0, 1.0).is_err());
        assert!(QsaRope::new(0.7, 1.0, 0.0, 0.0, -1.0, 1.0).is_err());
        assert!(identity().is_identity());
        assert!(!QsaRope::new(0.7, 0.5, 0.0, 0.0, 1.0, 1.1).unwrap().is_identity());
    }

    #[test]
    fn index_k_is_one_multi_gemv_when_batched_and_a_single_gemv_per_token_otherwise() {
        let (m, g) = setup();
        let w = window(&m, g);
        for n in 2..=8usize {
            let l = w.index_k(2, &layer(), rows(0, n), true).unwrap();
            assert_eq!(l.len(), 1);
            let nt = if n <= 4 { "ELi4EE" } else { "ELi8EE" };
            assert!(l[0].entry.contains("ILi256") && l[0].entry.contains(nt), "{}", l[0].entry);
            assert_eq!((l[0].grid, l[0].block), ([128, 1, 1], [256, 1, 1]));
            // x = mixed, ldx = 2560, w, y = idx_raw layer 2 row 0, ldy = 128, n_in = 2560, n_tok
            assert_eq!(
                l[0].args,
                vec![
                    A::P(at(&m, "mixed", 0)),
                    A::I64(2560),
                    A::P(W.index_k_proj),
                    A::P(at(&m, "idx_raw_L", 2 * 8 * 128 * 4)),
                    A::I64(128),
                    A::I32(2560),
                    A::I32(n as i32)
                ]
            );
            assert_abi(&l[0]);
        }
        // second group rows 3..5 of an 8 row bank: x at row 3, y at (layer 11 * 8 + 3) * 128 floats
        let l = w.index_k(11, &layer(), rows(3, 5), true).unwrap();
        assert_eq!(l[0].args[0], A::P(at(&m, "mixed", 3 * 2560 * 4)));
        assert_eq!(l[0].args[3], A::P(at(&m, "idx_raw_L", (11 * 8 + 3) * 128 * 4)));
        // per token
        let l = w.index_k(0, &layer(), rows(0, 3), false).unwrap();
        assert_eq!(l.len(), 3);
        for (t, launch) in l.iter().enumerate() {
            assert_eq!(launch.entry, "mtp_full_mmvf256");
            assert_eq!(
                launch.args,
                vec![A::P(at(&m, "mixed", t * 2560 * 4)), A::P(W.index_k_proj), A::P(at(&m, "idx_raw_L", t * 128 * 4)), A::I32(2560)]
            );
            assert_abi(launch);
        }
        // a lone row is never batched; layer and row bounds
        assert_eq!(w.index_k(0, &layer(), rows(0, 1), true).unwrap_err(), Error::InvalidQwenShape);
        assert_eq!(w.index_k(12, &layer(), rows(0, 2), true).unwrap_err(), Error::InvalidQwenShape);
        assert_eq!(w.index_k(0, &layer(), rows(0, 9), false).unwrap_err(), Error::InvalidQwenShape);
    }

    fn rope_param_count() -> usize {
        match rope_abi().unwrap() {
            RopeAbi::Frozen => 6,
            RopeAbi::Extended => 11,
        }
    }

    #[test]
    fn k_norm_rope_batched_is_one_norm_and_one_rope_over_n_times_two_head_rows() {
        let (m, g) = setup();
        let w = window(&m, g);
        for n in 2..=8usize {
            let l = w.k_norm_rope(1, &layer(), rows(0, n), true).unwrap();
            assert_eq!(l.len(), 2);
            let data = at(&m, "kcur", 0);
            assert_eq!((l[0].entry, l[0].grid, l[0].block), ("qsa_decode_rms", [2 * n as u32, 1, 1], [256, 1, 1]));
            assert_eq!(l[0].args, vec![A::P(data), A::P(W.k_norm), A::P(data), A::I32(256), A::F32(1e-6)]);
            assert_eq!((l[1].entry, l[1].grid, l[1].block), ("qsa_decode_rope", [1, 2 * n as u32, 1], [128, 1, 1]));
            // pos_k = pos + MT * NH = 8 * 24 ints
            assert_eq!(l[1].args[5], A::P(at(&m, "pos", 8 * 24 * 4)));
            assert_eq!(l[1].args[..5], [A::P(data), A::P(data), A::I32(2 * n as i32), A::I32(256), A::F32(0.7498942)]);
            assert_eq!(l[1].args.len(), rope_param_count());
            l.iter().for_each(assert_abi);
        }
        // second group: rows 5..8 start at token 5, 2 K rows per token
        let l = w.k_norm_rope(0, &layer(), rows(5, 8), true).unwrap();
        assert_eq!(l[0].args[0], A::P(at(&m, "kcur", 5 * 2 * 256 * 4)));
        assert_eq!(l[1].args[5], A::P(at(&m, "pos", (8 * 24 + 5 * 2) * 4)));
        assert_eq!(l[0].grid, [6, 1, 1]);
    }

    #[test]
    fn k_norm_rope_per_token_uses_the_pos_rows_of_the_query_layout() {
        let (m, g) = setup();
        let w = window(&m, g);
        let l = w.k_norm_rope(0, &layer(), rows(2, 4), false).unwrap();
        assert_eq!(l.len(), 4);
        // token 2 then 3: NKV rows each, positions pos_ + t * NH
        assert_eq!(l[0].args[0], A::P(at(&m, "kcur", 2 * 512 * 4)));
        assert_eq!(l[0].grid, [2, 1, 1]);
        assert_eq!(l[1].args[5], A::P(at(&m, "pos", 2 * 24 * 4)));
        assert_eq!(l[3].args[5], A::P(at(&m, "pos", 3 * 24 * 4)));
        assert_eq!(l[3].grid, [1, 2, 1]);
    }

    #[test]
    fn the_rope_entry_follows_the_declared_abi_and_refuses_scaling_on_frozen_ptx() {
        let (m, g) = setup();
        let scaled = QsaRope::new(0.7498942, 0.5, 1.0, 20.0, 1.0, 1.1).unwrap();
        let w = QsaWindow::new(&m, g, OriginalVerifyQsaPolicy::mode17(), scaled).unwrap();
        let frozen = w.rope_with(RopeAbi::Frozen, 0x1000, 4, 256, 0x2000).unwrap_err();
        assert!(matches!(frozen, Error::InvalidDriverValue(msg) if msg.contains("ROPE-ARGS ABI 1")));
        let ext = w.rope_with(RopeAbi::Extended, 0x1000, 4, 256, 0x2000).unwrap();
        assert_eq!(ext.args.len(), 11);
        assert_eq!(ext.args[6..], [A::F32(0.5), A::F32(1.0), A::F32(20.0), A::F32(1.0), A::F32(1.1)]);
        let id = window(&m, g);
        let fro = id.rope_with(RopeAbi::Frozen, 0x1000, 128, 128, 0x2000).unwrap();
        assert_eq!(fro.args.len(), 6);
        assert_eq!(fro.grid, [1, 128, 1]);
        assert_eq!(id.rope_with(RopeAbi::Extended, 0x1000, 4, 256, 0x2000).unwrap().args.len(), 11);
        // positions are 4-byte aligned, widths 128/256 only
        assert!(id.rope_with(RopeAbi::Frozen, 0x1000, 4, 256, 0x2002).is_err());
        assert!(id.rope_with(RopeAbi::Frozen, 0x1000, 4, 64, 0x2000).is_err());
    }

    #[test]
    fn kv_append_is_one_step_driven_launch_per_row_with_the_host_mirror() {
        let (m, g) = setup();
        let w = window(&m, g);
        let l = w.kv_append(4, &layer(), rows(1, 4)).unwrap();
        assert_eq!(l.len(), 3);
        for (i, launch) in l.iter().enumerate() {
            let t = 1 + i;
            assert_eq!((launch.entry, launch.grid, launch.block, launch.shared), ("mtp_original_append", [2, 4, 2], [64, 1, 1], 0));
            assert_eq!(
                launch.args,
                vec![
                    A::P(KV.resident[0]),
                    A::P(KV.resident[1]),
                    A::P(KV.resident[2]),
                    A::P(KV.resident[3]),
                    A::P(KV.table),
                    A::P(at(&m, "step", t * 16)),
                    A::P(at(&m, "kcur", t * 512 * 4)),
                    A::P(at(&m, "vcur", t * 512 * 4)),
                    A::I32(2),
                    A::I32(256),
                    A::I32(4),
                    A::P(KV.host[0]),
                    A::P(KV.host[1]),
                    A::P(KV.host[2]),
                    A::P(KV.host[3]),
                ]
            );
            assert_abi(launch);
        }
        // the binding is validated at capture: aliased owners and short index keys refuse
        let mut bad = layer();
        bad.kv.host[1] = bad.kv.resident[0];
        assert_eq!(w.kv_append(0, &bad, rows(0, 1)).unwrap_err(), Error::OutputAliasesInput);
        let mut short = layer();
        short.kv.pooled_bytes = 512;
        assert!(w.kv_append(0, &short, rows(0, 1)).is_err());
        // the serving image is exactly (max_cells / index_block + 1) rows: it must be admitted
        let mut serving = layer();
        serving.kv.pooled_bytes = (4096 / 4 + 1) * 512;
        assert!(w.kv_append(0, &serving, rows(0, 1)).is_ok());
        serving.kv.pooled_bytes -= 1;
        assert!(w.kv_append(0, &serving, rows(0, 1)).is_err());
        let mut unaligned = layer();
        unaligned.kv.table += 4;
        assert!(w.kv_append(0, &unaligned, rows(0, 1)).is_err());
    }

    #[test]
    fn q_path_batched_is_split_norm_rope_over_n_times_24_head_rows() {
        let (m, g) = setup();
        let w = window(&m, g);
        for n in 2..=8usize {
            let l = w.q_path(0, &layer(), rows(0, n), true).unwrap();
            assert_eq!(l.len(), 3);
            // cudaMemcpy2DAsync width HD*4 x n*NH rows, src pitch HD*2*4: T=n tokens of 24 heads
            assert_eq!((l[0].entry, l[0].grid, l[0].block), ("qsa_split_q", [24 * n as u32, 1, 1], [256, 1, 1]));
            assert_eq!(l[0].args, vec![A::P(at(&m, "qfull", 0)), A::P(at(&m, "qcur", 0)), A::I64(n as i64)]);
            assert_eq!(l[1].grid, [24 * n as u32, 1, 1]);
            assert_eq!(l[1].args[1], A::P(W.q_norm));
            assert_eq!(l[2].grid, [1, 24 * n as u32, 1]);
            // positions pos_ + tb * NH
            assert_eq!(l[2].args[5], A::P(at(&m, "pos", 0)));
            l.iter().for_each(assert_abi);
        }
        let l = w.q_path(0, &layer(), rows(4, 8), true).unwrap();
        assert_eq!(l[0].args[0], A::P(at(&m, "qfull", 4 * 24 * 512 * 4)));
        assert_eq!(l[0].args[1], A::P(at(&m, "qcur", 4 * 24 * 256 * 4)));
        assert_eq!(l[2].args[5], A::P(at(&m, "pos", 4 * 24 * 4)));
    }

    #[test]
    fn q_path_per_token_splits_and_rotates_each_token_in_order() {
        let (m, g) = setup();
        let w = window(&m, g);
        let l = w.q_path(7, &layer(), rows(0, 2), false).unwrap();
        assert_eq!(l.len(), 6);
        let names: Vec<&str> = l.iter().map(|x| x.entry).collect();
        assert_eq!(names, ["qsa_split_q", "qsa_decode_rms", "qsa_decode_rope", "qsa_split_q", "qsa_decode_rms", "qsa_decode_rope"]);
        assert_eq!(l[0].grid, [24, 1, 1]);
        assert_eq!(l[3].args, vec![A::P(at(&m, "qfull", 24 * 512 * 4)), A::P(at(&m, "qcur", 24 * 256 * 4)), A::I64(1)]);
        assert_eq!(l[5].args[5], A::P(at(&m, "pos", 24 * 4)));
        assert_eq!(l[4].grid, [24, 1, 1]);
    }

    #[test]
    fn index_q_path_projects_512_outputs_then_norms_and_rotates_index_rows() {
        let (m, g) = setup();
        let w = window(&m, g);
        for n in 2..=8usize {
            let l = w.index_q_path(3, &layer(), rows(0, n), true).unwrap();
            assert_eq!(l.len(), 3);
            assert_eq!(
                l[0].args,
                vec![
                    A::P(at(&m, "mixed", 0)),
                    A::I64(2560),
                    A::P(W.index_q_proj),
                    A::P(at(&m, "qidx", 0)),
                    A::I64(512),
                    A::I32(2560),
                    A::I32(n as i32)
                ]
            );
            assert_eq!(l[0].grid, [512, 1, 1]);
            assert_eq!((l[1].grid, l[1].args[1].clone(), l[1].args[3].clone()), ([4 * n as u32, 1, 1], A::P(W.index_q_norm), A::I32(128)));
            assert_eq!(l[2].grid, [1, 4 * n as u32, 1]);
            assert_eq!(l[2].args[3], A::I32(128));
            // pos_i = pos + MT * (NH + NKV)
            assert_eq!(l[2].args[5], A::P(at(&m, "pos", 8 * 26 * 4)));
            l.iter().for_each(assert_abi);
        }
        let l = w.index_q_path(0, &layer(), rows(6, 8), true).unwrap();
        assert_eq!(l[2].args[5], A::P(at(&m, "pos", (8 * 26 + 6 * 4) * 4)));
        // per token: single gemv (ldy == n_out), rows IQ, positions pos_ + t * NH
        let l = w.index_q_path(0, &layer(), rows(1, 3), false).unwrap();
        assert_eq!(l.len(), 6);
        assert_eq!(l[0].entry, "mtp_full_mmvf256");
        assert_eq!(l[0].args[2], A::P(at(&m, "qidx", 512 * 4)));
        assert_eq!(l[2].args[5], A::P(at(&m, "pos", 24 * 4)));
        assert_eq!(l[2].grid, [1, 4, 1]);
        assert_eq!(l[5].args[5], A::P(at(&m, "pos", 2 * 24 * 4)));
    }

    #[test]
    fn scores_use_the_multi_query_kernel_then_the_radix_topk() {
        let (m, g) = setup();
        let w = window(&m, g);
        // max_blocks = 4096 / 4 + 2 = 1026, cap = 2051
        for n in 1..=8usize {
            let l = w.block_scores_topk(5, &layer(), rows(0, n)).unwrap();
            assert_eq!(l.len(), 2);
            assert_eq!((l[0].entry, l[0].grid, l[0].block), ("qsa_decode_scores", [256, 1, 1], [256, 1, 1]));
            assert_eq!(
                l[0].args,
                vec![
                    A::P(KV.pooled),
                    A::P(KV.dead),
                    A::P(at(&m, "qidx", 0)),
                    A::P(at(&m, "step", 0)),
                    A::I32(n as i32),
                    A::I64(1026),
                    A::P(at(&m, "scores", 0))
                ]
            );
            assert_eq!((l[1].entry, l[1].grid, l[1].block), ("qsa_topk_ref", [n as u32, 1, 1], [256, 1, 1]));
            assert_eq!(
                l[1].args,
                vec![A::P(at(&m, "scores", 0)), A::P(at(&m, "step", 0)), A::I64(1026), A::I64(2051), A::P(at(&m, "sel", 0))]
            );
            l.iter().for_each(assert_abi);
        }
        // group B rows 4..7: q rows, steps (16 B), scores rows (1026 floats) and ids rows (2051 ints) offset by tb
        let l = w.block_scores_topk(5, &layer(), rows(4, 7)).unwrap();
        assert_eq!(l[0].args[2], A::P(at(&m, "qidx", 4 * 512 * 4)));
        assert_eq!(l[0].args[3], A::P(at(&m, "step", 4 * 16)));
        assert_eq!(l[0].args[6], A::P(at(&m, "scores", 4 * 1026 * 4)));
        assert_eq!(l[1].args[4], A::P(at(&m, "sel", 4 * 2051 * 4)));
        assert_eq!(l[1].grid, [3, 1, 1]);
    }

    #[test]
    fn the_single_query_score_kernel_is_used_without_the_multi_policy() {
        let (m, g) = setup();
        let mut p = OriginalVerifyQsaPolicy::mode17();
        p.scores_multi = false;
        let w = QsaWindow::new(&m, g, p, identity()).unwrap();
        let l = w.block_scores_topk(0, &layer(), rows(0, 3)).unwrap();
        assert_eq!(l[0].entry, SCORE_SINGLE);
        // grid (ceil(1026 / 8), nq)
        assert_eq!((l[0].grid, l[0].block), ([129, 3, 1], [256, 1, 1]));
        assert_eq!(l[0].args.len(), 6);
        assert_eq!(l[0].args[4], A::I64(1026));
        assert_abi(&l[0]);
    }

    #[test]
    fn production_context_geometry_scales_the_block_arrays() {
        let mut g = test_geometry();
        g.max_cells = 262144;
        let m = LayoutMap::new(BASE, g);
        let w = QsaWindow::new(&m, g, OriginalVerifyQsaPolicy::mode17(), identity()).unwrap();
        let mut kv = KV;
        kv.pooled_bytes = 65538 * 512;
        let l = QsaLayerAddrs { weights: W, kv };
        let launches = w.block_scores_topk(0, &l, rows(2, 4)).unwrap();
        assert_eq!(launches[0].args[5], A::I64(65538));
        assert_eq!(launches[0].args[6], A::P(at(&m, "scores", 2 * 65538 * 4)));
        assert_eq!(launches[1].args[2], A::I64(65538));
    }

    #[test]
    fn resolve_is_the_clock_kernel_then_the_96_block_miss_copy() {
        let (m, g) = setup();
        let w = window(&m, g);
        for n in 1..=8usize {
            let l = w.kv_resolve(9, &layer(), rows(0, n)).unwrap();
            assert_eq!(l.len(), 2);
            assert_eq!((l[0].entry, l[0].grid, l[0].block), ("leleka_qsa_resolve", [1, 1, 1], [1024, 1, 1]));
            let mut want: Vec<A> = KV.resolver.iter().map(|&a| A::P(a)).collect();
            want.extend([A::P(at(&m, "sel", 0)), A::P(at(&m, "step", 0)), A::I32(n as i32), A::I64(8192)]);
            assert_eq!(l[0].args, want);
            assert_eq!((l[1].entry, l[1].grid, l[1].block), ("leleka_qsa_miss_copy", [96, 1, 1], [128, 1, 1]));
            let mut copy = vec![A::P(KV.resolver[4]), A::P(KV.resolver[5]), A::P(KV.resolver[6])];
            copy.extend(KV.host.iter().chain(&KV.resident).map(|&a| A::P(a)));
            assert_eq!(l[1].args, copy);
            l.iter().for_each(assert_abi);
        }
        let l = w.kv_resolve(0, &layer(), rows(3, 6)).unwrap();
        assert_eq!(l[0].args[7], A::P(at(&m, "sel", 3 * 2051 * 4)));
        assert_eq!(l[0].args[8], A::P(at(&m, "step", 3 * 16)));
        assert_eq!(l[0].args[9], A::I32(3));
        assert_eq!(l[0].args[10], A::I64(8192));
    }

    #[test]
    fn resolve_launches_with_the_owners_resident_window_and_refuses_one_too_small() {
        let (m, g) = setup();
        let w = window(&m, g);
        // --kv-resident 20480: 5120 slots hold the selections of a whole 8-row window
        let mut l = layer();
        l.kv.slots = 5120;
        let launches = w.kv_resolve(0, &l, rows(0, 8)).unwrap();
        assert_eq!(launches[0].args[10], A::I64(5120));
        launches.iter().for_each(assert_abi);
        // fewer slots than the resolve block, or than one call can miss, is refused before any launch
        l.kv.slots = 1023;
        assert!(w.kv_resolve(0, &l, rows(0, 1)).is_err());
        l.kv.slots = 1024;
        assert!(w.kv_resolve(0, &l, rows(0, 1)).is_ok());
        assert!(w.kv_resolve(0, &l, rows(0, 2)).is_err());
    }

    #[test]
    fn attention_chunk_and_merge_grids_cover_33_chunks_per_query() {
        let (m, g) = setup();
        let w = window(&m, g);
        // ceil(2051 / 64) = 33 chunks; scratch floats = 33 * 24 * 258 + 64 = 204400
        let stride = 33 * 24 * 258 + 64;
        assert_eq!(stride, 204_400);
        for n in 1..=8usize {
            let l = w.decode_attention(2, &layer(), rows(0, n)).unwrap();
            assert_eq!(l.len(), 2);
            assert_eq!((l[0].entry, l[0].grid, l[0].block, l[0].shared), ("leleka_qsa_decode_chunk", [33, 2, n as u32], [256, 1, 1], 0));
            let acc = at(&m, "attn_scratch", 0);
            assert_eq!(
                l[0].args,
                vec![
                    A::P(at(&m, "qcur", 0)),
                    A::P(KV.resident[0]),
                    A::P(KV.resident[1]),
                    A::P(KV.resident[2]),
                    A::P(KV.resident[3]),
                    A::P(KV.table),
                    A::P(at(&m, "sel", 0)),
                    A::P(at(&m, "step", 0)),
                    A::I32(2),
                    A::I32(4),
                    A::F32(0.0625),
                    A::P(acc),
                    // part_m after n_chunks * n_head * HD floats, part_l after n_chunks * n_head more
                    A::P(acc + 33 * 24 * 256 * 4),
                    A::P(acc + (33 * 24 * 256 + 33 * 24) * 4),
                    A::I32(33),
                    A::I32(2051),
                    A::I64(stride as i64)
                ]
            );
            assert_eq!((l[1].entry, l[1].grid, l[1].block), ("leleka_qsa_decode_merge", [24, n as u32, 1], [256, 1, 1]));
            assert_eq!(
                l[1].args,
                vec![
                    A::P(acc),
                    A::P(acc + 33 * 24 * 256 * 4),
                    A::P(acc + (33 * 24 * 256 + 33 * 24) * 4),
                    A::I32(33),
                    A::P(at(&m, "attn", 0)),
                    A::I64(stride as i64)
                ]
            );
            l.iter().for_each(assert_abi);
        }
        let l = w.decode_attention(2, &layer(), rows(5, 8)).unwrap();
        assert_eq!(l[0].args[0], A::P(at(&m, "qcur", 5 * 24 * 256 * 4)));
        assert_eq!(l[0].args[11], A::P(at(&m, "attn_scratch", 5 * stride * 4)));
        assert_eq!(l[0].args[6], A::P(at(&m, "sel", 5 * 2051 * 4)));
        assert_eq!(l[1].args[4], A::P(at(&m, "attn", 5 * 24 * 256 * 4)));
        // the per-query scratch region holds acc + m + l
        assert!(((33 * 24 * 258) as usize) < stride);
    }

    #[test]
    fn gate_is_one_launch_over_n_times_24_heads_when_batched() {
        let (m, g) = setup();
        let w = window(&m, g);
        for n in 2..=8usize {
            let l = w.gate(1, rows(0, n), true).unwrap();
            assert_eq!(l.len(), 1);
            // ceil(n * 24 * 256 / 256) blocks of 256 threads
            assert_eq!((l[0].entry, l[0].grid, l[0].block), ("verify_window_qsa_gate", [24 * n as u32, 1, 1], [256, 1, 1]));
            assert_eq!(
                l[0].args,
                vec![A::P(at(&m, "attn", 0)), A::P(at(&m, "qfull", 0)), A::P(at(&m, "attn32", 0)), A::I32(24 * n as i32), A::I32(256)]
            );
        }
        let l = w.gate(1, rows(2, 5), false).unwrap();
        assert_eq!(l.len(), 3);
        assert_eq!(l[1].args[0], A::P(at(&m, "attn", 3 * 6144 * 4)));
        assert_eq!(l[1].args[1], A::P(at(&m, "qfull", 3 * 12288 * 4)));
        assert_eq!(l[1].args[2], A::P(at(&m, "attn32", 3 * 6144 * 4)));
        assert_eq!(l[1].args[3], A::I32(24));
        assert_eq!(l[1].grid, [24, 1, 1]);
    }

    #[test]
    fn a_corrupted_gate_pin_fails_closed_by_name_but_other_plans_are_unaffected() {
        assert!(GATE.sealed().is_ok());
        // loading goes through `AssetSpec::sealed`, which names the refused asset; exercised on synthetic copies
        // (a one-byte-corrupted body and a wrong digest) of the real gate PTX
        let bytes = GATE.derived(crate::sealed_ptx::test_support::one_byte_corrupted(GATE.ptx), GATE.sha);
        let digest = GATE.derived(GATE.ptx, [3; 32]);
        for bad in [bytes, digest] {
            let err = bad.sealed().unwrap_err();
            assert!(matches!(err, Error::InvalidDriverValue(m) if m.contains("original_verify_window_qsa_gate.ptx")));
            assert!(!bad.entries.is_empty() && bad.has_entry("verify_window_qsa_gate"));
        }
        let (m, g) = setup();
        let w = window(&m, g);
        assert!(w.kv_resolve(0, &layer(), rows(0, 2)).is_ok());
        assert!(w.gate(0, rows(0, 2), true).is_ok());
    }

    #[test]
    fn the_whole_layer_sequence_follows_verify_cpp_for_one_group() {
        // order of the producers' first launch across a batched QSA layer (projections excluded)
        let (m, g) = setup();
        let w = window(&m, g);
        let r = rows(0, 4);
        let a = layer();
        let mut seq: Vec<&str> = Vec::new();
        for l in [
            w.index_k(0, &a, r, true).unwrap(),
            w.k_norm_rope(0, &a, r, true).unwrap(),
            w.kv_append(0, &a, r).unwrap(),
            w.q_path(0, &a, r, true).unwrap(),
            w.index_q_path(0, &a, r, true).unwrap(),
            w.block_scores_topk(0, &a, r).unwrap(),
            w.kv_resolve(0, &a, r).unwrap(),
            w.decode_attention(0, &a, r).unwrap(),
            w.gate(0, r, true).unwrap(),
        ] {
            seq.extend(l.iter().map(|x| x.entry));
        }
        assert_eq!(seq.len(), 1 + 2 + 4 + 3 + 3 + 2 + 2 + 2 + 1);
        assert_eq!(seq[1], "qsa_decode_rms");
        assert_eq!(seq[seq.len() - 1], "verify_window_qsa_gate");
    }

    #[test]
    fn weight_sizes_are_the_original_tensor_shapes() {
        let g = test_geometry();
        assert_eq!(OriginalVerifyQsaBinding::sizes(&g), [1024, 1024, 512, 128 * 2560 * 2, 512 * 2560 * 2]);
        assert_eq!(max_blocks(&g), 1026);
        assert_eq!(scratch_floats(&g), 204_400);
        assert!(KV.validate(&g).is_ok());
    }

    #[test]
    fn construction_refuses_unsupported_geometry_and_policy() {
        let (m, g) = setup();
        let mut bad = g;
        bad.selection = 2048;
        assert!(QsaWindow::new(&m, bad, OriginalVerifyQsaPolicy::mode17(), identity()).is_err());
        let mut p = OriginalVerifyQsaPolicy::mode17();
        p.kv_q4 = true;
        assert!(QsaWindow::new(&m, g, p, identity()).is_err());
    }
}
