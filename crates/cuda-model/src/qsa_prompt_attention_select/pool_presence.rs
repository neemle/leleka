//! Methods of `PoolPresence`: `int8`, `fp16`, `hybrid_k8v4`, `q4`. `impl Shapes`.
//! Functions: `align_up`, `smem_bytes`, `smem2_bytes`, `pools_admitted` and 9 more.

use super::{
    CH, CH2, CStr, DEFAULT_SHARED_LIMIT, DeviceCaps, ENTRY_FP16, ENTRY_K8V4, ENTRY_V1_INT8, ENTRY_V2_INT8, G, HD,
    LaunchSlice, MAX_GRID_X, PoolPresence, PromptAttnKernel, QS, STEP_COUNT, SelectSwitches, SelectionArrays, Shapes,
    THREADS,
};

impl PoolPresence {
    pub const fn int8() -> Self {
        Self {
            k_pool: false,
            v_pool: false,
            k_q: true,
            v_q: true,
            k_scale: true,
            v_scale: true,
            k_q4: false,
            v_q4: false,
            page_table: true,
        }
    }
    pub const fn fp16() -> Self {
        Self {
            k_pool: true,
            v_pool: true,
            k_q: false,
            v_q: false,
            k_scale: false,
            v_scale: false,
            k_q4: false,
            v_q4: false,
            page_table: true,
        }
    }
    pub const fn hybrid_k8v4() -> Self {
        Self {
            k_pool: false,
            v_pool: false,
            k_q: true,
            v_q: false,
            k_scale: true,
            v_scale: false,
            k_q4: false,
            v_q4: true,
            page_table: true,
        }
    }
    pub const fn q4() -> Self {
        Self {
            k_pool: false,
            v_pool: false,
            k_q: false,
            v_q: false,
            k_scale: false,
            v_scale: false,
            k_q4: true,
            v_q4: true,
            page_table: true,
        }
    }
}
impl Shapes {
    /// The only geometry the kernels support (24 / 2 / 256).
    pub const QWEN: Self = Self { n_head: 24, n_head_kv: 2, head_dim: 256 };
}
impl SelectSwitches {
    /// Literal `getenv` reading: `STRATA_QSA_WARP` equal to "1" or "attn"; `STRATA_PROMPT_ATTN_V1` merely present.
    pub fn from_values(qsa_warp: Option<&str>, prompt_attn_v1: Option<&str>) -> Self {
        Self { qsa_warp_arm: matches!(qsa_warp, Some("1") | Some("attn")), prompt_attn_v1: prompt_attn_v1.is_some() }
    }
    pub fn from_environment() -> Self {
        Self::from_values(
            crate::settings::var("STRATA_QSA_WARP").ok().as_deref(),
            crate::settings::var("STRATA_PROMPT_ATTN_V1").ok().as_deref(),
        )
    }
}
impl PromptAttnKernel {
    pub const fn kv_mode(self) -> Option<u32> {
        match self {
            Self::Int8V2 => None,
            Self::Int8V1 => Some(1),
            Self::Fp16 => Some(0),
            Self::HybridK8V4 => Some(3),
        }
    }
    pub fn entry(self) -> &'static CStr {
        match self {
            Self::Int8V2 => ENTRY_V2_INT8,
            Self::Int8V1 => ENTRY_V1_INT8,
            Self::Fp16 => ENTRY_FP16,
            Self::HybridK8V4 => ENTRY_K8V4,
        }
    }
    /// Index of the entry in [`VARIANT_ENTRIES`]; `None` for the v2 kernel (its own module).
    pub fn variant_index(self) -> Option<usize> {
        match self {
            Self::Int8V2 => None,
            Self::Int8V1 => Some(1),
            Self::Fp16 => Some(2),
            Self::HybridK8V4 => Some(3),
        }
    }
    /// `sizeof(Smem<KV_MODE>)` / `sizeof(Smem2)` as the compiler lays them out.
    pub const fn smem_bytes(self) -> u32 {
        match self {
            Self::Int8V2 => smem2_bytes(),
            Self::Int8V1 => smem_bytes(1),
            Self::Fp16 => smem_bytes(0),
            Self::HybridK8V4 => smem_bytes(3),
        }
    }
}

pub(super) const fn align_up(value: usize, alignment: usize) -> usize {
    value.div_ceil(alignment) * alignment
}

/// `sizeof(Smem<KV_MODE>)`: members in declaration order with natural alignment; the struct's alignment is that of
/// `long long row[CH]` (8). Golden values (54288 / 37904 / 46096) were produced by compiling the struct from
/// `qsa_prompt_attention_variants.cu` with clang (crates/cuda-driver/oracle).
pub const fn smem_bytes(kv_mode: u32) -> u32 {
    let k_elem = if kv_mode == 0 { 2 } else { 1 };
    let v_elem = if kv_mode == 1 { 1 } else { 2 };
    let k_row = if kv_mode == 0 { HD + 8 } else { HD + 16 };
    let v_row = if kv_mode == 1 { HD + 16 } else { HD + 8 };
    let mut at = 0usize;
    at += 16 * QS * 2; // __half qh[16][QS]
    at += 16 * QS * 2; // __half ql[16][QS]
    at = align_up(at, k_elem) + CH * k_row * k_elem; // k[CH][KROW]
    at = align_up(at, v_elem) + CH * v_row * v_elem; // v[CH][VROW]
    at = align_up(at, 4) + CH * 4 * 4; // float ks[CH][4]
    at += CH * 4 * 4; // float vs[CH][4]
    at += 16 * (CH + 1) * 4; // float s[16][CH + 1]
    at += (THREADS as usize / 32) * 4; // float qmax[THREADS / 32]
    at += 16 * 4; // alpha
    at += 16 * 4; // lsum
    at += 16 * 4; // mrow
    at = align_up(at, 8) + CH * 8; // long long row[CH]
    align_up(at, 8) as u32
}

/// `sizeof(Smem2)`: kv[2][4][2][CH2][64] i8, sc[2][4][2][CH2] f32, part[4][16][CH2+1], p[16][CH2+1], qmax[4],
/// alpha[16], lsum[16], mrow[16]. This equals the 45584 the sibling module already hard-codes.
pub const fn smem2_bytes() -> u32 {
    let kv = 2 * 4 * 2 * CH2 * 64;
    let sc = 2 * 4 * 2 * CH2 * 4;
    let part = 4 * 16 * (CH2 + 1) * 4;
    let p = 16 * (CH2 + 1) * 4;
    let rest = 4 * 4 + 16 * 4 * 3;
    (kv + sc + part + p + rest) as u32
}

/// The Q4 K pool, a head dimension or head ratio other than the Qwen one, an empty selection and a missing page table
/// are refused before any kernel is chosen.
fn pools_admitted(pools: &PoolPresence, shapes: &Shapes, cap: i64, has_ids_and_steps: bool) -> bool {
    !(pools.k_q4
        || shapes.head_dim != HD
        || shapes.n_head != G * shapes.n_head_kv
        || cap <= 0
        || !has_ids_and_steps
        || !pools.page_table)
}

/// The kernel family of the pools present (`None`: a pool or scale it needs is missing); Turing and the debug arm take
/// v1.
fn kernel_for_pools(pools: &PoolPresence, switches: &SelectSwitches, turing: bool) -> Option<PromptAttnKernel> {
    if pools.k_q && pools.v_q4 {
        return pools.k_scale.then_some(PromptAttnKernel::HybridK8V4);
    }
    if pools.k_q {
        return int8_kernel(pools, switches, turing);
    }
    (pools.k_pool && pools.v_pool).then_some(PromptAttnKernel::Fp16)
}

/// The INT8 kernel when the V pool and both scales are present; Turing and the debug arm take v1.
fn int8_kernel(pools: &PoolPresence, switches: &SelectSwitches, turing: bool) -> Option<PromptAttnKernel> {
    if !pools.v_q || !pools.k_scale || !pools.v_scale {
        return None;
    }
    Some(if switches.prompt_attn_v1 || turing { PromptAttnKernel::Int8V1 } else { PromptAttnKernel::Int8V2 })
}

/// Literal port of `qsa_prompt_attn_batch`'s decision tree for CUDA. `cap` is the selection stride
/// (`ids [n_q, cap]`), `has_ids_and_steps` the null test of the two selection arrays.
pub fn select(
    pools: PoolPresence,
    shapes: Shapes,
    selection: SelectionArrays,
    device: DeviceCaps,
    switches: SelectSwitches,
) -> Option<PromptAttnKernel> {
    let SelectionArrays { cap, has_ids_and_steps } = selection;
    let cc = if switches.qsa_warp_arm { 75 } else { 10 * device.cc_major + device.cc_minor };
    if cc < 75 {
        return None;
    }
    if !pools_admitted(&pools, &shapes, cap, has_ids_and_steps) {
        return None;
    }
    let kernel = kernel_for_pools(&pools, &switches, cc < 80)?;
    // cudaFuncSetAttribute(MaxDynamicSharedMemorySize) refused -> the Original returns false
    if kernel.smem_bytes() > DEFAULT_SHARED_LIMIT && kernel.smem_bytes() > device.max_shared_optin {
        return None;
    }
    Some(kernel)
}

/// The Original refuses the AMD matrix-core arm on CUDA.
pub const fn hip_wmma_usable() -> bool {
    false
}

/// `scale_log2 = 1.4426950408889634f / sqrtf((float) HD)`: log2(e) in binary32 over 16.
pub fn scale_log2() -> f32 {
    1.442_695_040_888_963_4_f32 / (HD as f32).sqrt()
}
/// `for (q0 = 0; q0 < n_q; q0 += 65535) launch(nb = min(65535, n_q - q0))`.
pub fn launch_slices(kernel: PromptAttnKernel, n_q: usize, n_head_kv: usize) -> Vec<LaunchSlice> {
    let mut slices = Vec::new();
    let mut q0 = 0;
    while q0 < n_q {
        let nb = (n_q - q0).min(MAX_GRID_X);
        slices.push(LaunchSlice {
            q0,
            blocks_x: nb as u32,
            blocks_y: n_head_kv as u32,
            threads: THREADS,
            dynamic_shared: kernel.smem_bytes(),
        });
        q0 += MAX_GRID_X;
    }
    slices
}

/// Element offsets of slice `q0` into the per-query arrays (`q + q0 * n_head * HD`, `ids + q0 * cap`,
/// `steps + q0 * kStepCount`, `attn + q0 * n_head * HD`).
pub fn slice_offsets(q0: usize, n_head: usize, cap: usize) -> (usize, usize, usize, usize) {
    (q0 * n_head * HD, q0 * cap, q0 * STEP_COUNT, q0 * n_head * HD)
}

/// Byte offset of cell `cell`'s row in a pool: `((page_table[cell / page_size] * n_kv_heads + kvh) * page_size
/// + cell % page_size)` rows of `HD` elements (the kernels' `r`). `None` when the page is not resident (< 0): the
/// v1/f16 kernels do not test this, the wmma kernel does; the host model reports it.
pub fn pool_row(page_table: &[i32], cell: usize, page_size: usize, n_kv_heads: usize, kvh: usize) -> Option<i64> {
    let page = i64::from(*page_table.get(cell / page_size)?);
    if page < 0 {
        return None;
    }
    Some((page * n_kv_heads as i64 + kvh as i64) * page_size as i64 + (cell % page_size) as i64)
}

// ------------------------------------------------------------------ CPU specification

/// FP64 specification of one (query, kv head) block: the 12 query heads of the KV head attend over the selected
/// cells. `q` is `[12][256]` (already one KV head's slice), `k`/`v` are `[cells][256]`, `scale` the logit scale
/// (`1/16`). Returns `[12][256]`. A zero-cell selection yields zeros (`l > 0 ? 1/l : 0` in the kernel).
pub fn reference_attention_f64(q: &[f32], k: &[Vec<f32>], v: &[Vec<f32>], scale: f64) -> Vec<f32> {
    assert_eq!(q.len(), G * HD);
    assert_eq!(k.len(), v.len());
    let mut out = vec![0f32; G * HD];
    if k.is_empty() {
        return out;
    }
    for h in 0..G {
        let logits: Vec<f64> = k
            .iter()
            .map(|row| (0..HD).map(|d| f64::from(q[h * HD + d]) * f64::from(row[d])).sum::<f64>() * scale)
            .collect();
        let m = logits.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let weights: Vec<f64> = logits.iter().map(|x| (x - m).exp()).collect();
        let l: f64 = weights.iter().sum();
        for d in 0..HD {
            let acc: f64 = weights.iter().zip(v).map(|(w, row)| w * f64::from(row[d])).sum();
            out[h * HD + d] = (acc / l) as f32;
        }
    }
    out
}
