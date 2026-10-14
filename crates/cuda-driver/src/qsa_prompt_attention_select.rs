//! Pure, platform-independent half of the Original QSA prompt-attention variants: the kernel selection logic of
//! `qsa_prompt_attn_batch` (qsa_prompt_attn.cu, "bool qsa_prompt_attn_batch"), the dynamic-shared-memory sizes of
//! its `Smem` structs, the launch geometry and the closed entry-name table. Nothing here touches CUDA, so it is
//! unit-tested on any host. The CUDA source is `qsa_prompt_attention_variants.cu` (v1 template kernel, modes 0/1/3)
//! plus `qsa_prompt_attention.cu` (v2 INT8); the driver half is `qsa_prompt_attention_variants`.
//!
//! What the Original selects (CUDA build; `qsa_prompt_attn_batch` in the order it tests):
//!   * `n_q <= 0` -> success with nothing launched (not modelled: callers pass `t >= 1`);
//!   * the device's compute capability is read with its minor (`10 * major + minor`; STRATA_QSA_WARP=1|attn forces
//!     75); `cc < 75` -> `false`, the caller runs the decode kernel (`qsa_decode_attn_batch`);
//!   * Q4_0 K pool, `head_dim != 256`, `n_head != 12 * n_head_kv`, `cap <= 0`, null ids / steps / page table
//!     -> `false`;
//!   * INT8 K with a q4_0 V pool (hybrid K8V4) -> mode 3 (needs `k_scale`);
//!   * INT8 K (needs `v_q`, `k_scale`, `v_scale`) -> `STRATA_PROMPT_ATTN_V1` set or `cc < 80` (Turing has no
//!     cp.async) -> v1 INT8 kernel (mode 1), otherwise the v2 cp.async kernel;
//!   * otherwise FP16 pools (needs `k_pool`, `v_pool`) -> mode 0.
//! A launch also needs the dynamic shared memory opt-in (`cudaFuncSetAttribute`) to succeed; a failure returns
//! `false` (the decode kernel runs). Here that is `smem_bytes(kernel) <= DeviceCaps::max_shared_optin`.
//!
//! `prompt_attn_wmma_kernel` (RDNA4 `v_wmma_f32_16x16x16_f16`) is compiled only under `__HIPCC__`; it has no CUDA
//! counterpart and is deliberately not ported (`hip_wmma_usable` is the Original's AMD-only gate).
//!
//! The mathematical specification used by the tests is `reference_attention_f64`: softmax(q . k * scale) . v over
//! the selected cells, which is what the tensor-core kernels approximate "at FP32 level, not bitwise"
//! (qsa_prompt_attn.hpp).

use std::ffi::CStr;

pub const HD: usize = 256;
pub const G: usize = 12;
pub const THREADS: u32 = 128;
/// Cells per chunk of the v1 kernel (`D1_CH`) and of the v2 kernel (`CH2`).
pub const CH: usize = 32;
pub const CH2: usize = 32;
/// q row stride in halves (`QS = HD + 8`).
pub const QS: usize = HD + 8;
pub const KV_Q8_GROUP: usize = 64;
pub const QK4_0: usize = 32;
pub const BLOCK_Q4_0_BYTES: usize = 18;
/// Most blocks of one launch (`gridDim.y`-independent split of `n_q`): the Original loops in 65535-query slices.
pub const MAX_GRID_X: usize = 65535;
/// `kStepCount` / `kStepWidth` (qsa.hpp StepField).
pub const STEP_COUNT: usize = 4;
pub const STEP_WIDTH: usize = 3;
/// Default dynamic shared memory a block may use without the opt-in.
pub const DEFAULT_SHARED_LIMIT: u32 = 48 * 1024;

pub const ENTRY_V2_INT8: &CStr = c"leleka_qsa_prompt_attn";
pub const ENTRY_V1_INT8: &CStr = c"leleka_qsa_prompt_attn_v1_i8";
pub const ENTRY_FP16: &CStr = c"leleka_qsa_prompt_attn_f16";
pub const ENTRY_K8V4: &CStr = c"leleka_qsa_prompt_attn_k8v4";
/// Module entries of `qsa_prompt_attention_variants.ptx`, in load order (index = launch index).
pub const VARIANT_ENTRIES: [&CStr; 5] = [
    c"leleka_qsa_prompt_guard",
    ENTRY_V1_INT8,
    ENTRY_FP16,
    ENTRY_K8V4,
    c"leleka_qsa_prompt_output_guard",
];

/// Which pools the caller holds (`QsaAttnPools` null-ness), nothing else.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PoolPresence {
    pub k_pool: bool,
    pub v_pool: bool,
    pub k_q: bool,
    pub v_q: bool,
    pub k_scale: bool,
    pub v_scale: bool,
    pub k_q4: bool,
    pub v_q4: bool,
    pub page_table: bool,
}
impl PoolPresence {
    pub const fn int8() -> Self {
        Self { k_pool: false, v_pool: false, k_q: true, v_q: true, k_scale: true, v_scale: true, k_q4: false, v_q4: false, page_table: true }
    }
    pub const fn fp16() -> Self {
        Self { k_pool: true, v_pool: true, k_q: false, v_q: false, k_scale: false, v_scale: false, k_q4: false, v_q4: false, page_table: true }
    }
    pub const fn hybrid_k8v4() -> Self {
        Self { k_pool: false, v_pool: false, k_q: true, v_q: false, k_scale: true, v_scale: false, k_q4: false, v_q4: true, page_table: true }
    }
    pub const fn q4() -> Self {
        Self { k_pool: false, v_pool: false, k_q: false, v_q: false, k_scale: false, v_scale: false, k_q4: true, v_q4: true, page_table: true }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Shapes {
    pub n_head: usize,
    pub n_head_kv: usize,
    pub head_dim: usize,
}
impl Shapes {
    /// The only geometry the kernels support (24 / 2 / 256).
    pub const QWEN: Self = Self { n_head: 24, n_head_kv: 2, head_dim: 256 };
}

/// The current device: compute capability with its minor and the opt-in shared-memory limit
/// (`cudaDevAttrMaxSharedMemoryPerBlockOptin`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DeviceCaps {
    pub cc_major: u32,
    pub cc_minor: u32,
    pub max_shared_optin: u32,
}

/// The two environment switches `qsa_prompt_attn_batch` reads, as explicit values (the library never reads the
/// environment itself): `STRATA_QSA_WARP=1|attn` and `STRATA_PROMPT_ATTN_V1` (any value).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SelectSwitches {
    pub qsa_warp_arm: bool,
    pub prompt_attn_v1: bool,
}
impl SelectSwitches {
    /// Literal `getenv` reading: `STRATA_QSA_WARP` equal to "1" or "attn"; `STRATA_PROMPT_ATTN_V1` merely present.
    pub fn from_values(qsa_warp: Option<&str>, prompt_attn_v1: Option<&str>) -> Self {
        Self {
            qsa_warp_arm: matches!(qsa_warp, Some("1") | Some("attn")),
            prompt_attn_v1: prompt_attn_v1.is_some(),
        }
    }
    pub fn from_environment() -> Self {
        Self::from_values(
            std::env::var("STRATA_QSA_WARP").ok().as_deref(),
            std::env::var("STRATA_PROMPT_ATTN_V1").ok().as_deref(),
        )
    }
}

/// The Original's selected kernel. `None` from [`select`] means "not applicable here": the caller runs
/// `qsa_decode_attn_batch` (32 queries at a time).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PromptAttnKernel {
    /// `prompt_attn_i8_kernel` (v2, cp.async double buffer); the only kernel of `qsa_prompt_attention.cu`.
    Int8V2,
    /// `prompt_attn_kernel<1>`.
    Int8V1,
    /// `prompt_attn_kernel<0>`.
    Fp16,
    /// `prompt_attn_kernel<3>`: INT8 K, q4_0 V dequantized to fp16 at gather.
    HybridK8V4,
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

const fn align_up(value: usize, alignment: usize) -> usize {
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

/// Literal port of `qsa_prompt_attn_batch`'s decision tree for CUDA. `cap` is the selection stride
/// (`ids [n_q, cap]`), `have_ids_and_steps` the null test of the two selection arrays.
pub fn select(
    pools: PoolPresence,
    shapes: Shapes,
    cap: i64,
    have_ids_and_steps: bool,
    device: DeviceCaps,
    switches: SelectSwitches,
) -> Option<PromptAttnKernel> {
    let cc = if switches.qsa_warp_arm { 75 } else { 10 * device.cc_major + device.cc_minor };
    if cc < 75 {
        return None;
    }
    let turing = cc < 80;
    if pools.k_q4
        || shapes.head_dim != HD
        || shapes.n_head != G * shapes.n_head_kv
        || cap <= 0
        || !have_ids_and_steps
        || !pools.page_table
    {
        return None;
    }
    let kernel = if pools.k_q && pools.v_q4 {
        if !pools.k_scale {
            return None;
        }
        PromptAttnKernel::HybridK8V4
    } else if pools.k_q {
        if !pools.v_q || !pools.k_scale || !pools.v_scale {
            return None;
        }
        if switches.prompt_attn_v1 || turing { PromptAttnKernel::Int8V1 } else { PromptAttnKernel::Int8V2 }
    } else {
        if !pools.k_pool || !pools.v_pool {
            return None;
        }
        PromptAttnKernel::Fp16
    };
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

/// One kernel launch of the 65535-query slicing loop.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LaunchSlice {
    /// First query of the slice.
    pub q0: usize,
    /// Blocks along x (queries in the slice).
    pub blocks_x: u32,
    /// Blocks along y (`n_head_kv`).
    pub blocks_y: u32,
    pub threads: u32,
    pub dynamic_shared: u32,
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
            .map(|row| {
                (0..HD).map(|d| f64::from(q[h * HD + d]) * f64::from(row[d])).sum::<f64>() * scale
            })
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

/// The q pre-scale the kernels apply before the hi/lo FP16 split (exact, power of two): returns `(qe, qup,
/// qdown)` where `qm < 2^qe`, `qup = 2^(14-qe)`, `qdown = scale_log2 * 2^(qe-14)`; an all-zero q gives `qe = 0`.
pub fn q_prescale(qm: f32, scale_log2: f32) -> (i32, f32, f32) {
    let mut qe = 0i32;
    if qm > 0.0 {
        // frexpf: qm = m * 2^qe with m in [0.5, 1)
        let bits = qm.to_bits();
        let exp = ((bits >> 23) & 0xff) as i32;
        if exp == 0 {
            // subnormal: normalise through f64
            let mut e = 0i32;
            let mut x = f64::from(qm);
            while x < 0.5 {
                x *= 2.0;
                e -= 1;
            }
            qe = e;
        } else {
            qe = exp - 126;
        }
    }
    let qup = pow2f(14 - qe);
    let qdown = scale_log2 * pow2f(qe - 14);
    (qe, qup, qdown)
}
fn pow2f(e: i32) -> f32 {
    (e as f64).exp2() as f32
}

/// Split of a float into the FP16 `hi` (round to nearest even) and the FP16 `lo = x - hi`, both returned as f32
/// values of their FP16 roundings: the kernels' two-MMA `q` / `p` decomposition.
pub fn f16_hi_lo(x: f32) -> (f32, f32) {
    let hi = f16_round(x);
    (hi, f16_round(x - hi))
}
/// Round-to-nearest-even binary16 rounding of a finite f32, returned as f32 (no overflow handling beyond
/// saturation to infinity, as `__float2half_rn`).
pub fn f16_round(x: f32) -> f32 {
    f16_to_f32(f32_to_f16(x))
}
pub fn f32_to_f16(x: f32) -> u16 {
    let bits = x.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32;
    let mant = bits & 0x007f_ffff;
    if exp == 0xff {
        return sign | 0x7c00 | if mant != 0 { 0x0200 } else { 0 };
    }
    let e = exp - 127 + 15;
    if e >= 0x1f {
        return sign | 0x7c00;
    }
    if e <= 0 {
        if e < -10 {
            return sign;
        }
        let m = mant | 0x0080_0000;
        let shift = (14 - e) as u32;
        let half = m >> shift;
        let rem = m & ((1 << shift) - 1);
        let halfway = 1 << (shift - 1);
        let rounded = if rem > halfway || (rem == halfway && (half & 1) == 1) { half + 1 } else { half };
        return sign | rounded as u16;
    }
    let half = ((e as u32) << 10) | (mant >> 13);
    let rem = mant & 0x1fff;
    let rounded = if rem > 0x1000 || (rem == 0x1000 && (half & 1) == 1) { half + 1 } else { half };
    sign | rounded as u16
}
pub fn f16_to_f32(h: u16) -> f32 {
    let sign = u32::from(h & 0x8000) << 16;
    let exp = u32::from((h >> 10) & 0x1f);
    let mant = u32::from(h & 0x03ff);
    let bits = if exp == 0 {
        if mant == 0 {
            sign
        } else {
            let mut e = 113u32;
            let mut m = mant;
            while m & 0x400 == 0 {
                m <<= 1;
                e -= 1;
            }
            sign | (e << 23) | ((m & 0x3ff) << 13)
        }
    } else if exp == 0x1f {
        sign | 0x7f80_0000 | (mant << 13)
    } else {
        sign | ((exp + 112) << 23) | (mant << 13)
    };
    f32::from_bits(bits)
}

#[cfg(test)]
mod tests {
    use super::*;

    const AMPERE: DeviceCaps = DeviceCaps { cc_major: 8, cc_minor: 6, max_shared_optin: 101_376 };
    const BLACKWELL: DeviceCaps = DeviceCaps { cc_major: 12, cc_minor: 0, max_shared_optin: 101_376 };
    const TURING: DeviceCaps = DeviceCaps { cc_major: 7, cc_minor: 5, max_shared_optin: 65_536 };
    const VOLTA: DeviceCaps = DeviceCaps { cc_major: 7, cc_minor: 0, max_shared_optin: 98_304 };
    const NONE: SelectSwitches = SelectSwitches { qsa_warp_arm: false, prompt_attn_v1: false };

    fn pick(p: PoolPresence, d: DeviceCaps, s: SelectSwitches) -> Option<PromptAttnKernel> {
        select(p, Shapes::QWEN, 2051, true, d, s)
    }

    #[test]
    fn smem_sizes_match_the_compiled_structs() {
        // sizeof(Smem<0>), sizeof(Smem<1>), sizeof(Smem<3>) from clang on qsa_prompt_attention_variants.cu
        assert_eq!(smem_bytes(0), 54_288);
        assert_eq!(smem_bytes(1), 37_904);
        assert_eq!(smem_bytes(3), 46_096);
        // the sibling module's hard-coded dynamic size for the v2 kernel
        assert_eq!(smem2_bytes(), 45_584);
        assert_eq!(PromptAttnKernel::Int8V2.smem_bytes(), 45_584);
        // only the FP16 kernel needs the >48 KiB opt-in
        assert!(PromptAttnKernel::Fp16.smem_bytes() > DEFAULT_SHARED_LIMIT);
        assert!(PromptAttnKernel::Int8V1.smem_bytes() < DEFAULT_SHARED_LIMIT);
    }

    #[test]
    fn selection_follows_the_original_decision_tree() {
        use PromptAttnKernel::*;
        assert_eq!(pick(PoolPresence::int8(), BLACKWELL, NONE), Some(Int8V2));
        assert_eq!(pick(PoolPresence::int8(), AMPERE, NONE), Some(Int8V2));
        // Turing has no cp.async: the v1 kernel
        assert_eq!(pick(PoolPresence::int8(), TURING, NONE), Some(Int8V1));
        // STRATA_PROMPT_ATTN_V1 (debug) on any card
        let v1 = SelectSwitches { prompt_attn_v1: true, ..NONE };
        assert_eq!(pick(PoolPresence::int8(), BLACKWELL, v1), Some(Int8V1));
        // STRATA_QSA_WARP=1 forces cc 75 (the "RTX 20" arm)
        let warp = SelectSwitches { qsa_warp_arm: true, ..NONE };
        assert_eq!(pick(PoolPresence::int8(), BLACKWELL, warp), Some(Int8V1));
        // sm_70 has no m16n8k8: refused
        assert_eq!(pick(PoolPresence::int8(), VOLTA, NONE), None);
        assert_eq!(pick(PoolPresence::fp16(), BLACKWELL, NONE), Some(Fp16));
        assert_eq!(pick(PoolPresence::hybrid_k8v4(), BLACKWELL, NONE), Some(HybridK8V4));
        assert_eq!(pick(PoolPresence::hybrid_k8v4(), TURING, NONE), Some(HybridK8V4));
        // Q4_0 K and pools missing a member
        assert_eq!(pick(PoolPresence::q4(), BLACKWELL, NONE), None);
        for broken in [
            PoolPresence { v_q: false, ..PoolPresence::int8() },
            PoolPresence { k_scale: false, ..PoolPresence::int8() },
            PoolPresence { v_scale: false, ..PoolPresence::int8() },
            PoolPresence { k_pool: false, ..PoolPresence::fp16() },
            PoolPresence { v_pool: false, ..PoolPresence::fp16() },
            PoolPresence { k_scale: false, ..PoolPresence::hybrid_k8v4() },
            PoolPresence { page_table: false, ..PoolPresence::int8() },
        ] {
            assert_eq!(pick(broken, BLACKWELL, NONE), None, "{broken:?}");
        }
        // geometry and selection arrays
        let bad = Shapes { n_head: 24, n_head_kv: 4, head_dim: 256 };
        assert_eq!(select(PoolPresence::int8(), bad, 2051, true, BLACKWELL, NONE), None);
        let bad = Shapes { head_dim: 128, ..Shapes::QWEN };
        assert_eq!(select(PoolPresence::int8(), bad, 2051, true, BLACKWELL, NONE), None);
        assert_eq!(select(PoolPresence::int8(), Shapes::QWEN, 0, true, BLACKWELL, NONE), None);
        assert_eq!(select(PoolPresence::int8(), Shapes::QWEN, 2051, false, BLACKWELL, NONE), None);
        // the dynamic shared memory opt-in must cover the FP16 kernel's 54288 bytes
        let small = DeviceCaps { max_shared_optin: 49_152, ..BLACKWELL };
        assert_eq!(pick(PoolPresence::fp16(), small, NONE), None);
        assert_eq!(pick(PoolPresence::int8(), small, NONE), Some(Int8V2));
        // the AMD arm does not exist on CUDA
        assert!(!hip_wmma_usable());
    }

    #[test]
    fn switches_read_the_original_environment_forms() {
        assert_eq!(SelectSwitches::from_values(Some("1"), None), SelectSwitches { qsa_warp_arm: true, prompt_attn_v1: false });
        assert!(SelectSwitches::from_values(Some("attn"), None).qsa_warp_arm);
        assert!(!SelectSwitches::from_values(Some("0"), None).qsa_warp_arm);
        assert!(!SelectSwitches::from_values(Some(""), None).qsa_warp_arm);
        // getenv != nullptr: even an empty value selects v1
        assert!(SelectSwitches::from_values(None, Some("")).prompt_attn_v1);
        assert!(!SelectSwitches::from_values(None, None).prompt_attn_v1);
    }

    #[test]
    fn launch_slicing_covers_every_query_once() {
        let s = launch_slices(PromptAttnKernel::Fp16, 65535 * 2 + 7, 2);
        assert_eq!(s.iter().map(|x| x.blocks_x as usize).collect::<Vec<_>>(), vec![65535, 65535, 7]);
        assert_eq!(s.iter().map(|x| x.q0).collect::<Vec<_>>(), vec![0, 65535, 131070]);
        assert!(s.iter().all(|x| x.blocks_y == 2 && x.threads == 128 && x.dynamic_shared == 54_288));
        assert_eq!(launch_slices(PromptAttnKernel::Int8V2, 1, 2).len(), 1);
        assert!(launch_slices(PromptAttnKernel::Int8V2, 0, 2).is_empty());
        assert_eq!(slice_offsets(65535, 24, 2051), (65535 * 24 * 256, 65535 * 2051, 65535 * 4, 65535 * 24 * 256));
        assert_eq!(scale_log2(), 1.442_695_0_f32 / 16.0);
    }

    #[test]
    fn pool_rows_follow_the_page_table() {
        let table = [3, 1, -1];
        assert_eq!(pool_row(&table, 0, 4, 2, 0), Some((3 * 2) * 4));
        assert_eq!(pool_row(&table, 5, 4, 2, 1), Some(((1 * 2 + 1) * 4 + 1) as i64));
        assert_eq!(pool_row(&table, 9, 4, 2, 0), None);
        assert_eq!(pool_row(&table, 100, 4, 2, 0), None);
    }

    #[test]
    fn entry_table_matches_the_cuda_source() {
        let source = include_str!("qsa_prompt_attention_variants.cu");
        for kernel in [PromptAttnKernel::Int8V1, PromptAttnKernel::Fp16, PromptAttnKernel::HybridK8V4] {
            let name = kernel.entry().to_str().unwrap();
            assert!(source.contains(&format!("{name}(")), "{name}");
            assert_eq!(VARIANT_ENTRIES[kernel.variant_index().unwrap()], kernel.entry());
        }
        for needed in ["leleka_qsa_prompt_guard", "leleka_qsa_prompt_output_guard"] {
            assert!(source.contains(needed));
        }
        // constants shared with the source
        assert!(source.contains("constexpr int HD = 256;"));
        assert!(source.contains("constexpr int G = 12;"));
        assert!(source.contains("constexpr int THREADS = 128;"));
        assert!(source.contains("#define D1_CH 32"));
        assert!(source.contains("constexpr int QS = HD + 8;"));
        // the v2 module's entry is the sibling file
        assert!(include_str!("qsa_prompt_attention.cu").contains("leleka_qsa_prompt_attn("));
        assert_eq!(PromptAttnKernel::Int8V2.entry(), ENTRY_V2_INT8);
    }

    #[test]
    fn f16_helpers_round_like_the_hardware() {
        for (x, hi) in [(1.0f32, 1.0f32), (0.1, 0.099975586), (65504.0, 65504.0), (65520.0, f32::INFINITY), (1e-8, 0.0)] {
            assert_eq!(f16_round(x), hi, "{x}");
        }
        // exact halfway case rounds to even: 1 + 2^-11 is halfway between 1 and 1 + 2^-10
        assert_eq!(f16_round(1.0 + 2f32.powi(-11)), 1.0);
        assert_eq!(f16_round(1.0 + 3.0 * 2f32.powi(-11)), 1.0 + 2f32.powi(-9));
        // subnormals
        assert_eq!(f16_round(2f32.powi(-24)), 2f32.powi(-24));
        assert_eq!(f16_round(2f32.powi(-25)), 0.0);
        let (hi, lo) = f16_hi_lo(0.1234567);
        assert!((hi + lo - 0.1234567).abs() < 2f32.powi(-22), "{}", hi + lo);
        // 22-bit claim of qsa_prompt_attn.hpp: hi + lo keeps ~22 bits of any scaled value in [2^-14, 2^14]
        for i in 1..2000 {
            let x = (i as f32) * 7.31 + 0.000123 * (i as f32);
            let (hi, lo) = f16_hi_lo(x);
            assert!(((hi + lo) - x).abs() <= x.abs() * 2f32.powi(-21), "{x}");
        }
    }

    #[test]
    fn q_prescale_matches_frexpf_ldexpf() {
        let sl = scale_log2();
        let (qe, qup, qdown) = q_prescale(0.0, sl);
        assert_eq!((qe, qup, qdown), (0, 16384.0, sl / 16384.0));
        // qm in [2^(qe-1), 2^qe): qup * qm lies in [2^13, 2^14)
        for qm in [0.3f32, 1.0, 1.5, 3.99, 100.0, 12345.6, 1e-30] {
            let (qe, qup, _) = q_prescale(qm, sl);
            let scaled = qm * qup;
            assert!((8192.0..16384.0).contains(&scaled), "{qm} {qe} {scaled}");
        }
    }

    #[test]
    fn reference_attention_has_the_softmax_properties() {
        // one cell: output == v; two equal cells: mean of v
        let q = vec![0.5f32; G * HD];
        let k0 = vec![0.25f32; HD];
        let v0: Vec<f32> = (0..HD).map(|d| d as f32).collect();
        let one = reference_attention_f64(&q, &[k0.clone()], &[v0.clone()], 1.0 / 16.0);
        for h in 0..G {
            assert_eq!(&one[h * HD..(h + 1) * HD], &v0[..]);
        }
        let v1: Vec<f32> = (0..HD).map(|d| 2.0 * d as f32 + 1.0).collect();
        let two = reference_attention_f64(&q, &[k0.clone(), k0], &[v0.clone(), v1.clone()], 1.0 / 16.0);
        for d in 0..HD {
            assert!((two[d] - 0.5 * (v0[d] + v1[d])).abs() < 1e-4);
        }
        assert!(reference_attention_f64(&q, &[], &[], 1.0).iter().all(|x| *x == 0.0));
    }
}
