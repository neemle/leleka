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
pub const VARIANT_ENTRIES: [&CStr; 5] =
    [c"leleka_qsa_prompt_guard", ENTRY_V1_INT8, ENTRY_FP16, ENTRY_K8V4, c"leleka_qsa_prompt_output_guard"];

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

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Shapes {
    pub n_head: usize,
    pub n_head_kv: usize,
    pub head_dim: usize,
}

/// The per-query selection arrays: `cap` is the stride of `ids [n_q, cap]`, `have_ids_and_steps` the null test of the
/// `ids` and `steps` arrays.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SelectionArrays {
    pub cap: i64,
    pub have_ids_and_steps: bool,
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

#[cfg(test)]
mod tests;

mod impl_poolpresence;
#[allow(unused_imports)]
use impl_poolpresence::align_up;
#[allow(unused_imports)]
pub use impl_poolpresence::hip_wmma_usable;
#[allow(unused_imports)]
pub use impl_poolpresence::launch_slices;
#[allow(unused_imports)]
pub use impl_poolpresence::pool_row;
#[allow(unused_imports)]
pub use impl_poolpresence::reference_attention_f64;
#[allow(unused_imports)]
pub use impl_poolpresence::scale_log2;
#[allow(unused_imports)]
pub use impl_poolpresence::select;
#[allow(unused_imports)]
pub use impl_poolpresence::slice_offsets;
#[allow(unused_imports)]
pub use impl_poolpresence::smem_bytes;
#[allow(unused_imports)]
pub use impl_poolpresence::smem2_bytes;
mod q_prescale_fn;
#[allow(unused_imports)]
pub use q_prescale_fn::f16_hi_lo;
#[allow(unused_imports)]
pub use q_prescale_fn::f16_round;
#[allow(unused_imports)]
pub use q_prescale_fn::f16_to_f32;
#[allow(unused_imports)]
pub use q_prescale_fn::f32_to_f16;
#[allow(unused_imports)]
use q_prescale_fn::pow2f;
#[allow(unused_imports)]
pub use q_prescale_fn::q_prescale;
