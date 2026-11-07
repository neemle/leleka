//! Pure half of the Original legacy S-form GEMV kernels (`s_gemv.cu`, `s2_gemv.cu`, `s2_gemv_quads.cu`,
//! `s2_gemv_q8.cu`, `s2_gemv_fast.cu`): the host launchers' admission rules and launch geometry, and CPU models of the
//! kernels' summation order. CUDA source: `s_gemv_legacy.cu`, executed on the host shim by
//! `oracle/drivers/s_gemv_legacy.cpp` against an FP64 reference; the golden fixture
//! `oracle/fixtures/s_gemv_legacy_golden.json` (inputs and shim-kernel outputs) is checked bit-exactly by the models
//! here.
//!
//! Canonical S-form (docs/pack-format.md): `value = cb[code] * scale + offset`, `y[o] = sum_i value[o][i] * x[i]`; a
//! tensor is `[n_in, n_out]` with `n_in` contiguous, row `o` holds `n_in / (8 / bits)` code bytes and `n_in / group`
//! scales (and offsets when the form has them). Activations are fp16, `block_q8_K` (292 B / 256 elements) or
//! `block_q8_0` (34 B / 32 elements).
//!
//! No Rust GPU owner launches these yet (they are the legacy path: the production S-form packs go through the
//! MMQ/native kernels). The planners below are what such an owner calls before `Module::launch`; each returns `Err`
//! where the Original launcher printed to stderr and called `std::exit(1)`, and `Ok(None)` where it returned early
//! (`n_in <= 0 || n_out <= 0`).
//!
//! Checks stricter than the Original (all fail-closed, none changes a result the Original would have computed
//! correctly): the split/quads/q8/fast launchers also require a power-of-two `threads_per_row` in `1..=1024` (the
//! in-kernel tree reduction silently drops partial sums otherwise), and `s_gemv_split` also requires `n_in %
//! group_elems == 0` and an offset pointer when the form has one (the Original checked these only in `s_gemv`).

pub const IQ4NL: [i8; 16] = [-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113];
pub const Q8K_BLOCK_BYTES: usize = 292;
pub const Q8K_BLOCK_ELEMS: usize = 256;
pub const Q8_0_BLOCK_BYTES: usize = 34;
pub const Q8_0_BLOCK_ELEMS: usize = 32;
pub const S2_QK: i64 = 64;
/// `MAX_SHARED_HALVES` of `s2_gemv_fast.cu`: halves of `x` the staged variant keeps in shared memory.
pub const S2_FAST_MAX_SHARED_HALVES: i64 = 4096;
/// Original build flags (none of these files is in CMakeLists' fast-math list).
pub const NVCC_FLAGS: &[&str] = &["-ptx", "-O3", "-arch=sm_120"];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Codebook {
    /// `code + bias`, the bias applied in the integer domain.
    Affine = 0,
    /// The non-linear `kvalues_iq4nl` table, indexed by the low 4 bits.
    Iq4Nl = 1,
}

/// `SForm` of s_gemv.hpp.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SForm {
    pub code_bits: i32,
    pub code_bias: i32,
    pub group_elems: i32,
    pub codebook: Codebook,
    pub has_offset: bool,
    /// 0 = Q8_0, 1 = Q8_K (`vec_dot_type`); carried, never derived.
    pub act_kind: i32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Launch {
    pub grid: [u32; 3],
    pub block: [u32; 3],
    pub dynamic_shared: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kernel {
    SGemv(u8),
    SGemvSplit(u8),
    SGemvQ8k(u8),
    SGemvQ8kSplit(u8),
    SGemvQ80Split(u8),
    S2Gemv,
    S2GemvQuads,
    S2GemvQ8,
    S2GemvFastStaged,
    S2GemvFastUnstaged,
}

/// Everything a caller needs to launch: the entry, the geometry and the `group_shift` argument (log2 of the group; 0
/// where the kernel takes `group_elems` instead).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Plan {
    pub kernel: Kernel,
    pub launch: Launch,
    pub group_shift: i32,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Error {
    /// "<who>: n_in <n> is not a multiple of group_elems <g>"
    NInNotGroupMultiple { who: &'static str, n_in: i64, group: i32 },
    /// "s_gemv: form says has_offset but offset is null"
    OffsetMissing { who: &'static str },
    /// "s_gemv: unsupported code_bits <b>"
    UnsupportedCodeBits { who: &'static str, bits: i32 },
    /// "s_gemv_q8k: code_bits <b> has no Q8_K contract (S2 uses Q8_0; see docs/activation-contract.md)" and the Q8_0
    /// twin
    NoActivationContract { who: &'static str, bits: i32 },
    /// "<who>: n_in <n> is not a multiple of the Q8_K block 256" (or of 32 for Q8_0 / the S2 launchers' 64 / 4)
    NInNotBlockMultiple { who: &'static str, n_in: i64, block: i64 },
    /// "<who>: group_elems must be a power of two, got <g>"
    GroupNotPowerOfTwo { who: &'static str, group: i32 },
    /// "<who>: group_elems <g> is not a multiple of <m>" (4 for the fp16 split kernel, 16 for the Q8 kernels)
    GroupNotMultiple { who: &'static str, group: i32, multiple: i32 },
    /// "s_gemv_split: threads_per_row must be a power of two in 1..1024, got <t>" (also stricter-than-Original for
    /// s2_*)
    ThreadsPerRow { who: &'static str, threads: i32 },
    /// "s2_gemv_fast: n_in <n> exceeds the 4096-half shared staging limit"
    StagingLimit { n_in: i64 },
    /// `(unsigned) n_out` would truncate (the grid is one block per row, or ceil(n_out / rows-per-block) blocks).
    GridTooLarge { who: &'static str, n_out: i64 },
}

/// A weight matrix in S-form with its row geometry.
pub struct Weights<'a> {
    pub codes: &'a [u8],
    pub scales: &'a [f32],
    pub offset: Option<&'a [f32]>,
    pub form: SForm,
    pub n_in: usize,
    pub n_out: usize,
}

#[cfg(test)]
mod tests;

mod impl_default_for_sform;
#[allow(unused_imports)]
use impl_default_for_sform::bits_u8;
#[allow(unused_imports)]
use impl_default_for_sform::ceil_div;
#[allow(unused_imports)]
use impl_default_for_sform::check_tpr;
#[allow(unused_imports)]
use impl_default_for_sform::grid_for;
#[allow(unused_imports)]
use impl_default_for_sform::group_shift_of;
#[allow(unused_imports)]
pub use impl_default_for_sform::plan_s_gemv;
#[allow(unused_imports)]
pub use impl_default_for_sform::plan_s_gemv_q8_0_split;
#[allow(unused_imports)]
pub use impl_default_for_sform::plan_s_gemv_q8k;
#[allow(unused_imports)]
pub use impl_default_for_sform::plan_s_gemv_q8k_split;
#[allow(unused_imports)]
pub use impl_default_for_sform::plan_s_gemv_split;
#[allow(unused_imports)]
pub use impl_default_for_sform::plan_s2_gemv;
#[allow(unused_imports)]
use impl_default_for_sform::q8_form_ok;
mod plan_s2_gemv_quads_fn;
#[allow(unused_imports)]
pub use plan_s2_gemv_quads_fn::code_at;
#[allow(unused_imports)]
pub use plan_s2_gemv_quads_fn::decode;
#[allow(unused_imports)]
pub use plan_s2_gemv_quads_fn::f16_to_f32;
#[allow(unused_imports)]
pub use plan_s2_gemv_quads_fn::naive_f32;
#[allow(unused_imports)]
pub use plan_s2_gemv_quads_fn::pack_codes;
#[allow(unused_imports)]
pub use plan_s2_gemv_quads_fn::plan_s2_gemv_fast;
#[allow(unused_imports)]
pub use plan_s2_gemv_quads_fn::plan_s2_gemv_q8;
#[allow(unused_imports)]
pub use plan_s2_gemv_quads_fn::plan_s2_gemv_quads;
#[allow(unused_imports)]
pub use plan_s2_gemv_quads_fn::q8_0_dequant;
#[allow(unused_imports)]
pub use plan_s2_gemv_quads_fn::q8_split_f32;
#[allow(unused_imports)]
pub use plan_s2_gemv_quads_fn::q8k_dequant;
#[allow(unused_imports)]
pub use plan_s2_gemv_quads_fn::reference_f64;
#[allow(unused_imports)]
pub use plan_s2_gemv_quads_fn::split_f32;
