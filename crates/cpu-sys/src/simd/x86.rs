//! x86-64 kernel set: holds the register-tiled macros and the shared safety contract, and declares the kernel groups
//! (int dots, MXFP4 and Q8 dots, tiles, attention and f16 elementwise, Q8_0 quantizer) at AVX2 and AVX-VNNI level.

//! AVX2 (+FMA +F16C) and AVX-VNNI kernels. Every function is `unsafe`: the caller must have
//! verified the CPU features named in its `target_feature` attribute and that all slices have the
//! lengths the safe wrappers checked.

//!
//! # Safety (applies to every function below)
//!
//! The CPU must support the features in the function's `target_feature` attribute, the operand
//! slices must have the lengths the safe wrappers in the crate root check (block counts derived
//! from the first slice, the others at least as long), and activations must be in `[-127, 127]`.

// The bodies are intrinsics from top to bottom; wrapping each in its own `unsafe` block would
// only add noise, so the function-level `unsafe` covers them (as the C kernels did). The safety
// contract is stated once in the module documentation above.
// `excessive_precision`: the exp polynomial keeps the published Cephes coefficients digit for digit
// so they can be checked against the source; the compiler rounds them to f32.
#![allow(unsafe_op_in_unsafe_fn, clippy::missing_safety_doc, clippy::excessive_precision)]

use super::{KVALUES_MXFP4, MXFP4_BYTES, Q8_0_BYTES, e8m0_half};
use std::arch::x86_64::*;

// ---- register-tiled kernels: R weight rows against A activations in one pass ----
//
// Each weight block is decoded once and used against all A activations; each activation block is
// loaded once and used against all R rows. Every output has ONE accumulator that sums blocks in
// order (8 float lanes, reduced at the end), so a tile of any shape gives bit-for-bit the same
// value for a (row, activation) pair as the 1x1 tile at the same level.
//
// The AVX2 level multiplies `|w|` by `sign(x, w)` like the one-row kernels. The AVX-VNNI level uses
// unsigned weights instead (`w + 128`, no sign instruction) and removes the bias by starting each
// block's accumulation from `-128 * sum(x)` in lane 0 (the activation's `corr`), and reads the
// activation scale as a ready-made vector. Both give exact integer block sums.

use super::{ActRef, AttnShape, ScoreSpec};

/// Expands to a `match` over the tile shapes `1..=4` rows by `1..=4` activations.
macro_rules! tile_shapes {
    ($generic:ident, $x:ident, $acts:ident, $out:ident) => {
        match ($x.len(), $acts.len()) {
            (1, 1) => $generic::<1, 1>(conv_rows($x), conv($acts), $out),
            (1, 2) => $generic::<1, 2>(conv_rows($x), conv($acts), $out),
            (1, 3) => $generic::<1, 3>(conv_rows($x), conv($acts), $out),
            (1, 4) => $generic::<1, 4>(conv_rows($x), conv($acts), $out),
            (2, 1) => $generic::<2, 1>(conv_rows($x), conv($acts), $out),
            (2, 2) => $generic::<2, 2>(conv_rows($x), conv($acts), $out),
            (2, 3) => $generic::<2, 3>(conv_rows($x), conv($acts), $out),
            (2, 4) => $generic::<2, 4>(conv_rows($x), conv($acts), $out),
            (3, 1) => $generic::<3, 1>(conv_rows($x), conv($acts), $out),
            (3, 2) => $generic::<3, 2>(conv_rows($x), conv($acts), $out),
            (3, 3) => $generic::<3, 3>(conv_rows($x), conv($acts), $out),
            (3, 4) => $generic::<3, 4>(conv_rows($x), conv($acts), $out),
            (4, 1) => $generic::<4, 1>(conv_rows($x), conv($acts), $out),
            (4, 2) => $generic::<4, 2>(conv_rows($x), conv($acts), $out),
            (4, 3) => $generic::<4, 3>(conv_rows($x), conv($acts), $out),
            (4, 4) => $generic::<4, 4>(conv_rows($x), conv($acts), $out),
            _ => unreachable!("tile shape is checked by the safe wrapper"),
        }
    };
}

/// Largest number of rows or activations in one tile.
pub const TILE_MAX: usize = 4;

// ---- multi-activation kernels: one weight row against up to MULTI_MAX activations ----
//
// The row is decoded once per segment of blocks (int8 values, their absolute values and the block
// scales), then each activation runs over the decoded segment with exactly the arithmetic of the
// one-activation kernel at the same level: the same integer products per lane, the same scale
// product, the same accumulator for every block (four for MXFP4, two for Q8_0) and the same final
// reduction. So `out[a]` is bit-identical to the one-activation kernel for `acts[a]`, whatever the
// number of activations.

use super::{MULTI_MAX, Q8rRef};

/// Blocks decoded at a time (a multiple of four, so segments never split a four-block group).
const SEGMENT: usize = 64;

/// Generates a multi-activation kernel. `$decode` fills `w[i]` and `d[i]` (the weight scale) for
/// block `ib`; `$groups` is the number of accumulators of the one-activation kernel (4 or 2).
macro_rules! multi_kernel {
    (
        $name:ident, $features:literal, $block_bytes:expr, $p32:ident, $groups:literal,
        |$xb:ident, $ib:ident| $decode:expr
    ) => {
        #[target_feature(enable = $features)]
        pub unsafe fn $name(x: &[u8], acts: &[Q8rRef], out: &mut [f32]) {
            let nb = x.len() / $block_bytes;
            let main = nb - nb % $groups;
            let mut acc = [[_mm256_setzero_ps(); $groups]; MULTI_MAX];
            let mut w = [_mm256_setzero_si256(); SEGMENT];
            let mut wabs = [_mm256_setzero_si256(); SEGMENT];
            let mut d = [0.0f32; SEGMENT];
            let mut s = [0.0f32; SEGMENT];
            let mut seg0 = 0;
            while seg0 < nb {
                let seg = SEGMENT.min(nb - seg0);
                for i in 0..seg {
                    let $ib = seg0 + i;
                    let $xb = x.as_ptr().add($ib * $block_bytes);
                    let (wi, di): (__m256i, f32) = $decode;
                    w[i] = wi;
                    wabs[i] = _mm256_sign_epi8(wi, wi);
                    d[i] = di;
                }
                for (a, act) in acts.iter().enumerate() {
                    // the scale products, lane by lane the same multiplication as the scalar one
                    let mut i = 0;
                    while i + 8 <= seg {
                        let v = _mm256_mul_ps(
                            _mm256_loadu_ps(act.scales.as_ptr().add(seg0 + i)),
                            _mm256_loadu_ps(d.as_ptr().add(i)),
                        );
                        _mm256_storeu_ps(s.as_mut_ptr().add(i), v);
                        i += 8;
                    }
                    while i < seg {
                        s[i] = *act.scales.get_unchecked(seg0 + i) * d[i];
                        i += 1;
                    }
                    let q = act.quants.as_ptr() as *const u8;
                    let mut g = acc[a];
                    // block `ib < main` goes to accumulator `ib % groups` (segments start at a
                    // multiple of four), the remaining blocks to the first one
                    let mut i = 0;
                    while i + $groups <= seg && seg0 + i + $groups <= main {
                        for (k, gk) in g.iter_mut().enumerate() {
                            let p = $p32(wabs[i + k], w[i + k], q.add((seg0 + i + k) * 32));
                            *gk = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p), _mm256_broadcast_ss(&s[i + k]), *gk);
                        }
                        i += $groups;
                    }
                    while i < seg {
                        let p = $p32(wabs[i], w[i], q.add((seg0 + i) * 32));
                        g[0] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p), _mm256_broadcast_ss(&s[i]), g[0]);
                        i += 1;
                    }
                    acc[a] = g;
                }
                seg0 += seg;
            }
            for (a, o) in out.iter_mut().enumerate().take(acts.len()) {
                *o = multi_reduce(&acc[a]);
            }
        }
    };
}

multi_kernel!(
    dot_mxfp4_q8r4_multi_avx2,
    "avx2,fma",
    MXFP4_BYTES,
    decoded_p32_avx2,
    4,
    |xb, ib| (mx_values(xb, mx_table(), _mm_set1_epi8(0x0F)), e8m0_half(*xb))
);
multi_kernel!(
    dot_mxfp4_q8r4_multi_avxvnni,
    "avx2,fma,avxvnni",
    MXFP4_BYTES,
    decoded_p32_vnni,
    4,
    |xb, ib| (mx_values(xb, mx_table(), _mm_set1_epi8(0x0F)), e8m0_half(*xb))
);
multi_kernel!(
    dot_q8_0_q8r_multi_avx2,
    "avx2,fma,f16c",
    Q8_0_BYTES,
    decoded_p32_avx2,
    2,
    |xb, ib| (_mm256_loadu_si256(xb.add(2) as *const __m256i), half_to_f32(xb))
);
multi_kernel!(
    dot_q8_0_q8r_multi_avxvnni,
    "avx2,fma,f16c,avxvnni",
    Q8_0_BYTES,
    decoded_p32_vnni,
    2,
    |xb, ib| (_mm256_loadu_si256(xb.add(2) as *const __m256i), half_to_f32(xb))
);

mod reductions_and_int_dots;
use reductions_and_int_dots::{block_p32_avx2, mx_table, mx_values};
use reductions_and_int_dots::{cvt_f32_f16, half_to_f32, hsum_epi32, hsum_ps};
pub use reductions_and_int_dots::{dot_i4i8_avx2, dot_i4i8_avxvnni, dot_i8i8_avx2, dot_i8i8_avxvnni};
mod mxfp4_q8_dots;
use mxfp4_q8_dots::{block_p32_vnni, mxfp4_scaled_fma};
pub use mxfp4_q8_dots::{
    dot_mxfp4_q8_0_avx2, dot_mxfp4_q8_0_avxvnni, dot_mxfp4_q8r_avx2, dot_mxfp4_q8r4_avx2, mxfp4_q8_0_isums_avx2,
    mxfp4_q8_0_isums_avxvnni,
};
mod q8_dots_and_mxfp4_tiles;
pub use q8_dots_and_mxfp4_tiles::dot_mxfp4_q8r4_avxvnni;
pub use q8_dots_and_mxfp4_tiles::{
    dot_q8_0_q8_0_avx2, dot_q8_0_q8_0_avxvnni, q8_0_q8_0_isums_avx2, q8_0_q8_0_isums_avxvnni,
};
use q8_dots_and_mxfp4_tiles::{mx_table_biased, mxfp4_tile_avx2};
mod tile_kernels;
use tile_kernels::{decoded_p32_avx2, decoded_p32_vnni, multi_reduce};
pub use tile_kernels::{mxfp4_q8r_tile_avx2, mxfp4_q8r_tile_avxvnni, q8_q8r_tile_avx2, q8_q8r_tile_avxvnni};
mod attention_kernels;
use attention_kernels::{WeightedSum, attn_dot_f16, exp256, load_f16x8};
pub use attention_kernels::{attn_scores_avx2, attn_weighted_sum_avx2};
mod f16_attention_and_elementwise;
pub use f16_attention_and_elementwise::{
    attn_scores_f16_avx2, attn_weighted_sum_f16_avx2, exp_shift_sum_avx2, f16_to_f32_slice_avx2, f32_to_f16_f16c,
    f32_to_f16_slice_avx2, swiglu_oai_avx2,
};
mod quantize_q8_0;
pub use quantize_q8_0::quantize_q8_0_avx2;
