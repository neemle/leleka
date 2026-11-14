//! Attention score and weighted-sum kernels over f32 keys and values, and the vector exponential.

use super::{
    __m128i, __m256, _CMP_LT_OQ, _MM_FROUND_NO_EXC, _MM_FROUND_TO_NEAREST_INT, _mm_loadu_si128, _mm256_add_epi32,
    _mm256_add_ps, _mm256_andnot_ps, _mm256_castsi256_ps, _mm256_cmp_ps, _mm256_cvtph_ps, _mm256_cvtps_epi32,
    _mm256_fmadd_ps, _mm256_fnmadd_ps, _mm256_loadu_ps, _mm256_min_ps, _mm256_mul_ps, _mm256_round_ps,
    _mm256_set1_epi32, _mm256_set1_ps, _mm256_setzero_ps, _mm256_slli_epi32, _mm256_storeu_ps, AttnShape, ScoreSpec,
    hsum_ps,
};

// ---- attention ----

#[inline]
#[target_feature(enable = "avx2,fma")]
pub(super) unsafe fn attn_dot(q: *const f32, k: *const f32, hd: usize) -> f32 {
    let (mut a0, mut a1, mut a2, mut a3) = (
        _mm256_setzero_ps(),
        _mm256_setzero_ps(),
        _mm256_setzero_ps(),
        _mm256_setzero_ps(),
    );
    let mut j = 0;
    while j + 32 <= hd {
        a0 = _mm256_fmadd_ps(_mm256_loadu_ps(q.add(j)), _mm256_loadu_ps(k.add(j)), a0);
        a1 = _mm256_fmadd_ps(_mm256_loadu_ps(q.add(j + 8)), _mm256_loadu_ps(k.add(j + 8)), a1);
        a2 = _mm256_fmadd_ps(_mm256_loadu_ps(q.add(j + 16)), _mm256_loadu_ps(k.add(j + 16)), a2);
        a3 = _mm256_fmadd_ps(_mm256_loadu_ps(q.add(j + 24)), _mm256_loadu_ps(k.add(j + 24)), a3);
        j += 32;
    }
    while j + 8 <= hd {
        a0 = _mm256_fmadd_ps(_mm256_loadu_ps(q.add(j)), _mm256_loadu_ps(k.add(j)), a0);
        j += 8;
    }
    let mut sum = hsum_ps(_mm256_add_ps(_mm256_add_ps(a0, a1), _mm256_add_ps(a2, a3)));
    while j < hd {
        sum += *q.add(j) * *k.add(j);
        j += 1;
    }
    sum
}

#[target_feature(enable = "avx2,fma")]
pub unsafe fn attn_scores_avx2(q: &[f32], keys: &[f32], spec: ScoreSpec, out: &mut [f32]) {
    let ScoreSpec {
        shape: AttnShape { heads, n, stride },
        scale,
    } = spec;
    let hd = q.len() / heads;
    let mut first = 0;
    while first < n {
        let block = (n - first).min(super::super::ATTN_BLOCK);
        for g in 0..heads {
            let query = q.as_ptr().add(g * hd);
            for i in first..first + block {
                *out.get_unchecked_mut(g * n + i) = attn_dot(query, keys.as_ptr().add(i * stride), hd) * scale;
            }
        }
        first += block;
    }
}

/// The operands of a weighted sum that stay fixed while its column chunks, position blocks and heads are walked.
pub(super) struct WeightedSum<'a, T> {
    pub(super) weights: &'a [f32],
    pub(super) n: usize,
    pub(super) values: &'a [T],
    pub(super) stride: usize,
    pub(super) hd: usize,
}

/// One head over one block of positions for the column chunk at `col`: the eight accumulators start from `dst`,
/// take every position of the block in order and are stored back.
#[inline]
#[target_feature(enable = "avx2,fma")]
unsafe fn weighted_sum_head_block(
    ws: &WeightedSum<f32>,
    dst: *mut f32,
    (g, col): (usize, usize),
    (first, block, vectors): (usize, usize, usize),
) {
    let mut acc = [_mm256_setzero_ps(); 8];
    for (v, a) in acc.iter_mut().enumerate().take(vectors) {
        *a = _mm256_loadu_ps(dst.add(v * 8));
    }
    for i in first..first + block {
        let wv = _mm256_set1_ps(*ws.weights.get_unchecked(g * ws.n + i));
        let row = ws.values.as_ptr().add(i * ws.stride + col);
        for (v, a) in acc.iter_mut().enumerate().take(vectors) {
            *a = _mm256_fmadd_ps(wv, _mm256_loadu_ps(row.add(v * 8)), *a);
        }
    }
    for (v, a) in acc.iter().enumerate().take(vectors) {
        _mm256_storeu_ps(dst.add(v * 8), *a);
    }
}

/// The columns left over when `hd` is not a multiple of 8, one scalar sum per head and column.
#[target_feature(enable = "avx2,fma")]
unsafe fn weighted_sum_left_over_columns(ws: &WeightedSum<f32>, heads: usize, out: &mut [f32], mut col: usize) {
    while col < ws.hd {
        for g in 0..heads {
            let mut sum = 0.0f32;
            for i in 0..ws.n {
                sum += *ws.weights.get_unchecked(g * ws.n + i) * *ws.values.get_unchecked(i * ws.stride + col);
            }
            out[g * ws.hd + col] = sum;
        }
        col += 1;
    }
}

/// All positions, in blocks, and all heads for the column chunk of `width` floats at `col`.
#[inline]
#[target_feature(enable = "avx2,fma")]
unsafe fn weighted_sum_column_chunk(
    ws: &WeightedSum<f32>,
    heads: usize,
    out: &mut [f32],
    (col, width): (usize, usize),
) {
    let mut first = 0;
    while first < ws.n {
        let block = (ws.n - first).min(super::super::ATTN_BLOCK);
        for g in 0..heads {
            let dst = out.as_mut_ptr().add(g * ws.hd + col);
            weighted_sum_head_block(ws, dst, (g, col), (first, block, width / 8));
        }
        first += block;
    }
}

#[target_feature(enable = "avx2,fma")]
pub unsafe fn attn_weighted_sum_avx2(
    weights: &[f32],
    values: &[f32],
    shape: AttnShape,
    out: &mut [f32],
) {
    let AttnShape { heads, n, stride } = shape;
    let hd = out.len() / heads;
    out.fill(0.0);
    let ws = WeightedSum {
        weights,
        n,
        values,
        stride,
        hd,
    };
    // columns in chunks of up to 64 floats (eight accumulators), positions in L1-sized blocks
    let mut col = 0;
    while col + 8 <= hd {
        let width = (hd - col).min(64) / 8 * 8;
        weighted_sum_column_chunk(&ws, heads, out, (col, width));
        col += width;
    }
    weighted_sum_left_over_columns(&ws, heads, out, col);
}

/// `exp` of eight floats, relative error below 3e-7 for inputs above -87 (results below that are 0).
#[inline]
#[target_feature(enable = "avx2,fma")]
pub(super) unsafe fn exp256(x: __m256) -> __m256 {
    let underflow = _mm256_cmp_ps::<_CMP_LT_OQ>(x, _mm256_set1_ps(-87.0));
    let x = _mm256_min_ps(x, _mm256_set1_ps(88.0));
    let n = _mm256_round_ps::<{ _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC }>(_mm256_mul_ps(
        x,
        _mm256_set1_ps(std::f32::consts::LOG2_E),
    ));
    // r = x - n ln 2, with ln 2 split into a short high part and a low correction
    let r = _mm256_fnmadd_ps(n, _mm256_set1_ps(0.693_359_375), x);
    let r = _mm256_fnmadd_ps(n, _mm256_set1_ps(-2.121_944_4e-4), r);
    // Cephes polynomial for exp(r) - 1 - r on |r| <= ln 2 / 2
    let mut p = _mm256_set1_ps(1.987_569_15e-4);
    for c in [
        1.398_199_950_7e-3f32,
        8.333_451_907_3e-3,
        4.166_579_589_4e-2,
        1.666_666_545_9e-1,
        5.000_000_120_1e-1,
    ] {
        p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(c));
    }
    let y = _mm256_fmadd_ps(_mm256_mul_ps(p, r), r, _mm256_add_ps(r, _mm256_set1_ps(1.0)));
    // multiply by 2^n through the exponent field
    let pow2 = _mm256_castsi256_ps(_mm256_slli_epi32::<23>(_mm256_add_epi32(
        _mm256_cvtps_epi32(n),
        _mm256_set1_epi32(127),
    )));
    _mm256_andnot_ps(underflow, _mm256_mul_ps(y, pow2))
}

/// Eight half floats at `p` as f32 lanes.
#[inline]
#[target_feature(enable = "avx2,f16c")]
pub(super) unsafe fn load_f16x8(p: *const u16) -> __m256 {
    _mm256_cvtph_ps(_mm_loadu_si128(p as *const __m128i))
}

#[inline]
#[target_feature(enable = "avx2,fma,f16c")]
pub(super) unsafe fn attn_dot_f16(q: *const f32, k: *const u16, hd: usize) -> f32 {
    let (mut a0, mut a1, mut a2, mut a3) = (
        _mm256_setzero_ps(),
        _mm256_setzero_ps(),
        _mm256_setzero_ps(),
        _mm256_setzero_ps(),
    );
    let mut j = 0;
    while j + 32 <= hd {
        a0 = _mm256_fmadd_ps(_mm256_loadu_ps(q.add(j)), load_f16x8(k.add(j)), a0);
        a1 = _mm256_fmadd_ps(_mm256_loadu_ps(q.add(j + 8)), load_f16x8(k.add(j + 8)), a1);
        a2 = _mm256_fmadd_ps(_mm256_loadu_ps(q.add(j + 16)), load_f16x8(k.add(j + 16)), a2);
        a3 = _mm256_fmadd_ps(_mm256_loadu_ps(q.add(j + 24)), load_f16x8(k.add(j + 24)), a3);
        j += 32;
    }
    while j + 8 <= hd {
        a0 = _mm256_fmadd_ps(_mm256_loadu_ps(q.add(j)), load_f16x8(k.add(j)), a0);
        j += 8;
    }
    let mut sum = hsum_ps(_mm256_add_ps(_mm256_add_ps(a0, a1), _mm256_add_ps(a2, a3)));
    while j < hd {
        sum += *q.add(j) * super::super::f16_to_f32(*k.add(j));
        j += 1;
    }
    sum
}
