//! Attention over f16 caches, SwiGLU, f16 conversion and the softmax exponent sum.

use super::{
    __m128i, _MM_FROUND_TO_NEAREST_INT, _mm_loadu_si128, _mm_storeu_si128, _mm256_add_ps, _mm256_cvtph_ps,
    _mm256_cvtps_ph, _mm256_div_ps, _mm256_fmadd_ps, _mm256_loadu_ps, _mm256_max_ps, _mm256_min_ps, _mm256_mul_ps,
    _mm256_set1_ps, _mm256_setzero_ps, _mm256_storeu_ps, _mm256_sub_ps, AttnShape, ScoreSpec, WeightedSum,
    attn_dot_f16, cvt_f32_f16, exp256, hsum_ps, load_f16x8,
};

#[target_feature(enable = "avx2,fma,f16c")]
pub unsafe fn attn_scores_f16_avx2(q: &[f32], keys: &[u16], spec: ScoreSpec, out: &mut [f32]) {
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
                *out.get_unchecked_mut(g * n + i) = attn_dot_f16(query, keys.as_ptr().add(i * stride), hd) * scale;
            }
        }
        first += block;
    }
}

/// One head over one block of positions for the column chunk at `col`: the eight accumulators start from `dst`,
/// take every position of the block in order and are stored back.
#[inline]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn weighted_sum_f16_head_block(
    ws: &WeightedSum<u16>,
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
            *a = _mm256_fmadd_ps(wv, load_f16x8(row.add(v * 8)), *a);
        }
    }
    for (v, a) in acc.iter().enumerate().take(vectors) {
        _mm256_storeu_ps(dst.add(v * 8), *a);
    }
}

/// The columns left over when `hd` is not a multiple of 8, one scalar sum per head and column.
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn weighted_sum_f16_left_over_columns(ws: &WeightedSum<u16>, heads: usize, out: &mut [f32], mut col: usize) {
    while col < ws.hd {
        for g in 0..heads {
            let mut sum = 0.0f32;
            for i in 0..ws.n {
                sum += *ws.weights.get_unchecked(g * ws.n + i)
                    * super::super::f16_to_f32(*ws.values.get_unchecked(i * ws.stride + col));
            }
            out[g * ws.hd + col] = sum;
        }
        col += 1;
    }
}

/// All positions, in blocks, and all heads for the column chunk of `width` floats at `col`.
#[inline]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn weighted_sum_f16_column_chunk(
    ws: &WeightedSum<u16>,
    heads: usize,
    out: &mut [f32],
    (col, width): (usize, usize),
) {
    let mut first = 0;
    while first < ws.n {
        let block = (ws.n - first).min(super::super::ATTN_BLOCK);
        for g in 0..heads {
            let dst = out.as_mut_ptr().add(g * ws.hd + col);
            weighted_sum_f16_head_block(ws, dst, (g, col), (first, block, width / 8));
        }
        first += block;
    }
}

#[target_feature(enable = "avx2,fma,f16c")]
pub unsafe fn attn_weighted_sum_f16_avx2(
    weights: &[f32],
    values: &[u16],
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
    let mut col = 0;
    while col + 8 <= hd {
        let width = (hd - col).min(64) / 8 * 8;
        weighted_sum_f16_column_chunk(&ws, heads, out, (col, width));
        col += width;
    }
    weighted_sum_f16_left_over_columns(&ws, heads, out, col);
}

/// Converts floats to half bit patterns with F16C (round to nearest even); `dst.len() == src.len()`.
#[target_feature(enable = "avx2,f16c")]
pub unsafe fn f32_to_f16_slice_avx2(src: &[f32], dst: &mut [u16]) {
    let mut i = 0;
    while i + 8 <= src.len() {
        let h = _mm256_cvtps_ph::<{ _MM_FROUND_TO_NEAREST_INT }>(_mm256_loadu_ps(src.as_ptr().add(i)));
        _mm_storeu_si128(dst.as_mut_ptr().add(i) as *mut __m128i, h);
        i += 8;
    }
    while i < src.len() {
        dst[i] = cvt_f32_f16(src[i]);
        i += 1;
    }
}

/// Converts half bit patterns to floats with F16C; `dst.len() == src.len()`.
#[target_feature(enable = "avx2,f16c")]
pub unsafe fn f16_to_f32_slice_avx2(src: &[u16], dst: &mut [f32]) {
    let mut i = 0;
    while i + 8 <= src.len() {
        let h = _mm_loadu_si128(src.as_ptr().add(i) as *const __m128i);
        _mm256_storeu_ps(dst.as_mut_ptr().add(i), _mm256_cvtph_ps(h));
        i += 8;
    }
    while i < src.len() {
        dst[i] = super::super::f16_to_f32(src[i]);
        i += 1;
    }
}

#[target_feature(enable = "avx2,fma")]
pub unsafe fn swiglu_oai_avx2(gate: &[f32], up: &[f32], alpha: f32, limit: f32, out: &mut [f32]) {
    let n = out.len().min(gate.len()).min(up.len());
    let (lim, nlim) = (_mm256_set1_ps(limit), _mm256_set1_ps(-limit));
    let (neg_alpha, one) = (_mm256_set1_ps(-alpha), _mm256_set1_ps(1.0));
    let mut i = 0;
    while i + 8 <= n {
        let x = _mm256_min_ps(_mm256_loadu_ps(gate.as_ptr().add(i)), lim);
        let y = _mm256_min_ps(_mm256_max_ps(_mm256_loadu_ps(up.as_ptr().add(i)), nlim), lim);
        let e = exp256(_mm256_mul_ps(neg_alpha, x));
        let sigmoid = _mm256_div_ps(one, _mm256_add_ps(one, e));
        let r = _mm256_mul_ps(_mm256_mul_ps(x, sigmoid), _mm256_add_ps(one, y));
        _mm256_storeu_ps(out.as_mut_ptr().add(i), r);
        i += 8;
    }
    super::super::swiglu_oai_scalar(&gate[i..n], &up[i..n], alpha, limit, &mut out[i..n]);
}

#[target_feature(enable = "avx2,fma")]
pub unsafe fn exp_shift_sum_avx2(x: &mut [f32], max: f32) -> f32 {
    let m = _mm256_set1_ps(max);
    let mut acc = _mm256_setzero_ps();
    let mut i = 0;
    while i + 8 <= x.len() {
        let e = exp256(_mm256_sub_ps(_mm256_loadu_ps(x.as_ptr().add(i)), m));
        _mm256_storeu_ps(x.as_mut_ptr().add(i), e);
        acc = _mm256_add_ps(acc, e);
        i += 8;
    }
    let mut sum = hsum_ps(acc);
    while i < x.len() {
        x[i] = (x[i] - max).exp();
        sum += x[i];
        i += 1;
    }
    sum
}

/// Float to half with the F16C instruction (to test the portable conversion against).
#[target_feature(enable = "f16c")]
pub unsafe fn f32_to_f16_f16c(f: f32) -> u16 {
    cvt_f32_f16(f)
}
