//! Attention over f16 caches, SwiGLU, f16 conversion and the softmax exponent sum.

#[allow(unused_imports)]
use super::*;

#[target_feature(enable = "avx2,fma,f16c")]
pub unsafe fn attn_scores_f16_avx2(
    q: &[f32],
    heads: usize,
    keys: &[u16],
    stride: usize,
    n: usize,
    scale: f32,
    out: &mut [f32],
) {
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

#[target_feature(enable = "avx2,fma,f16c")]
pub unsafe fn attn_weighted_sum_f16_avx2(
    weights: &[f32],
    heads: usize,
    n: usize,
    values: &[u16],
    stride: usize,
    out: &mut [f32],
) {
    let hd = out.len() / heads;
    out.fill(0.0);
    let mut col = 0;
    while col + 8 <= hd {
        let width = (hd - col).min(64) / 8 * 8;
        let vectors = width / 8;
        let mut first = 0;
        while first < n {
            let block = (n - first).min(super::super::ATTN_BLOCK);
            for g in 0..heads {
                let dst = out.as_mut_ptr().add(g * hd + col);
                let mut acc = [_mm256_setzero_ps(); 8];
                for (v, a) in acc.iter_mut().enumerate().take(vectors) {
                    *a = _mm256_loadu_ps(dst.add(v * 8));
                }
                for i in first..first + block {
                    let wv = _mm256_set1_ps(*weights.get_unchecked(g * n + i));
                    let row = values.as_ptr().add(i * stride + col);
                    for (v, a) in acc.iter_mut().enumerate().take(vectors) {
                        *a = _mm256_fmadd_ps(wv, load_f16x8(row.add(v * 8)), *a);
                    }
                }
                for (v, a) in acc.iter().enumerate().take(vectors) {
                    _mm256_storeu_ps(dst.add(v * 8), *a);
                }
            }
            first += block;
        }
        col += width;
    }
    while col < hd {
        for g in 0..heads {
            let mut sum = 0.0f32;
            for i in 0..n {
                sum += *weights.get_unchecked(g * n + i)
                    * super::super::f16_to_f32(*values.get_unchecked(i * stride + col));
            }
            out[g * hd + col] = sum;
        }
        col += 1;
    }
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
