//! Activation quantization to Q8_0 blocks (AVX2).

#[allow(unused_imports)]
use super::*;

/// AVX2 Q8_0 activation quantizer; bit-identical to the portable one.
#[target_feature(enable = "avx2,fma,f16c")]
pub unsafe fn quantize_q8_0_avx2(x: &[f32], out: &mut [u8]) {
    let nb = x.len() / 32;
    let sign_mask = _mm256_set1_ps(-0.0);
    let lane_fix = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
    let floor127 = _mm256_set1_epi8(-127);
    for ib in 0..nb {
        let xb = x.as_ptr().add(ib * 32);
        let yb = out.as_mut_ptr().add(ib * Q8_0_BYTES);
        let v0 = _mm256_loadu_ps(xb);
        let v1 = _mm256_loadu_ps(xb.add(8));
        let v2 = _mm256_loadu_ps(xb.add(16));
        let v3 = _mm256_loadu_ps(xb.add(24));
        let amax_v = _mm256_max_ps(
            _mm256_max_ps(_mm256_andnot_ps(sign_mask, v0), _mm256_andnot_ps(sign_mask, v1)),
            _mm256_max_ps(_mm256_andnot_ps(sign_mask, v2), _mm256_andnot_ps(sign_mask, v3)),
        );
        let mut m4 = _mm_max_ps(_mm256_extractf128_ps::<1>(amax_v), _mm256_castps256_ps128(amax_v));
        m4 = _mm_max_ps(m4, _mm_movehl_ps(m4, m4));
        m4 = _mm_max_ss(m4, _mm_movehdup_ps(m4));
        let amax = _mm_cvtss_f32(m4);
        let d = amax / 127.0;
        let id = if d != 0.0 { 1.0 / d } else { 0.0 };
        let dh = cvt_f32_f16(d).to_le_bytes();
        *yb = dh[0];
        *yb.add(1) = dh[1];
        let mul = _mm256_set1_ps(id);
        const MODE: i32 = _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC;
        let i0 = _mm256_cvtps_epi32(_mm256_round_ps::<MODE>(_mm256_mul_ps(v0, mul)));
        let i1 = _mm256_cvtps_epi32(_mm256_round_ps::<MODE>(_mm256_mul_ps(v1, mul)));
        let i2 = _mm256_cvtps_epi32(_mm256_round_ps::<MODE>(_mm256_mul_ps(v2, mul)));
        let i3 = _mm256_cvtps_epi32(_mm256_round_ps::<MODE>(_mm256_mul_ps(v3, mul)));
        let p01 = _mm256_packs_epi32(i0, i1);
        let p23 = _mm256_packs_epi32(i2, i3);
        let mut q = _mm256_packs_epi16(p01, p23);
        q = _mm256_permutevar8x32_epi32(q, lane_fix);
        q = _mm256_max_epi8(q, floor127);
        _mm256_storeu_si256(yb.add(2) as *mut __m256i, q);
    }
}
