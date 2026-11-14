//! MXFP4 times Q8_0 dot products and their per-block integer sums (AVX2 and AVX-VNNI).

use super::{
    __m256, __m256i, _mm_set1_epi8, _mm256_add_ps, _mm256_cvtepi32_ps, _mm256_dpbusd_avx_epi32, _mm256_fmadd_ps,
    _mm256_loadu_si256, _mm256_set1_epi16, _mm256_set1_ps, _mm256_setzero_ps, _mm256_setzero_si256, _mm256_sign_epi8,
    MXFP4_BYTES, Q8_0_BYTES, block_p32_avx2, e8m0_half, half_to_f32, hsum_epi32, hsum_ps, mx_table, mx_values,
};

#[inline]
#[target_feature(enable = "avx2,avxvnni")]
pub(super) unsafe fn block_p32_vnni(q4: __m256i, q8: *const u8) -> __m256i {
    let q8 = _mm256_loadu_si256(q8 as *const __m256i);
    _mm256_dpbusd_avx_epi32(
        _mm256_setzero_si256(),
        _mm256_sign_epi8(q4, q4),
        _mm256_sign_epi8(q8, q4),
    )
}

#[target_feature(enable = "avx2,fma,f16c")]
pub unsafe fn dot_mxfp4_q8_0_avx2(x: &[u8], y: &[u8]) -> f32 {
    let nb = x.len() / MXFP4_BYTES;
    let (table, low, ones) = (mx_table(), _mm_set1_epi8(0x0F), _mm256_set1_epi16(1));
    let (mut acc0, mut acc1) = (_mm256_setzero_ps(), _mm256_setzero_ps());
    let mut ib = 0;
    let (xp, yp) = (x.as_ptr(), y.as_ptr());
    while ib + 2 <= nb {
        let (x0, y0) = (xp.add(ib * MXFP4_BYTES), yp.add(ib * Q8_0_BYTES));
        let (x1, y1) = (x0.add(MXFP4_BYTES), y0.add(Q8_0_BYTES));
        let p0 = block_p32_avx2(mx_values(x0, table, low), y0.add(2), ones);
        let p1 = block_p32_avx2(mx_values(x1, table, low), y1.add(2), ones);
        let s0 = half_to_f32(y0) * e8m0_half(*x0);
        let s1 = half_to_f32(y1) * e8m0_half(*x1);
        acc0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p0), _mm256_set1_ps(s0), acc0);
        acc1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p1), _mm256_set1_ps(s1), acc1);
        ib += 2;
    }
    while ib < nb {
        let (xb, yb) = (xp.add(ib * MXFP4_BYTES), yp.add(ib * Q8_0_BYTES));
        let p = block_p32_avx2(mx_values(xb, table, low), yb.add(2), ones);
        let s = half_to_f32(yb) * e8m0_half(*xb);
        acc0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p), _mm256_set1_ps(s), acc0);
        ib += 1;
    }
    hsum_ps(_mm256_add_ps(acc0, acc1))
}

#[target_feature(enable = "avx2")]
pub unsafe fn mxfp4_q8_0_isums_avx2(x: &[u8], y: &[u8], out: &mut [i32]) {
    let (table, low, ones) = (mx_table(), _mm_set1_epi8(0x0F), _mm256_set1_epi16(1));
    for (ib, o) in out.iter_mut().enumerate() {
        let (xb, yb) = (x.as_ptr().add(ib * MXFP4_BYTES), y.as_ptr().add(ib * Q8_0_BYTES));
        *o = hsum_epi32(block_p32_avx2(mx_values(xb, table, low), yb.add(2), ones));
    }
}

#[target_feature(enable = "avx2,fma,f16c,avxvnni")]
pub unsafe fn dot_mxfp4_q8_0_avxvnni(x: &[u8], y: &[u8]) -> f32 {
    let nb = x.len() / MXFP4_BYTES;
    let (table, low) = (mx_table(), _mm_set1_epi8(0x0F));
    let (mut acc0, mut acc1) = (_mm256_setzero_ps(), _mm256_setzero_ps());
    let mut ib = 0;
    let (xp, yp) = (x.as_ptr(), y.as_ptr());
    while ib + 2 <= nb {
        let (x0, y0) = (xp.add(ib * MXFP4_BYTES), yp.add(ib * Q8_0_BYTES));
        let (x1, y1) = (x0.add(MXFP4_BYTES), y0.add(Q8_0_BYTES));
        let p0 = block_p32_vnni(mx_values(x0, table, low), y0.add(2));
        let p1 = block_p32_vnni(mx_values(x1, table, low), y1.add(2));
        let s0 = half_to_f32(y0) * e8m0_half(*x0);
        let s1 = half_to_f32(y1) * e8m0_half(*x1);
        acc0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p0), _mm256_set1_ps(s0), acc0);
        acc1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p1), _mm256_set1_ps(s1), acc1);
        ib += 2;
    }
    while ib < nb {
        let (xb, yb) = (xp.add(ib * MXFP4_BYTES), yp.add(ib * Q8_0_BYTES));
        let p = block_p32_vnni(mx_values(xb, table, low), yb.add(2));
        let s = half_to_f32(yb) * e8m0_half(*xb);
        acc0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p), _mm256_set1_ps(s), acc0);
        ib += 1;
    }
    hsum_ps(_mm256_add_ps(acc0, acc1))
}

#[target_feature(enable = "avx2,avxvnni")]
pub unsafe fn mxfp4_q8_0_isums_avxvnni(x: &[u8], y: &[u8], out: &mut [i32]) {
    let (table, low) = (mx_table(), _mm_set1_epi8(0x0F));
    for (ib, o) in out.iter_mut().enumerate() {
        let (xb, yb) = (x.as_ptr().add(ib * MXFP4_BYTES), y.as_ptr().add(ib * Q8_0_BYTES));
        *o = hsum_epi32(block_p32_vnni(mx_values(xb, table, low), yb.add(2)));
    }
}

// ---- MXFP4 x "q8r" layout: four blocks and four accumulators per iteration ----

/// Two blocks and two accumulators per iteration (the first "q8r" kernel).
#[target_feature(enable = "avx2,fma")]
pub unsafe fn dot_mxfp4_q8r_avx2(x: &[u8], ys: &[f32], yq: &[i8]) -> f32 {
    let nb = x.len() / MXFP4_BYTES;
    let (table, low, ones) = (mx_table(), _mm_set1_epi8(0x0F), _mm256_set1_epi16(1));
    let (mut acc0, mut acc1) = (_mm256_setzero_ps(), _mm256_setzero_ps());
    let (xp, qp) = (x.as_ptr(), yq.as_ptr() as *const u8);
    let mut ib = 0;
    while ib + 2 <= nb {
        let (x0, x1) = (xp.add(ib * MXFP4_BYTES), xp.add((ib + 1) * MXFP4_BYTES));
        let p0 = block_p32_avx2(mx_values(x0, table, low), qp.add(ib * 32), ones);
        let p1 = block_p32_avx2(mx_values(x1, table, low), qp.add(ib * 32 + 32), ones);
        acc0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p0), _mm256_set1_ps(ys[ib] * e8m0_half(*x0)), acc0);
        acc1 = _mm256_fmadd_ps(
            _mm256_cvtepi32_ps(p1),
            _mm256_set1_ps(ys[ib + 1] * e8m0_half(*x1)),
            acc1,
        );
        ib += 2;
    }
    while ib < nb {
        let xb = xp.add(ib * MXFP4_BYTES);
        let p = block_p32_avx2(mx_values(xb, table, low), qp.add(ib * 32), ones);
        acc0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p), _mm256_set1_ps(ys[ib] * e8m0_half(*xb)), acc0);
        ib += 1;
    }
    hsum_ps(_mm256_add_ps(acc0, acc1))
}

/// `acc + p * (y * e8m0_half(*scale))` for the eight lane sums `p` of one block and its E8M0 scale byte at `scale`.
#[inline]
#[target_feature(enable = "avx2,fma")]
pub(super) unsafe fn mxfp4_scaled_fma(p: __m256i, y: f32, scale: *const u8, acc: __m256) -> __m256 {
    _mm256_fmadd_ps(_mm256_cvtepi32_ps(p), _mm256_set1_ps(y * e8m0_half(*scale)), acc)
}

#[target_feature(enable = "avx2,fma")]
pub unsafe fn dot_mxfp4_q8r4_avx2(x: &[u8], ys: &[f32], yq: &[i8]) -> f32 {
    let nb = x.len() / MXFP4_BYTES;
    let (table, low, ones) = (mx_table(), _mm_set1_epi8(0x0F), _mm256_set1_epi16(1));
    let z = _mm256_setzero_ps();
    let (mut a0, mut a1, mut a2, mut a3) = (z, z, z, z);
    let (xp, qp) = (x.as_ptr(), yq.as_ptr() as *const u8);
    let mut ib = 0;
    while ib + 4 <= nb {
        let xb = xp.add(ib * MXFP4_BYTES);
        let q = qp.add(ib * 32);
        let p0 = block_p32_avx2(mx_values(xb, table, low), q, ones);
        let p1 = block_p32_avx2(mx_values(xb.add(17), table, low), q.add(32), ones);
        let p2 = block_p32_avx2(mx_values(xb.add(34), table, low), q.add(64), ones);
        let p3 = block_p32_avx2(mx_values(xb.add(51), table, low), q.add(96), ones);
        a0 = mxfp4_scaled_fma(p0, ys[ib], xb, a0);
        a1 = mxfp4_scaled_fma(p1, ys[ib + 1], xb.add(17), a1);
        a2 = mxfp4_scaled_fma(p2, ys[ib + 2], xb.add(34), a2);
        a3 = mxfp4_scaled_fma(p3, ys[ib + 3], xb.add(51), a3);
        ib += 4;
    }
    while ib < nb {
        let xb = xp.add(ib * MXFP4_BYTES);
        let p = block_p32_avx2(mx_values(xb, table, low), qp.add(ib * 32), ones);
        a0 = mxfp4_scaled_fma(p, ys[ib], xb, a0);
        ib += 1;
    }
    hsum_ps(_mm256_add_ps(_mm256_add_ps(a0, a1), _mm256_add_ps(a2, a3)))
}
