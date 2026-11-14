//! Q8_0 times Q8_0 dot products, the q8r4 MXFP4 dot and the AVX2 MXFP4 tile.

use super::{
    __m128i, __m256i, _mm_loadu_si128, _mm_set1_epi8, _mm_xor_si128, _mm256_add_ps, _mm256_cvtepi32_ps,
    _mm256_dpbusd_avx_epi32, _mm256_fmadd_ps, _mm256_loadu_si256, _mm256_madd_epi16, _mm256_maddubs_epi16,
    _mm256_set_m128i, _mm256_set1_epi16, _mm256_set1_ps, _mm256_setzero_ps, _mm256_setzero_si256, _mm256_sign_epi8,
    ActRef, KVALUES_MXFP4, MXFP4_BYTES, Q8_0_BYTES, block_p32_vnni, e8m0_half, half_to_f32, hsum_epi32, hsum_ps,
    mx_table, mx_values, mxfp4_scaled_fma,
};

#[target_feature(enable = "avx2,fma,avxvnni")]
pub unsafe fn dot_mxfp4_q8r4_avxvnni(x: &[u8], ys: &[f32], yq: &[i8]) -> f32 {
    let nb = x.len() / MXFP4_BYTES;
    let (table, low) = (mx_table(), _mm_set1_epi8(0x0F));
    let z = _mm256_setzero_ps();
    let (mut a0, mut a1, mut a2, mut a3) = (z, z, z, z);
    let (xp, qp) = (x.as_ptr(), yq.as_ptr() as *const u8);
    let mut ib = 0;
    while ib + 4 <= nb {
        let xb = xp.add(ib * MXFP4_BYTES);
        let q = qp.add(ib * 32);
        let p0 = block_p32_vnni(mx_values(xb, table, low), q);
        let p1 = block_p32_vnni(mx_values(xb.add(17), table, low), q.add(32));
        let p2 = block_p32_vnni(mx_values(xb.add(34), table, low), q.add(64));
        let p3 = block_p32_vnni(mx_values(xb.add(51), table, low), q.add(96));
        a0 = mxfp4_scaled_fma(p0, ys[ib], xb, a0);
        a1 = mxfp4_scaled_fma(p1, ys[ib + 1], xb.add(17), a1);
        a2 = mxfp4_scaled_fma(p2, ys[ib + 2], xb.add(34), a2);
        a3 = mxfp4_scaled_fma(p3, ys[ib + 3], xb.add(51), a3);
        ib += 4;
    }
    while ib < nb {
        let xb = xp.add(ib * MXFP4_BYTES);
        let p = block_p32_vnni(mx_values(xb, table, low), qp.add(ib * 32));
        a0 = mxfp4_scaled_fma(p, ys[ib], xb, a0);
        ib += 1;
    }
    hsum_ps(_mm256_add_ps(_mm256_add_ps(a0, a1), _mm256_add_ps(a2, a3)))
}

// ---- Q8_0 ----

#[inline]
#[target_feature(enable = "avx2")]
pub(super) unsafe fn q8_p32_avx2(a: *const u8, b: *const u8, ones: __m256i) -> __m256i {
    let a = _mm256_loadu_si256(a.add(2) as *const __m256i);
    let b = _mm256_loadu_si256(b.add(2) as *const __m256i);
    let p16 = _mm256_maddubs_epi16(_mm256_sign_epi8(a, a), _mm256_sign_epi8(b, a));
    _mm256_madd_epi16(p16, ones)
}

#[inline]
#[target_feature(enable = "avx2,avxvnni")]
pub(super) unsafe fn q8_p32_vnni(a: *const u8, b: *const u8) -> __m256i {
    let a = _mm256_loadu_si256(a.add(2) as *const __m256i);
    let b = _mm256_loadu_si256(b.add(2) as *const __m256i);
    _mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), _mm256_sign_epi8(a, a), _mm256_sign_epi8(b, a))
}

#[target_feature(enable = "avx2,fma,f16c")]
pub unsafe fn dot_q8_0_q8_0_avx2(x: &[u8], y: &[u8]) -> f32 {
    let nb = x.len() / Q8_0_BYTES;
    let ones = _mm256_set1_epi16(1);
    let (mut acc0, mut acc1) = (_mm256_setzero_ps(), _mm256_setzero_ps());
    let (xp, yp) = (x.as_ptr(), y.as_ptr());
    let mut ib = 0;
    while ib + 2 <= nb {
        let (x0, y0) = (xp.add(ib * Q8_0_BYTES), yp.add(ib * Q8_0_BYTES));
        let (x1, y1) = (x0.add(Q8_0_BYTES), y0.add(Q8_0_BYTES));
        let p0 = q8_p32_avx2(x0, y0, ones);
        let p1 = q8_p32_avx2(x1, y1, ones);
        let s0 = half_to_f32(x0) * half_to_f32(y0);
        let s1 = half_to_f32(x1) * half_to_f32(y1);
        acc0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p0), _mm256_set1_ps(s0), acc0);
        acc1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p1), _mm256_set1_ps(s1), acc1);
        ib += 2;
    }
    while ib < nb {
        let (xb, yb) = (xp.add(ib * Q8_0_BYTES), yp.add(ib * Q8_0_BYTES));
        let s = half_to_f32(xb) * half_to_f32(yb);
        acc0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(q8_p32_avx2(xb, yb, ones)), _mm256_set1_ps(s), acc0);
        ib += 1;
    }
    hsum_ps(_mm256_add_ps(acc0, acc1))
}

#[target_feature(enable = "avx2")]
pub unsafe fn q8_0_q8_0_isums_avx2(x: &[u8], y: &[u8], out: &mut [i32]) {
    let ones = _mm256_set1_epi16(1);
    for (ib, o) in out.iter_mut().enumerate() {
        *o = hsum_epi32(q8_p32_avx2(
            x.as_ptr().add(ib * Q8_0_BYTES),
            y.as_ptr().add(ib * Q8_0_BYTES),
            ones,
        ));
    }
}

#[target_feature(enable = "avx2,fma,f16c,avxvnni")]
pub unsafe fn dot_q8_0_q8_0_avxvnni(x: &[u8], y: &[u8]) -> f32 {
    let nb = x.len() / Q8_0_BYTES;
    let (mut acc0, mut acc1) = (_mm256_setzero_ps(), _mm256_setzero_ps());
    let (xp, yp) = (x.as_ptr(), y.as_ptr());
    let mut ib = 0;
    while ib + 2 <= nb {
        let (x0, y0) = (xp.add(ib * Q8_0_BYTES), yp.add(ib * Q8_0_BYTES));
        let (x1, y1) = (x0.add(Q8_0_BYTES), y0.add(Q8_0_BYTES));
        let p0 = q8_p32_vnni(x0, y0);
        let p1 = q8_p32_vnni(x1, y1);
        let s0 = half_to_f32(x0) * half_to_f32(y0);
        let s1 = half_to_f32(x1) * half_to_f32(y1);
        acc0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p0), _mm256_set1_ps(s0), acc0);
        acc1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p1), _mm256_set1_ps(s1), acc1);
        ib += 2;
    }
    while ib < nb {
        let (xb, yb) = (xp.add(ib * Q8_0_BYTES), yp.add(ib * Q8_0_BYTES));
        let s = half_to_f32(xb) * half_to_f32(yb);
        acc0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(q8_p32_vnni(xb, yb)), _mm256_set1_ps(s), acc0);
        ib += 1;
    }
    hsum_ps(_mm256_add_ps(acc0, acc1))
}

#[target_feature(enable = "avx2,avxvnni")]
pub unsafe fn q8_0_q8_0_isums_avxvnni(x: &[u8], y: &[u8], out: &mut [i32]) {
    for (ib, o) in out.iter_mut().enumerate() {
        *o = hsum_epi32(q8_p32_vnni(
            x.as_ptr().add(ib * Q8_0_BYTES),
            y.as_ptr().add(ib * Q8_0_BYTES),
        ));
    }
}

/// MXFP4 value table with every entry biased by 128 (as unsigned bytes).
#[inline]
#[target_feature(enable = "avx2")]
pub(super) unsafe fn mx_table_biased() -> __m256i {
    let t = _mm_xor_si128(
        _mm_loadu_si128(KVALUES_MXFP4.as_ptr() as *const __m128i),
        _mm_set1_epi8(-128),
    );
    _mm256_set_m128i(t, t)
}

/// MXFP4 rows against activations, AVX2. `x[r]` holds `nb` 17-byte blocks; `out[r * A + a]`.
#[inline]
#[target_feature(enable = "avx2,fma")]
pub(super) unsafe fn mxfp4_tile_avx2<const R: usize, const A: usize>(
    x: [&[u8]; R],
    acts: [&ActRef; A],
    out: &mut [f32],
) {
    let nb = x[0].len() / MXFP4_BYTES;
    let (table, low, ones) = (mx_table(), _mm_set1_epi8(0x0F), _mm256_set1_epi16(1));
    let mut acc = [[_mm256_setzero_ps(); A]; R];
    for ib in 0..nb {
        for r in 0..R {
            let xb = x[r].as_ptr().add(ib * MXFP4_BYTES);
            let w = mx_values(xb, table, low);
            let wabs = _mm256_sign_epi8(w, w);
            let e = e8m0_half(*xb);
            for a in 0..A {
                let xv = _mm256_loadu_si256(acts[a].quants.as_ptr().add(ib * 32) as *const __m256i);
                let p16 = _mm256_maddubs_epi16(wabs, _mm256_sign_epi8(xv, w));
                let p = _mm256_madd_epi16(p16, ones);
                let s = *acts[a].scales.get_unchecked(ib) * e;
                acc[r][a] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p), _mm256_set1_ps(s), acc[r][a]);
            }
        }
    }
    for r in 0..R {
        for a in 0..A {
            out[r * A + a] = hsum_ps(acc[r][a]);
        }
    }
}
