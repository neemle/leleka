//! Tile kernels over several rows and activations at once, and the multi-activation reduction.

use super::{
    __m256, __m256i, _mm_set1_epi8, _mm256_add_ps, _mm256_cvtepi32_ps, _mm256_dpbusd_avx_epi32, _mm256_fmadd_ps,
    _mm256_loadu_ps, _mm256_loadu_si256, _mm256_madd_epi16, _mm256_maddubs_epi16, _mm256_mul_ps, _mm256_set1_epi8,
    _mm256_set1_epi16, _mm256_set1_ps, _mm256_setzero_ps, _mm256_setzero_si256, _mm256_sign_epi8, _mm256_xor_si256,
    ActRef, MXFP4_BYTES, Q8_0_BYTES, e8m0_half, half_to_f32, hsum_ps, mx_table_biased, mx_values, mxfp4_tile_avx2,
};

/// MXFP4 rows against activations, AVX-VNNI with unsigned weights.
#[inline]
#[target_feature(enable = "avx2,fma,avxvnni")]
pub(super) unsafe fn mxfp4_tile_avxvnni<const R: usize, const A: usize>(
    x: [&[u8]; R],
    acts: [&ActRef; A],
    out: &mut [f32],
) {
    let nb = x[0].len() / MXFP4_BYTES;
    let (table, low) = (mx_table_biased(), _mm_set1_epi8(0x0F));
    let mut acc = [[_mm256_setzero_ps(); A]; R];
    for ib in 0..nb {
        for r in 0..R {
            let xb = x[r].as_ptr().add(ib * MXFP4_BYTES);
            let w = mx_values(xb, table, low);
            let ev = _mm256_set1_ps(e8m0_half(*xb));
            for a in 0..A {
                let xv = _mm256_loadu_si256(acts[a].quants.as_ptr().add(ib * 32) as *const __m256i);
                let init = _mm256_loadu_si256(acts[a].corr.as_ptr().add(ib * 8) as *const __m256i);
                let p = _mm256_dpbusd_avx_epi32(init, w, xv);
                let s = _mm256_mul_ps(ev, _mm256_loadu_ps(acts[a].scales_bcast.as_ptr().add(ib * 8)));
                acc[r][a] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p), s, acc[r][a]);
            }
        }
    }
    for r in 0..R {
        for a in 0..A {
            out[r * A + a] = hsum_ps(acc[r][a]);
        }
    }
}

/// Q8_0 rows (34-byte blocks with a half scale) against activations, AVX2.
#[inline]
#[target_feature(enable = "avx2,fma,f16c")]
pub(super) unsafe fn q8_tile_avx2<const R: usize, const A: usize>(x: [&[u8]; R], acts: [&ActRef; A], out: &mut [f32]) {
    let nb = x[0].len() / Q8_0_BYTES;
    let ones = _mm256_set1_epi16(1);
    let mut acc = [[_mm256_setzero_ps(); A]; R];
    for ib in 0..nb {
        for r in 0..R {
            let xb = x[r].as_ptr().add(ib * Q8_0_BYTES);
            let w = _mm256_loadu_si256(xb.add(2) as *const __m256i);
            let wabs = _mm256_sign_epi8(w, w);
            let d = half_to_f32(xb);
            for a in 0..A {
                let xv = _mm256_loadu_si256(acts[a].quants.as_ptr().add(ib * 32) as *const __m256i);
                let p16 = _mm256_maddubs_epi16(wabs, _mm256_sign_epi8(xv, w));
                let p = _mm256_madd_epi16(p16, ones);
                let s = *acts[a].scales.get_unchecked(ib) * d;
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

/// Q8_0 rows against activations, AVX-VNNI with unsigned weights (`w ^ 0x80`).
#[inline]
#[target_feature(enable = "avx2,fma,f16c,avxvnni")]
pub(super) unsafe fn q8_tile_avxvnni<const R: usize, const A: usize>(
    x: [&[u8]; R],
    acts: [&ActRef; A],
    out: &mut [f32],
) {
    let nb = x[0].len() / Q8_0_BYTES;
    let flip = _mm256_set1_epi8(-128);
    let mut acc = [[_mm256_setzero_ps(); A]; R];
    for ib in 0..nb {
        for r in 0..R {
            let xb = x[r].as_ptr().add(ib * Q8_0_BYTES);
            let w = _mm256_xor_si256(_mm256_loadu_si256(xb.add(2) as *const __m256i), flip);
            let dv = _mm256_set1_ps(half_to_f32(xb));
            for a in 0..A {
                let xv = _mm256_loadu_si256(acts[a].quants.as_ptr().add(ib * 32) as *const __m256i);
                let init = _mm256_loadu_si256(acts[a].corr.as_ptr().add(ib * 8) as *const __m256i);
                let p = _mm256_dpbusd_avx_epi32(init, w, xv);
                let s = _mm256_mul_ps(dv, _mm256_loadu_ps(acts[a].scales_bcast.as_ptr().add(ib * 8)));
                acc[r][a] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p), s, acc[r][a]);
            }
        }
    }
    for r in 0..R {
        for a in 0..A {
            out[r * A + a] = hsum_ps(acc[r][a]);
        }
    }
}

/// Slice of exactly `N` references to an array (the shape was checked by the caller).
#[inline(always)]
pub(super) fn conv<T, const N: usize>(s: &[T]) -> [&T; N] {
    std::array::from_fn(|i| &s[i])
}

/// Slice of exactly `N` slices to an array (the shape was checked by the caller).
#[inline(always)]
pub(super) fn conv_rows<'a, const N: usize>(s: &[&'a [u8]]) -> [&'a [u8]; N] {
    std::array::from_fn(|i| s[i])
}

/// MXFP4 tile of `x.len()` rows by `acts.len()` activations (each in `1..=TILE_MAX`).
#[target_feature(enable = "avx2,fma")]
pub unsafe fn mxfp4_q8r_tile_avx2(x: &[&[u8]], acts: &[ActRef], out: &mut [f32]) {
    tile_shapes!(mxfp4_tile_avx2, x, acts, out)
}

/// As [`mxfp4_q8r_tile_avx2`] with AVX-VNNI.
#[target_feature(enable = "avx2,fma,avxvnni")]
pub unsafe fn mxfp4_q8r_tile_avxvnni(x: &[&[u8]], acts: &[ActRef], out: &mut [f32]) {
    tile_shapes!(mxfp4_tile_avxvnni, x, acts, out)
}

/// Q8_0 tile of `x.len()` rows by `acts.len()` activations (each in `1..=TILE_MAX`).
#[target_feature(enable = "avx2,fma,f16c")]
pub unsafe fn q8_q8r_tile_avx2(x: &[&[u8]], acts: &[ActRef], out: &mut [f32]) {
    tile_shapes!(q8_tile_avx2, x, acts, out)
}

/// As [`q8_q8r_tile_avx2`] with AVX-VNNI.
#[target_feature(enable = "avx2,fma,f16c,avxvnni")]
pub unsafe fn q8_q8r_tile_avxvnni(x: &[&[u8]], acts: &[ActRef], out: &mut [f32]) {
    tile_shapes!(q8_tile_avxvnni, x, acts, out)
}

/// `|w| * sign(q, w)` summed in groups of four products per lane, as `block_p32_avx2` does.
#[inline]
#[target_feature(enable = "avx2")]
pub(super) unsafe fn decoded_p32_avx2(wabs: __m256i, w: __m256i, q: *const u8) -> __m256i {
    let q = _mm256_loadu_si256(q as *const __m256i);
    let p16 = _mm256_maddubs_epi16(wabs, _mm256_sign_epi8(q, w));
    _mm256_madd_epi16(p16, _mm256_set1_epi16(1))
}

/// As [`decoded_p32_avx2`] with one `vpdpbusd`, as `block_p32_vnni` does.
#[inline]
#[target_feature(enable = "avx2,avxvnni")]
pub(super) unsafe fn decoded_p32_vnni(wabs: __m256i, w: __m256i, q: *const u8) -> __m256i {
    let q = _mm256_loadu_si256(q as *const __m256i);
    _mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), wabs, _mm256_sign_epi8(q, w))
}

/// The final reduction of the one-activation kernels: `(a0 + a1) + (a2 + a3)` for four
/// accumulators, `a0 + a1` for two, then the horizontal sum.
#[inline]
#[target_feature(enable = "avx")]
pub(super) unsafe fn multi_reduce<const G: usize>(g: &[__m256; G]) -> f32 {
    if G == 4 {
        hsum_ps(_mm256_add_ps(_mm256_add_ps(g[0], g[1]), _mm256_add_ps(g[2], g[3])))
    } else {
        hsum_ps(_mm256_add_ps(g[0], g[1]))
    }
}
