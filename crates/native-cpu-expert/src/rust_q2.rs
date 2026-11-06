//! Original Q2_0 GGUF block path, preserving distinct AVX2 and ZMM trees.
use super::rust_simd::half;
use super::rust_types::ActQ;
use std::arch::x86_64::*;
// Bounds: for each 18-byte block b of `row`, dot256/dot512 read a.q[b*64..b*64+64], a.scale/hx[2b..2b+2] and
// row[b*18..(b+1)*18]. ActQ has 2560 q and 80 scale/hx entries, so `row.len() <= 40*18 = 720` and `a.len() <= 8` are
// required and asserted below (callers pass 720-byte gate/up rows, 180-byte down rows, or q2_rows(width <= H)).
// Gate: avx2_ok() / avx512_ok()+dq_ok(). The dot512_n helpers are called only by dot512_n after its asserts.
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn unpack(c: &[u8]) -> (__m256i, __m256i) {
    unsafe {
        let b = _mm_loadu_si128(c.as_ptr().cast());
        let m = _mm_set1_epi8(3);
        let c0 = _mm_and_si128(b, m);
        let c1 = _mm_and_si128(_mm_srli_epi16::<2>(b), m);
        let c2 = _mm_and_si128(_mm_srli_epi16::<4>(b), m);
        let c3 = _mm_and_si128(_mm_srli_epi16::<6>(b), m);
        let a0 = _mm_unpacklo_epi8(c0, c1);
        let a1 = _mm_unpacklo_epi8(c2, c3);
        let b0 = _mm_unpackhi_epi8(c0, c1);
        let b1 = _mm_unpackhi_epi8(c2, c3);
        (
            _mm256_inserti128_si256::<1>(
                _mm256_castsi128_si256(_mm_unpacklo_epi16(a0, a1)),
                _mm_unpackhi_epi16(a0, a1),
            ),
            _mm256_inserti128_si256::<1>(
                _mm256_castsi128_si256(_mm_unpacklo_epi16(b0, b1)),
                _mm_unpackhi_epi16(b0, b1),
            ),
        )
    }
}
// The weight-scale times activation-sum correction `corr += d*(hx0+hx1)` is ONE fused multiply-add (vfmadd231ss), as in
// the pinned C++ q2_avx2.cpp row_multi built by GCC with -mfma (default -ffp-contract=fast contracts it; objdump of
// q2_avx2.o shows the scalar vfmadd) and as in the AVX-512 tree's explicit `_mm512_fmadd_ps(dd,hx,corr)`. A separate
// mul+add rounds twice and differs in the last bits (STRA-324). Not contractible by rustc, hence the explicit
// `mul_add`; this function enables `fma`, so it lowers to the instruction, never to a libm call.
#[target_feature(enable = "avx2,fma,f16c")]
pub(super) unsafe fn dot256(row: &[u8], a: &[&ActQ], r: &mut [f32]) {
    unsafe {
        assert!(row.len() <= 40 * 18 && a.len() <= 8);
        let mut acc = [_mm256_setzero_ps(); 8];
        let mut corr = [0.0f32; 8];
        let ones = _mm256_set1_epi16(1);
        for (b, blk) in row.chunks_exact(18).enumerate() {
            let d = half(u16::from_le_bytes([blk[0], blk[1]]));
            let (lo, hi) = unpack(&blk[2..]);
            for (t, a) in a.iter().enumerate() {
                let q = a.q.as_ptr().add(b * 64);
                let s0 = _mm256_madd_epi16(_mm256_maddubs_epi16(lo, _mm256_loadu_si256(q.cast())), ones);
                let s1 = _mm256_madd_epi16(_mm256_maddubs_epi16(hi, _mm256_loadu_si256(q.add(32).cast())), ones);
                acc[t] = _mm256_fmadd_ps(_mm256_set1_ps(d * a.scale[2 * b]), _mm256_cvtepi32_ps(s0), acc[t]);
                acc[t] = _mm256_fmadd_ps(_mm256_set1_ps(d * a.scale[2 * b + 1]), _mm256_cvtepi32_ps(s1), acc[t]);
                corr[t] = d.mul_add(a.hx[2 * b] + a.hx[2 * b + 1], corr[t]);
            }
        }
        for (t, r) in r.iter_mut().enumerate() {
            let h = _mm_add_ps(_mm256_castps256_ps128(acc[t]), _mm256_extractf128_ps::<1>(acc[t]));
            let s = _mm_add_ps(h, _mm_movehl_ps(h, h));
            *r = _mm_cvtss_f32(_mm_add_ss(s, _mm_movehdup_ps(s))) - corr[t];
        }
    }
}
/// The Q2_0 rows specialised on the token count; the same operations in the same order per token.
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vbmi,avx512vnni,avx2,fma,f16c")]
pub(super) unsafe fn dot512(row: &[u8], a: &[&ActQ], r: &mut [f32]) {
    unsafe {
        match a.len() {
            1 => dot512_n::<1>(row, a, r),
            2 => dot512_n::<2>(row, a, r),
            3 => dot512_n::<3>(row, a, r),
            4 => dot512_n::<4>(row, a, r),
            5 => dot512_n::<5>(row, a, r),
            6 => dot512_n::<6>(row, a, r),
            7 => dot512_n::<7>(row, a, r),
            8 => dot512_n::<8>(row, a, r),
            _ => panic!("dot512: 1..=8 tokens"),
        }
    }
}
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vbmi,avx512vnni,avx2,fma,f16c")]
unsafe fn dot512_n<const N: usize>(row: &[u8], a: &[&ActQ], r: &mut [f32]) {
    unsafe {
        assert!(N <= 8 && a.len() == N && r.len() == N && row.len() <= 40 * 18);
        let mut acc = [_mm512_setzero_ps(); 8];
        let mut corr = [_mm512_setzero_ps(); 8];
        let nb = row.len() / 18;
        for b0 in (0..nb).step_by(8) {
            let n = (nb - b0).min(8);
            let (mask, dd) = group_scales(row, b0, n);
            let mut p = [_mm512_setzero_ps(); 8];
            for t in 0..N {
                (p[t], corr[t]) = token_scales(dd, mask, a[t], b0, corr[t]);
            }
            for i in 0..n {
                let (w, idx) = (block_weights(row, b0 + i), block_index(i));
                for t in 0..N {
                    acc[t] = accumulate_token(acc[t], idx, p[t], w, a[t], b0 + i);
                }
            }
        }
        for t in 0..N {
            r[t] = _mm512_reduce_add_ps(acc[t]) - _mm512_reduce_add_ps(corr[t]);
        }
    }
}
/// The FP16 weight scales of the `n` blocks from `b0` (at most 8), each in its two lanes, and the lane mask.
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vbmi,avx512vnni,avx2,fma,f16c")]
#[inline]
unsafe fn group_scales(row: &[u8], b0: usize, n: usize) -> (u16, __m512) {
    // SAFETY: dot512_n asserted row.len() <= 40 * 18, so blocks b0..b0+n lie inside `row`; `sc` holds 8 u16 (16 bytes).
    unsafe {
        let mask = if n == 8 { 0xffff } else { ((1u32 << (2 * n)) - 1) as u16 };
        let mut sc = [0u16; 8];
        for i in 0..n {
            sc[i] = u16::from_le_bytes([row[(b0 + i) * 18], row[(b0 + i) * 18 + 1]]);
        }
        let d8 = _mm512_castps256_ps512(_mm256_cvtph_ps(_mm_loadu_si128(sc.as_ptr().cast())));
        let dup = _mm512_setr_epi32(0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7);
        (mask, _mm512_maskz_mov_ps(mask, _mm512_permutexvar_ps(dup, d8)))
    }
}
/// The per-token weight-scale products of one group (`dd * a.scale`) and the updated correction chain (`dd * a.hx`).
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vbmi,avx512vnni,avx2,fma,f16c")]
#[inline]
unsafe fn token_scales(dd: __m512, mask: u16, a: &ActQ, b0: usize, corr: __m512) -> (__m512, __m512) {
    // SAFETY: masked loads read only the 2 * n scale/hx entries from 2 * b0 named by the mask, inside the 80 entries.
    unsafe {
        let p = _mm512_mul_ps(dd, _mm512_maskz_loadu_ps(mask, a.scale.as_ptr().add(2 * b0)));
        (p, _mm512_fmadd_ps(dd, _mm512_maskz_loadu_ps(mask, a.hx.as_ptr().add(2 * b0)), corr))
    }
}
/// The 64 two-bit weights of block `b` as bytes 0..=3.
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vbmi,avx512vnni,avx2,fma,f16c")]
#[inline]
unsafe fn block_weights(row: &[u8], b: usize) -> __m512i {
    // SAFETY: block `b` lies inside `row` (dot512_n asserted row.len() <= 40 * 18); the 16-byte load is its codes.
    unsafe {
        let packed = _mm_loadu_si128(row.as_ptr().add(b * 18 + 2).cast());
        let lanes = _mm512_cvtepu16_epi64(packed);
        let ctrl = _mm512_set1_epi64(0x0e0c0a0806040200);
        _mm512_and_si512(_mm512_multishift_epi64_epi8(ctrl, lanes), _mm512_set1_epi8(3))
    }
}
/// The lane selector that picks the two scale lanes of the `i`-th block of a group.
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vbmi,avx512vnni,avx2,fma,f16c")]
#[inline]
unsafe fn block_index(i: usize) -> __m512i {
    let base = _mm512_setr_epi32(0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1);
    _mm512_add_epi32(base, _mm512_set1_epi32(2 * i as i32))
}
/// One token's accumulator advanced by block `b`: `acc + p[idx] * float(dot(weights, a.q[b*64..]))`.
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vbmi,avx512vnni,avx2,fma,f16c")]
#[inline]
unsafe fn accumulate_token(acc: __m512, idx: __m512i, p: __m512, w: __m512i, a: &ActQ, b: usize) -> __m512 {
    // SAFETY: b < 40 (dot512_n asserted row.len() <= 40 * 18), so the 64-byte load stays inside the 2560 of `a.q`.
    unsafe {
        let dot = _mm512_dpbusd_epi32(_mm512_setzero_si512(), w, _mm512_loadu_si512(a.q.as_ptr().add(b * 64).cast()));
        _mm512_fmadd_ps(_mm512_permutexvar_ps(idx, p), _mm512_cvtepi32_ps(dot), acc)
    }
}

#[cfg(test)]
mod tests;
