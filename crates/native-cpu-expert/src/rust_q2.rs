//! Original Q2_0 GGUF block path, preserving distinct AVX2 and ZMM trees.
use super::rust_simd::half;
use super::rust_types::ActQ;
use std::arch::x86_64::*;
// Bounds: for each 18-byte block b of `row`, dot256/dot512 read a.q[b*64..b*64+64], a.scale/hx[2b..2b+2] and
// row[b*18..(b+1)*18]. ActQ has 2560 q and 80 scale/hx entries, so `row.len() <= 40*18 = 720` and `a.len() <= 8` are
// required and asserted below (callers pass 720-byte gate/up rows, 180-byte down rows, or q2_rows(width <= H)). Gate:
// avx2_ok() / avx512_ok()+dq_ok().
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
/// The block scales of blocks `b0..b0 + n` duplicated per half-block lane, with the lane mask of the `n` blocks.
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vbmi,avx512vnni,avx2,fma,f16c")]
unsafe fn block_scales512(row: &[u8], b0: usize, n: usize) -> (u16, __m512) {
    unsafe {
        let dup = _mm512_setr_epi32(0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7);
        let mask = if n == 8 { 0xffff } else { ((1u32 << (2 * n)) - 1) as u16 };
        let mut sc = [0u16; 8];
        for i in 0..n {
            sc[i] = u16::from_le_bytes([row[(b0 + i) * 18], row[(b0 + i) * 18 + 1]]);
        }
        let d8 = _mm512_castps256_ps512(_mm256_cvtph_ps(_mm_loadu_si128(sc.as_ptr().cast())));
        (mask, _mm512_maskz_mov_ps(mask, _mm512_permutexvar_ps(dup, d8)))
    }
}
/// The `n` blocks from `b0` of one row against `N` tokens: `acc[t] += scale lane * dpbusd(weights, token bytes)`.
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vbmi,avx512vnni,avx2,fma,f16c")]
unsafe fn blocks512<const N: usize>(
    row: &[u8],
    a: &[&ActQ],
    (b0, n): (usize, usize),
    p: &[__m512; 8],
    acc: &mut [__m512; 8],
) {
    unsafe {
        let base = _mm512_setr_epi32(0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1);
        for i in 0..n {
            let b = b0 + i;
            let packed = _mm_loadu_si128(row.as_ptr().add(b * 18 + 2).cast());
            let lanes = _mm512_cvtepu16_epi64(packed);
            let ctrl = _mm512_set1_epi64(0x0e0c0a0806040200);
            let w = _mm512_and_si512(_mm512_multishift_epi64_epi8(ctrl, lanes), _mm512_set1_epi8(3));
            let idx = _mm512_add_epi32(base, _mm512_set1_epi32(2 * i as i32));
            for t in 0..N {
                let a = a[t];
                let dot =
                    _mm512_dpbusd_epi32(_mm512_setzero_si512(), w, _mm512_loadu_si512(a.q.as_ptr().add(b * 64).cast()));
                acc[t] = _mm512_fmadd_ps(_mm512_permutexvar_ps(idx, p[t]), _mm512_cvtepi32_ps(dot), acc[t]);
            }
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
            let (mask, dd) = block_scales512(row, b0, n);
            let mut p = [_mm512_setzero_ps(); 8];
            for t in 0..N {
                let a = a[t];
                p[t] = _mm512_mul_ps(dd, _mm512_maskz_loadu_ps(mask, a.scale.as_ptr().add(2 * b0)));
                corr[t] = _mm512_fmadd_ps(dd, _mm512_maskz_loadu_ps(mask, a.hx.as_ptr().add(2 * b0)), corr[t]);
            }
            blocks512::<N>(row, a, (b0, n), &p, &mut acc);
        }
        for t in 0..N {
            r[t] = _mm512_reduce_add_ps(acc[t]) - _mm512_reduce_add_ps(corr[t]);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::panic::{AssertUnwindSafe, catch_unwind};
    // A row longer than the 40 blocks an ActQ holds would make the kernels load past `a.q` / `a.scale`: it is refused
    // before any load, while the exact-fit row still runs.
    fn xorshift(s: &mut u64) -> u64 {
        *s ^= *s << 13;
        *s ^= *s >> 7;
        *s ^= *s << 17;
        *s
    }
    fn h2f(h: u16) -> f32 {
        let e = ((h >> 10) & 31) as u32;
        assert!(e > 0 && e < 31, "finite normal FP16 only");
        f32::from_bits(((h as u32 & 0x8000) << 16) | ((e + 112) << 23) | ((h as u32 & 0x3ff) << 13))
    }
    // Scalar model of q2_avx2.cpp row_multi (the AVX2 tree): per 32-value chunk and lane (4 consecutive code x
    // activation products, exact in int32), `acc = fma(d*scale, float(sum), acc)` twice per block, the correction chain
    // `corr` fused (`fused`) or as a separate mul+add, the reduction ((l0+l4)+(l2+l6)) + ((l1+l5)+(l3+l7)), result
    // minus corr.
    fn model(row: &[u8], a: &ActQ, fused: bool) -> f32 {
        let mut acc = [0.0f32; 8];
        let mut corr = 0.0f32;
        for (b, blk) in row.chunks_exact(18).enumerate() {
            let d = h2f(u16::from_le_bytes([blk[0], blk[1]]));
            let code = |i: usize| -> i32 { ((blk[2 + i / 4] >> (2 * (i % 4))) & 3) as i32 };
            for c in 0..2 {
                for l in 0..8 {
                    let mut s = 0i32;
                    for k in 0..4 {
                        let e = 32 * c + 4 * l + k;
                        s += code(e) * a.q[b * 64 + e] as i32;
                    }
                    acc[l] = (d * a.scale[2 * b + c]).mul_add(s as f32, acc[l]);
                }
            }
            let t = a.hx[2 * b] + a.hx[2 * b + 1];
            corr = if fused { d.mul_add(t, corr) } else { corr + d * t };
        }
        let h = [acc[0] + acc[4], acc[1] + acc[5], acc[2] + acc[6], acc[3] + acc[7]];
        let s = [h[0] + h[2], h[1] + h[3]];
        (s[0] + s[1]) - corr
    }
    fn random_acts(seed: &mut u64, n: usize) -> Vec<ActQ> {
        let mut acts: Vec<ActQ> = Vec::new();
        for tok in 0..8 {
            let x: Vec<f32> =
                (0..n).map(|_| ((xorshift(seed) % 20001) as f32 - 10000.0) * 0.01 * (1.0 + (tok as f32))).collect();
            let mut a = ActQ::default();
            // SAFETY: avx2_ok() by the caller; n <= 2560 and n % 32 == 0.
            unsafe {
                super::super::rust_quant::q8_one_avx2(&x, &mut a);
            }
            acts.push(a);
        }
        acts
    }
    fn random_q2_row(seed: &mut u64, nb: usize) -> Vec<u8> {
        let mut row = vec![0u8; nb * 18];
        for v in row.iter_mut() {
            *v = xorshift(seed) as u8;
        }
        for b in row.chunks_exact_mut(18) {
            let e = 8 + (xorshift(seed) % 8) as u16;
            let m = (xorshift(seed) & 0x3ff) as u16;
            b[..2].copy_from_slice(&((e << 10) | m).to_le_bytes());
        }
        row
    }
    // Checks the AVX2 leaf against the fused model for 1..=8 tokens; returns how often the unfused model differs.
    fn check_row_against_model(nb: usize, row: &[u8], acts: &[ActQ]) -> usize {
        let mut unfused_differs = 0usize;
        for nt in 1..=8usize {
            let refs: Vec<&ActQ> = acts[..nt].iter().collect();
            let mut out = vec![0.0f32; nt];
            // SAFETY: avx2_ok() by the caller; rows have at most 40 blocks and at most 8 tokens.
            unsafe {
                dot256(row, &refs, &mut out);
            }
            for t in 0..nt {
                assert_eq!(out[t].to_bits(), model(row, &acts[t], true).to_bits(), "blocks {nb} nt {nt} token {t}");
                if model(row, &acts[t], false).to_bits() != out[t].to_bits() {
                    unfused_differs += 1;
                }
            }
        }
        unfused_differs
    }
    // The Q2_0 AVX2 tree (gate/up: 40 blocks, down: 10 blocks of the hidden), 1..8 tokens, against the scalar model of
    // the pinned C++ AVX2 row kernel. The correction `corr += d*(hx0+hx1)` is fused there (GCC contracts it under
    // -mfma) and in the AVX-512 tree; a separate mul+add (the first Rust port) differed in the last bits of 20 of 40
    // KAB1 cases (every Q2_0 down, STRA-324). The check that the unfused model differs keeps this test sensitive to
    // that change.
    #[test]
    fn avx2_tree_matches_the_pinned_cpp_row_kernel_model_for_gate_up_and_down_rows() {
        if !super::super::rust_simd::avx2_ok() {
            eprintln!("SKIP: Original AVX2/F16C/FMA capability required");
            return;
        }
        let mut seed = 0x0123_4567_89ab_cdefu64;
        let mut unfused_differs = 0usize;
        for (nb, n) in [(10usize, 640usize), (40, 2560)] {
            let acts = random_acts(&mut seed, n);
            for _ in 0..8 {
                let row = random_q2_row(&mut seed, nb);
                unfused_differs += check_row_against_model(nb, &row, &acts);
            }
        }
        assert!(unfused_differs > 0, "the unfused correction must be distinguishable from the fused one on this data");
    }
    #[test]
    fn rows_longer_than_the_activation_are_refused_before_any_load() {
        if !super::super::rust_simd::avx2_ok() {
            eprintln!("SKIP: Original AVX2/F16C/FMA capability required");
            return;
        }
        let a = ActQ::default();
        let row = vec![0u8; 41 * 18];
        let mut out = [0.0f32];
        // SAFETY: avx2_ok() above; the over-long row panics at the entry assert before any vector load.
        assert!(catch_unwind(AssertUnwindSafe(|| unsafe { dot256(&row, &[&a], &mut out) })).is_err());
        // SAFETY: avx2_ok() above; 720 bytes = 40 blocks, the largest row an ActQ covers.
        assert!(catch_unwind(AssertUnwindSafe(|| unsafe { dot256(&row[..40 * 18], &[&a], &mut out) })).is_ok());
        if super::super::rust_simd::avx512_ok() && super::super::rust_simd::dq_ok() {
            // SAFETY: avx512_ok()+dq_ok() above; same bounds as the AVX2 leaf.
            assert!(catch_unwind(AssertUnwindSafe(|| unsafe { dot512(&row, &[&a], &mut out) })).is_err());
            assert!(catch_unwind(AssertUnwindSafe(|| unsafe { dot512(&row[..40 * 18], &[&a], &mut out) })).is_ok());
        }
    }
}
