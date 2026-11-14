//! AVX2 IQ4_NL row kernel for one to N tokens: decodes each block's codebook values once and accumulates per token,
//! in the exact GGML single-token or the original multi-token order, so results match the reference bit for bit.

use super::{
    __m128i, __m256, __m256i, _mm_and_si128, _mm_loadu_si128, _mm_set1_epi8, _mm_shuffle_epi8, _mm_srli_epi16,
    _mm256_add_ps, _mm256_castsi128_si256, _mm256_cvtepi32_ps, _mm256_fmadd_ps, _mm256_inserti128_si256,
    _mm256_loadu_si256, _mm256_madd_epi16, _mm256_maddubs_epi16, _mm256_set1_epi16, _mm256_set1_ps, _mm256_setzero_ps,
    _mm256_sign_epi8, KVALUES_IQ4NL, Q8Zero, half, hsum_ggml, hsum_original, prefetch, u16,
};

/// The 32 IQ4_NL values (signed bytes) of one 18-byte block.
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn iq4nl_values(values: __m128i, m4: __m128i, b: &[u8]) -> __m256i {
    unsafe {
        let bits = _mm_loadu_si128(b.as_ptr().add(2).cast());
        _mm256_inserti128_si256::<1>(
            _mm256_castsi128_si256(_mm_shuffle_epi8(values, _mm_and_si128(bits, m4))),
            _mm_shuffle_epi8(values, _mm_and_si128(_mm_srli_epi16::<4>(bits), m4)),
        )
    }
}
/// One IQ4_NL block (index `ib` of the row) against the `N` tokens, accumulated into `acc` (one FMA per token).
#[inline]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn iq4nl_block<const N: usize, const SINGLE: bool>(
    (ib, b): (usize, &[u8]),
    ys: &[&[Q8Zero]],
    acc: &mut [__m256; N],
) {
    unsafe {
        prefetch(b.as_ptr());
        let q = iq4nl_values(_mm_loadu_si128(KVALUES_IQ4NL.as_ptr().cast()), _mm_set1_epi8(15), b);
        let aq = _mm256_sign_epi8(q, q);
        let dx = half(u16(b, 0));
        for t in 0..N {
            let blk = &ys[t][ib];
            let v = _mm256_loadu_si256(blk.qs.as_ptr().cast());
            let p = _mm256_madd_epi16(_mm256_maddubs_epi16(aq, _mm256_sign_epi8(v, q)), _mm256_set1_epi16(1));
            let d = if SINGLE { half(blk.d) * dx } else { dx * half(blk.d) };
            acc[t] = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(p), acc[t]);
        }
    }
}
/// The GGML single-token order: even blocks into `even`, odd blocks into `odd` (a runtime lane index would keep the two
/// accumulators in memory and put a store forward on the FMA chain; separate register arrays do not).
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn iq4nl_alternating<const N: usize>(row: &[u8], ys: &[&[Q8Zero]], acc: &mut [[__m256; N]; 2]) {
    unsafe {
        let [even, odd] = acc;
        let pairs = row.chunks_exact(36);
        let tail = pairs.remainder();
        let blocks = row.len() / 36;
        for (k, pair) in pairs.enumerate() {
            iq4nl_block::<N, true>((2 * k, &pair[..18]), ys, even);
            iq4nl_block::<N, true>((2 * k + 1, &pair[18..]), ys, odd);
        }
        for b in tail.chunks_exact(18) {
            iq4nl_block::<N, true>((2 * blocks, b), ys, even);
        }
    }
}
/// IQ4_NL row against `N` tokens. `SINGLE` is the GGML single-token tree (two alternating accumulators added once at
/// the end); otherwise one accumulator reduced the Original's way. Every block goes to the same accumulator in the same
/// order as the lane-indexed form, so the result is bit for bit the same.
#[target_feature(enable = "avx2,fma,f16c")]
pub(super) unsafe fn iq4nl_n<const N: usize, const SINGLE: bool>(row: &[u8], ys: &[&[Q8Zero]], out: &mut [f32]) {
    unsafe {
        assert!(N <= 8 && ys.len() == N && out.len() == N);
        let mut acc = [[_mm256_setzero_ps(); N]; 2];
        if SINGLE {
            iq4nl_alternating::<N>(row, ys, &mut acc);
        } else {
            for (ib, b) in row.chunks_exact(18).enumerate() {
                iq4nl_block::<N, false>((ib, b), ys, &mut acc[0]);
            }
        }
        for t in 0..N {
            out[t] = if SINGLE { hsum_ggml(_mm256_add_ps(acc[0][t], acc[1][t])) } else { hsum_original(acc[0][t]) };
        }
    }
}
