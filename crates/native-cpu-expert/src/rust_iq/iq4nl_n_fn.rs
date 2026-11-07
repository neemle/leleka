//! Moved out of the parent module by STRA-338: fn iq4nl_n.

#[allow(unused_imports)]
use super::*;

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
#[target_feature(enable = "avx2,fma,f16c")]
pub(super) unsafe fn iq4nl_n<const N: usize>(row: &[u8], ys: &[&[Q8Zero]], out: &mut [f32], single: bool) {
    unsafe {
        assert!(N <= 8 && ys.len() == N && out.len() == N);
        let values = _mm_loadu_si128(KVALUES_IQ4NL.as_ptr().cast());
        let m4 = _mm_set1_epi8(15);
        let ones = _mm256_set1_epi16(1);
        let mut af = [[_mm256_setzero_ps(); 2]; 8];
        for (ib, b) in row.chunks_exact(18).enumerate() {
            prefetch(b.as_ptr());
            let q = iq4nl_values(values, m4, b);
            let aq = _mm256_sign_epi8(q, q);
            let dx = half(u16(b, 0));
            for t in 0..N {
                let y = ys[t];
                let b = &y[ib];
                let v = _mm256_loadu_si256(b.qs.as_ptr().cast());
                let p = _mm256_madd_epi16(_mm256_maddubs_epi16(aq, _mm256_sign_epi8(v, q)), ones);
                let lane = if single { ib & 1 } else { 0 };
                let d = if single { half(b.d) * dx } else { dx * half(b.d) };
                af[t][lane] = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(p), af[t][lane]);
            }
        }
        for t in 0..N {
            out[t] = if single { hsum_ggml(_mm256_add_ps(af[t][0], af[t][1])) } else { hsum_original(af[t][0]) };
        }
    }
}
