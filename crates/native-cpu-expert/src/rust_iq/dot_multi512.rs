//! The 512-wide multi-row IQ dot kernels (`dot_multi512_impl` and its register helpers) and the single-row IQ3 and
//! generic dots.
//! Apart from `iq4nl_n` and `u16`, which hold other widths of the same kernels.

use super::{
    __m128i, __m256i, __m512i, _mm_and_si128, _mm_loadu_si128, _mm_set1_epi8, _mm_shuffle_epi8, _mm_srli_epi16,
    _mm256_add_epi32, _mm256_castsi128_si256, _mm256_cvtepi32_ps, _mm256_fmadd_ps, _mm256_inserti128_si256,
    _mm256_loadu_si256, _mm256_madd_epi16, _mm256_maddubs_epi16, _mm256_set1_epi16, _mm256_set1_ps, _mm256_setzero_ps,
    _mm256_setzero_si256, _mm256_sign_epi8, _mm512_add_epi32, _mm512_castsi256_si512, _mm512_cvtepi32_ps,
    _mm512_cvtepu8_epi32, _mm512_fmadd_ps, _mm512_i32gather_epi32, _mm512_inserti64x4, _mm512_loadu_si512,
    _mm512_madd_epi16, _mm512_maddubs_epi16, _mm512_mask_add_epi32, _mm512_mask_sub_epi8, _mm512_reduce_add_ps,
    _mm512_set1_epi32, _mm512_set1_ps, _mm512_setzero_ps, _mm512_setzero_si512, IQ3S_GRID, IQ3XXS_GRID, KVALUES_IQ4NL,
    Q8K, Q8Zero, decode, decoded, factor, format_bytes, half, hsum_ggml, iq3_half, iq4nl_n, prefetch, signs32, u16,
};

/// IQ3 formats (`iq3_multi_fast`): both halves' grid words straight into the 512-bit register, lane order = `decode`'s
/// byte order. Returns the grid bytes, the 16-bit scales and the sign mask of sub-block `j`.
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vbmi,avx512vnni,avx2,fma,f16c")]
unsafe fn iq3_regs512<const T: i32>(b: &[u8], j: usize) -> (__m512i, __m512i, u64) {
    unsafe {
        let (g0, s0, c0) = iq3_half::<T>(b, j, 0);
        let (g1, s1, c1) = iq3_half::<T>(b, j, 1);
        (
            _mm512_inserti64x4::<1>(_mm512_castsi256_si512(g0), g1),
            _mm512_inserti64x4::<1>(_mm512_castsi256_si512(_mm256_set1_epi16(c0)), _mm256_set1_epi16(c1)),
            s0 as u64 | ((s1 as u64) << 32),
        )
    }
}
/// The 16 IQ3 grid words of sub-block `j` gathered straight from the codebook (IQ3_XXS: `t == 18`, IQ3_S: `t == 21`).
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vbmi,avx512vnni,avx2,fma,f16c")]
unsafe fn gather_grid512(t: i32, b: &[u8], j: usize) -> __m512i {
    unsafe {
        let q = &b[2 + 16 * j..];
        let mut idx = _mm512_cvtepu8_epi32(_mm_loadu_si128(q.as_ptr().cast()));
        if t == 21 {
            let m = b[66 + 2 * j] as u16 | ((b[67 + 2 * j] as u16) << 8);
            idx = _mm512_mask_add_epi32(idx, m, idx, _mm512_set1_epi32(256));
        }
        _mm512_i32gather_epi32::<4>(idx, if t == 18 { IQ3XXS_GRID.as_ptr().cast() } else { IQ3S_GRID.as_ptr().cast() })
    }
}
/// The stack-array decode of sub-block `j` (both halves) into 512-bit registers: grid bytes, scales, sign mask.
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vbmi,avx512vnni,avx2,fma,f16c")]
unsafe fn stack_regs512(t: i32, b: &[u8], j: usize) -> (__m512i, __m512i, u64) {
    unsafe {
        let (g0, s0, sc0) = decode(t, b, j, 0);
        let (g1, s1, sc1) = decode(t, b, j, 1);
        let mut g = [0u8; 64];
        g[..32].copy_from_slice(&g0);
        g[32..].copy_from_slice(&g1);
        let mut sc = [0i16; 32];
        sc[..16].copy_from_slice(&sc0);
        sc[16..].copy_from_slice(&sc1);
        let gv = if super::super::rust_simd::dispatch().gather && (t == 18 || t == 21) {
            gather_grid512(t, b, j)
        } else {
            _mm512_loadu_si512(g.as_ptr().cast())
        };
        let sv = _mm512_loadu_si512(sc.as_ptr().cast());
        (gv, sv, s0 as u64 | ((s1 as u64) << 32))
    }
}
/// Integer accumulators of block `i` of the `N` tokens against one weight block `b`.
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vbmi,avx512vnni,avx2,fma,f16c")]
unsafe fn block_acc512<const T: i32, const N: usize>(b: &[u8], ys: &[&[Q8K]], i: usize, fast: bool) -> [__m512i; 8] {
    unsafe {
        let zero = _mm512_setzero_si512();
        let mut ai = [zero; 8];
        for j in 0..4 {
            let reg = (T == 21 || T == 18) && fast && !super::super::rust_simd::dispatch().gather;
            let (gv, sv, m) = if reg { iq3_regs512::<T>(b, j) } else { stack_regs512(T, b, j) };
            for k in 0..N {
                let y = ys[k];
                let v = _mm512_loadu_si512(y[i].qs.as_ptr().add(64 * j).cast());
                let sy = _mm512_mask_sub_epi8(v, m, zero, v);
                ai[k] = _mm512_add_epi32(ai[k], _mm512_madd_epi16(_mm512_maddubs_epi16(gv, sy), sv));
            }
        }
        ai
    }
}
/// `fast`: the register-built IQ3 halves (bitwise the stack-array decode, `iq3_multi_trees_are_bitwise_equal`;
/// slower on Zen 5, opt-in).
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vbmi,avx512vnni,avx2,fma,f16c")]
pub(super) unsafe fn dot_multi512_impl<const T: i32, const N: usize>(
    row: &[u8],
    ys: &[&[Q8K]],
    out: &mut [f32],
    fast: bool,
) {
    unsafe {
        let t = T;
        assert!(N <= 8 && ys.len() == N && out.len() == N);
        let nb = ys[0].len();
        assert_eq!(row.len(), nb * format_bytes(t));
        let mut af = [_mm512_setzero_ps(); 8];
        for i in 0..nb {
            let b = &row[i * format_bytes(t)..][..format_bytes(t)];
            prefetch(b.as_ptr());
            let ai = block_acc512::<T, N>(b, ys, i, fast);
            let dx = half(u16(b, 0)) * factor(t);
            for k in 0..N {
                let y = ys[k];
                af[k] = _mm512_fmadd_ps(_mm512_set1_ps(dx * y[i].d), _mm512_cvtepi32_ps(ai[k]), af[k]);
            }
        }
        for k in 0..N {
            out[k] = _mm512_reduce_add_ps(af[k]);
        }
    }
}
/// `LELEKA_IQ_SINGLE=legacy` keeps the generic single-token tree for IQ3_S / IQ3_XXS (A/B arm); the default is the
/// register-built tree below (`dot_single_iq3`), the same integer lanes and float operations, so the same bits.
pub(super) fn iq3_single_fast() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| crate::settings::var("LELEKA_IQ_SINGLE").as_deref() != Ok("legacy"))
}
// GGML AVX2 T1: two alternating exact integer accumulators, factor AFTER final reduction.
#[target_feature(enable = "avx2,fma,f16c")]
pub(in super::super) unsafe fn dot_single(t: i32, row: &[u8], y: &[Q8K]) -> f32 {
    unsafe {
        if t == 23 {
            return iq4xs(row, y);
        }
        if (t == 21 || t == 18) && iq3_single_fast() {
            return if t == 21 { dot_single_iq3::<21>(row, y) } else { dot_single_iq3::<18>(row, y) };
        }
        dot_single_generic(t, row, y)
    }
}
// The generic tree (decode into stack arrays, then load): the pre-2026-10-31 path of every single-token IQ row.
#[target_feature(enable = "avx2,fma,f16c")]
pub(super) unsafe fn dot_single_generic(t: i32, row: &[u8], y: &[Q8K]) -> f32 {
    unsafe {
        let mut af = _mm256_setzero_ps();
        for (i, b) in row.chunks_exact(format_bytes(t)).enumerate() {
            let mut a = [_mm256_setzero_si256(); 2];
            for j in 0..4 {
                for h in 0..2 {
                    let (g, s, sc) = decoded(t, b, j, h);
                    let q = _mm256_loadu_si256(y[i].qs.as_ptr().add(64 * j + 32 * h).cast());
                    a[h] =
                        _mm256_add_epi32(a[h], _mm256_madd_epi16(_mm256_maddubs_epi16(g, _mm256_sign_epi8(q, s)), sc));
                }
            }
            let d = half(u16(b, 0)) * y[i].d;
            af = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(_mm256_add_epi32(a[0], a[1])), af);
        }
        factor(t) * hsum_ggml(af)
    }
}
/// IQ3_S (21) / IQ3_XXS (18), one token: `dot_single_generic`'s tree with the 32 magnitude bytes of a half built in
/// a register (`_mm256_setr_epi32` of the eight grid words: lane l = grid word l, the bytes `decode` writes at
/// 4l..4l+4), the same sign mask (`signs32`), the same per-half 16-bit scale broadcast, the same two exact i32
/// accumulators and the same per-block FMA and final reduction. Only where the bytes live between decode and use
/// changes (no stack round trip, no per-half `match`), so every lane, and the result, is bit for bit the generic
/// one's (`iq3_single_trees_are_bitwise_equal`). Bounds: `row` is walked by `chunks_exact(format_bytes(T))`, every
/// offset below is inside a 110/98-byte block, `y[i]` is checked.
#[target_feature(enable = "avx2,fma,f16c")]
pub(super) unsafe fn dot_single_iq3<const T: i32>(row: &[u8], y: &[Q8K]) -> f32 {
    unsafe {
        let mut af = _mm256_setzero_ps();
        for (i, b) in row.chunks_exact(format_bytes(T)).enumerate() {
            let yi = &y[i];
            let a = block_acc_single3::<T>(b, yi);
            let d = half(u16(b, 0)) * yi.d;
            af = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(_mm256_add_epi32(a[0], a[1])), af);
        }
        factor(T) * hsum_ggml(af)
    }
}
/// The two exact i32 accumulators (one per half) of one IQ3 block against one activation block.
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn block_acc_single3<const T: i32>(b: &[u8], yi: &Q8K) -> [__m256i; 2] {
    unsafe {
        let mut a = [_mm256_setzero_si256(); 2];
        for j in 0..4 {
            for h in 0..2 {
                let (g, s, sc) = iq3_half::<T>(b, j, h);
                let v = _mm256_loadu_si256(yi.qs.as_ptr().add(64 * j + 32 * h).cast());
                a[h] = _mm256_add_epi32(
                    a[h],
                    _mm256_madd_epi16(_mm256_maddubs_epi16(g, _mm256_sign_epi8(v, signs32(s))), _mm256_set1_epi16(sc)),
                );
            }
        }
        a
    }
}
/// IQ4_XS sub-block scale (signed 6-bit) of half `h` of pair `ib / 2`; `sh` carries the high scale bits.
fn iq4xs_scale(b: &[u8], ib: usize, h: usize, sh: u16) -> i16 {
    if h == 0 {
        ((b[4 + ib / 2] & 15) as u16 | ((sh << 4) & 48)) as i16 - 32
    } else {
        ((b[4 + ib / 2] >> 4) as u16 | ((sh << 2) & 48)) as i16 - 32
    }
}
/// The 16-bit products of the |IQ4_NL values| of sub-block `ib + h` against the sign-adjusted activation bytes.
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn iq4xs_products(values: __m128i, m4: __m128i, b: &[u8], yi: &Q8K, sub: usize) -> __m256i {
    unsafe {
        let bits = _mm_loadu_si128(b.as_ptr().add(8 + 16 * sub).cast());
        let q = _mm256_inserti128_si256::<1>(
            _mm256_castsi128_si256(_mm_shuffle_epi8(values, _mm_and_si128(bits, m4))),
            _mm_shuffle_epi8(values, _mm_and_si128(_mm_srli_epi16::<4>(bits), m4)),
        );
        let v = _mm256_loadu_si256(yi.qs.as_ptr().add(32 * sub).cast());
        _mm256_maddubs_epi16(_mm256_sign_epi8(q, q), _mm256_sign_epi8(v, q))
    }
}
#[target_feature(enable = "avx2,fma,f16c")]
pub(super) unsafe fn iq4xs(row: &[u8], y: &[Q8K]) -> f32 {
    unsafe {
        let values = _mm_loadu_si128(KVALUES_IQ4NL.as_ptr().cast());
        let m4 = _mm_set1_epi8(15);
        let mut af = _mm256_setzero_ps();
        for (i, b) in row.chunks_exact(136).enumerate() {
            let mut sh = u16(b, 2);
            let mut sums = [_mm256_setzero_si256(); 2];
            for ib in (0..8).step_by(2) {
                for h in 0..2 {
                    let p = iq4xs_products(values, m4, b, &y[i], ib + h);
                    let ls = iq4xs_scale(b, ib, h, sh);
                    sums[h] = _mm256_add_epi32(_mm256_madd_epi16(p, _mm256_set1_epi16(ls)), sums[h]);
                }
                sh >>= 4;
            }
            af = _mm256_fmadd_ps(
                _mm256_set1_ps(half(u16(b, 0)) * y[i].d),
                _mm256_cvtepi32_ps(_mm256_add_epi32(sums[0], sums[1])),
                af,
            );
        }
        hsum_ggml(af)
    }
}
/// IQ4_NL rows against `ys.len()` tokens (1..=8) of one tree; the same operations in the same order per token.
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn iq4nl_tokens<const SINGLE: bool>(row: &[u8], ys: &[&[Q8Zero]], out: &mut [f32]) {
    unsafe {
        match ys.len() {
            1 => iq4nl_n::<1, SINGLE>(row, ys, out),
            2 => iq4nl_n::<2, SINGLE>(row, ys, out),
            3 => iq4nl_n::<3, SINGLE>(row, ys, out),
            4 => iq4nl_n::<4, SINGLE>(row, ys, out),
            5 => iq4nl_n::<5, SINGLE>(row, ys, out),
            6 => iq4nl_n::<6, SINGLE>(row, ys, out),
            7 => iq4nl_n::<7, SINGLE>(row, ys, out),
            8 => iq4nl_n::<8, SINGLE>(row, ys, out),
            _ => panic!("iq4nl: 1..=8 tokens"),
        }
    }
}
/// IQ4_NL rows specialised on the tree (`single`: the GGML single-token tree) and the token count.
#[target_feature(enable = "avx2,fma,f16c")]
pub(in super::super) unsafe fn iq4nl(row: &[u8], ys: &[&[Q8Zero]], out: &mut [f32], single: bool) {
    unsafe {
        if single {
            iq4nl_tokens::<true>(row, ys, out)
        } else {
            iq4nl_tokens::<false>(row, ys, out)
        }
    }
}
