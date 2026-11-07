//! Moved out of the parent module by STRA-338: fn dot_multi512_impl, fn iq3_single_fast, fn dot_single, ....

#[allow(unused_imports)]
use super::*;

/// `fast`: the register-built IQ3 halves (bitwise the stack-array decode, `iq3_multi_trees_are_bitwise_equal`; slower
/// on Zen 5, opt-in).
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
            let ai = sum_block512::<T, N>(b, ys, i, fast);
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
/// The exact i32 accumulators of one weight block `b` against block `i` of each of the `N` tokens' activation rows.
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vbmi,avx512vnni,avx2,fma,f16c")]
unsafe fn sum_block512<const T: i32, const N: usize>(b: &[u8], ys: &[&[Q8K]], i: usize, fast: bool) -> [__m512i; 8] {
    // SAFETY: this fn's target features cover the intrinsics and helpers below; the loads follow the Bounds note above.
    unsafe {
        let zero = _mm512_setzero_si512();
        let mut ai = [_mm512_setzero_si512(); 8];
        for j in 0..4 {
            let (gv, sv, m) = operands512::<T>(b, j, fast);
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
/// The 64 magnitude bytes, 32 16-bit scales and 64 sign bits of group `j` of block `b`.
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vbmi,avx512vnni,avx2,fma,f16c")]
unsafe fn operands512<const T: i32>(b: &[u8], j: usize, fast: bool) -> (__m512i, __m512i, u64) {
    // SAFETY: this fn's target features cover the intrinsics and helpers below; the loads follow the Bounds note above.
    unsafe {
        // IQ3 formats (`iq3_multi_fast`): both halves' grid words straight into the 512-bit register, lane order =
        // `decode`'s byte order
        let reg = (T == 21 || T == 18) && fast && !super::super::rust_simd::dispatch().gather;
        if reg { register_operands512::<T>(b, j) } else { stack_operands512(T, b, j) }
    }
}
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vbmi,avx512vnni,avx2,fma,f16c")]
unsafe fn register_operands512<const T: i32>(b: &[u8], j: usize) -> (__m512i, __m512i, u64) {
    // SAFETY: this fn's target features cover the intrinsics and helpers below; the loads follow the Bounds note above.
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
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vbmi,avx512vnni,avx2,fma,f16c")]
unsafe fn stack_operands512(t: i32, b: &[u8], j: usize) -> (__m512i, __m512i, u64) {
    // SAFETY: this fn's target features cover the intrinsics and helpers below; the loads follow the Bounds note above.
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
        let m = s0 as u64 | ((s1 as u64) << 32);
        (gv, sv, m)
    }
}
/// The 64 grid bytes of an IQ3_XXS (18) / IQ3_S (21) group straight from the grid table (`idx` <= 255 / <= 511).
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vbmi,avx512vnni,avx2,fma,f16c")]
unsafe fn gather_grid512(t: i32, b: &[u8], j: usize) -> __m512i {
    // SAFETY: this fn's target features cover the intrinsics and helpers below; the loads follow the Bounds note above.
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
/// `LELEKA_IQ_SINGLE=legacy` keeps the generic single-token tree for IQ3_S / IQ3_XXS (A/B arm); the default is the
/// register-built tree below (`dot_single_iq3`), the same integer lanes and float operations, so the same bits.
pub(super) fn iq3_single_fast() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("LELEKA_IQ_SINGLE").as_deref() != Ok("legacy"))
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
/// IQ3_S (21) / IQ3_XXS (18), one token: `dot_single_generic`'s tree with the 32 magnitude bytes of a half built in a
/// register (`iq3_half`: `_mm256_setr_epi32` of the eight grid words, lane l = grid word l, the bytes `decode` writes
/// at 4l..4l+4), the same sign mask (`signs32`), the same per-half 16-bit scale broadcast, the same two exact i32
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
            let a = sum_block_iq3::<T>(b, yi);
            let d = half(u16(b, 0)) * yi.d;
            af = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(_mm256_add_epi32(a[0], a[1])), af);
        }
        factor(T) * hsum_ggml(af)
    }
}
/// The two exact i32 accumulators (one per half) of one IQ3 weight block `b` against the activation block `yi`.
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn sum_block_iq3<const T: i32>(b: &[u8], yi: &Q8K) -> [__m256i; 2] {
    // SAFETY: this fn's target features cover the intrinsics and helpers below; the loads follow the Bounds note above.
    unsafe {
        let mut a = [_mm256_setzero_si256(); 2];
        for j in 0..4 {
            for (h, ah) in a.iter_mut().enumerate() {
                let (g, s, sc) = iq3_half::<T>(b, j, h);
                let v = _mm256_loadu_si256(yi.qs.as_ptr().add(64 * j + 32 * h).cast());
                *ah = _mm256_add_epi32(
                    *ah,
                    _mm256_madd_epi16(_mm256_maddubs_epi16(g, _mm256_sign_epi8(v, signs32(s))), _mm256_set1_epi16(sc)),
                );
            }
        }
        a
    }
}
#[target_feature(enable = "avx2,fma,f16c")]
pub(super) unsafe fn iq4xs(row: &[u8], y: &[Q8K]) -> f32 {
    unsafe {
        let values = _mm_loadu_si128(KVALUES_IQ4NL.as_ptr().cast());
        let m4 = _mm_set1_epi8(15);
        let mut af = _mm256_setzero_ps();
        for (i, b) in row.chunks_exact(136).enumerate() {
            let sums = sum_block_iq4xs(values, m4, b, &y[i]);
            af = _mm256_fmadd_ps(
                _mm256_set1_ps(half(u16(b, 0)) * y[i].d),
                _mm256_cvtepi32_ps(_mm256_add_epi32(sums[0], sums[1])),
                af,
            );
        }
        hsum_ggml(af)
    }
}
/// The two exact i32 accumulators (one per half) of one IQ4_XS weight block `b` against the activation block `yi`.
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn sum_block_iq4xs(values: __m128i, m4: __m128i, b: &[u8], yi: &Q8K) -> [__m256i; 2] {
    // SAFETY: this fn's target features cover the intrinsics and helpers below; the loads follow the Bounds note above.
    unsafe {
        let mut sh = u16(b, 2);
        let mut sums = [_mm256_setzero_si256(); 2];
        for ib in (0..8).step_by(2) {
            for h in 0..2 {
                let bits = _mm_loadu_si128(b.as_ptr().add(8 + 16 * (ib + h)).cast());
                let q = iq4nl_codes(values, m4, bits);
                let v = _mm256_loadu_si256(yi.qs.as_ptr().add(32 * (ib + h)).cast());
                let p = _mm256_maddubs_epi16(_mm256_sign_epi8(q, q), _mm256_sign_epi8(v, q));
                let ls = iq4xs_scale(b, sh, ib, h);
                sums[h] = _mm256_add_epi32(_mm256_madd_epi16(p, _mm256_set1_epi16(ls)), sums[h]);
            }
            sh >>= 4;
        }
        sums
    }
}
/// The signed 6-bit scale (ls - 32) of sub-block `ib + h`; `sh` is the high-bit word shifted by 4 per `ib` pair.
fn iq4xs_scale(b: &[u8], sh: u16, ib: usize, h: usize) -> i16 {
    if h == 0 {
        ((b[4 + ib / 2] & 15) as u16 | ((sh << 4) & 48)) as i16 - 32
    } else {
        ((b[4 + ib / 2] >> 4) as u16 | ((sh << 2) & 48)) as i16 - 32
    }
}
/// IQ4_NL rows specialised on the token count; the same operations in the same order per token.
#[target_feature(enable = "avx2,fma,f16c")]
pub(in super::super) unsafe fn iq4nl(row: &[u8], ys: &[&[Q8Zero]], out: &mut [f32], single: bool) {
    unsafe {
        match ys.len() {
            1 => iq4nl_n::<1>(row, ys, out, single),
            2 => iq4nl_n::<2>(row, ys, out, single),
            3 => iq4nl_n::<3>(row, ys, out, single),
            4 => iq4nl_n::<4>(row, ys, out, single),
            5 => iq4nl_n::<5>(row, ys, out, single),
            6 => iq4nl_n::<6>(row, ys, out, single),
            7 => iq4nl_n::<7>(row, ys, out, single),
            8 => iq4nl_n::<8>(row, ys, out, single),
            _ => panic!("iq4nl: 1..=8 tokens"),
        }
    }
}
