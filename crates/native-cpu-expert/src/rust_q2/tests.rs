//! Moved out of rust_q2.rs by STRA-338 (same module path as before).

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
// Scalar model of q2_avx2.cpp row_multi (the AVX2 tree): per 32-value chunk and lane (4 consecutive code x activation
// products, exact in int32), `acc = fma(d*scale, float(sum), acc)` twice per block, the correction chain `corr` fused
// (`fused`) or as a separate mul+add, the reduction ((l0+l4)+(l2+l6)) + ((l1+l5)+(l3+l7)), result minus corr.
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
/// Eight activations of `n` values each (token `tok` scaled by `1 + tok`), quantized by the AVX2 q8_one leaf.
fn random_acts(n: usize, seed: &mut u64) -> Vec<ActQ> {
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
/// A row of `nb` Q2_0 blocks: random bytes, with a finite normal FP16 scale at the start of each block.
fn random_row(nb: usize, seed: &mut u64) -> Vec<u8> {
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
/// Compare dot256 on `nt` tokens with the fused model; the count of tokens where the unfused model differs.
fn check_tokens(row: &[u8], acts: &[ActQ], nb: usize, nt: usize) -> usize {
    let refs: Vec<&ActQ> = acts[..nt].iter().collect();
    let mut out = vec![0.0f32; nt];
    // SAFETY: avx2_ok() by the caller; rows have at most 40 blocks and at most 8 tokens.
    unsafe {
        dot256(row, &refs, &mut out);
    }
    let mut differs = 0;
    for t in 0..nt {
        assert_eq!(out[t].to_bits(), model(row, &acts[t], true).to_bits(), "blocks {nb} nt {nt} token {t}");
        differs += (model(row, &acts[t], false).to_bits() != out[t].to_bits()) as usize;
    }
    differs
}
// The Q2_0 AVX2 tree (gate/up: 40 blocks, down: 10 blocks of the hidden), 1..8 tokens, against the scalar model of the
// pinned C++ AVX2 row kernel. The correction `corr += d*(hx0+hx1)` is fused there (GCC contracts it under -mfma) and in
// the AVX-512 tree; a separate mul+add (the first Rust port) differed in the last bits of 20 of 40 KAB1 cases (every
// Q2_0 down, STRA-324). The check that the unfused model differs keeps this test sensitive to that change.
#[test]
fn avx2_tree_matches_the_pinned_cpp_row_kernel_model_for_gate_up_and_down_rows() {
    if !super::super::rust_simd::avx2_ok() {
        eprintln!("SKIP: Original AVX2/F16C/FMA capability required");
        return;
    }
    let mut seed = 0x0123_4567_89ab_cdefu64;
    let mut unfused_differs = 0usize;
    for (nb, n) in [(10usize, 640usize), (40, 2560)] {
        let acts = random_acts(n, &mut seed);
        for _ in 0..8 {
            let row = random_row(nb, &mut seed);
            for nt in 1..=8usize {
                unfused_differs += check_tokens(&row, &acts, nb, nt);
            }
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
