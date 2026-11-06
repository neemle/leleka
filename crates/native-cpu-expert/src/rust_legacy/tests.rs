//! Moved out of the parent file by STRA-338 (same module path as before).

use super::*;
use std::panic::{AssertUnwindSafe, catch_unwind};
// The AVX-512 row leaves load a.q / a.scale / a.hx for every 8-byte-code block pair of the row: more than 40 blocks
// would read past the ActQ, so the leaves refuse it before the first load (the exact-fit 640 B / 80 B row still runs).
#[test]
fn leaf_rows_longer_than_the_activation_are_refused() {
    if !legacy_supported() {
        eprintln!("SKIP: Original AVX-512 capability required");
        return;
    }
    let a = ActQ::default();
    let mut out = [0.0f32];
    let (codes, scales) = (vec![0u8; 41 * 16], vec![0u8; 41 * 2]);
    for oracle in [false, true] {
        assert!(
            catch_unwind(AssertUnwindSafe(|| row(&codes, &scales, &[&a], &mut out, oracle))).is_err(),
            "41 blocks, oracle={oracle}"
        );
        assert!(
            catch_unwind(AssertUnwindSafe(|| row(&codes[..40 * 16], &scales[..40 * 2], &[&a], &mut out, oracle)))
                .is_ok(),
            "40 blocks, oracle={oracle}"
        );
    }
}

fn xorshift(s: &mut u64) -> u64 {
    *s ^= *s << 13;
    *s ^= *s >> 7;
    *s ^= *s << 17;
    *s
}
/// One round of the correction fixture: 40 random code blocks, finite FP16 scales, and an activation that carries only
/// `hx` (scaled by the round), so the integer dots vanish.
fn correction_case(round: usize, seed: &mut u64) -> (Vec<u8>, Vec<u8>, ActQ) {
    let nb = 40usize;
    let mut scales = vec![0u8; nb * 2];
    let mut a = ActQ::default();
    let mut codes = vec![0u8; nb * 16];
    for v in codes.iter_mut() {
        *v = xorshift(seed) as u8;
    }
    for b in 0..nb {
        let e = 10 + (xorshift(seed) % 6) as u16;
        let m = (xorshift(seed) & 0x3ff) as u16;
        scales[b * 2..b * 2 + 2].copy_from_slice(&((e << 10) | m).to_le_bytes());
        for h in 0..2 {
            a.hx[b * 2 + h] = ((xorshift(seed) % 2_000_001) as f32 - 1_000_000.0) * (0.001 + 0.37 * round as f32);
        }
    }
    (codes, scales, a)
}
/// The scalar model of the correction chain `corr += d * (hx0 + hx1)`: fused, and as a separate multiply and add.
fn correction_chains(scales: &[u8], a: &ActQ) -> (f32, f32) {
    let (mut fused, mut unfused) = (0.0f32, 0.0f32);
    for b in 0..scales.len() / 2 {
        let d = half(&scales[b * 2..]);
        let s = a.hx[b * 2] + a.hx[b * 2 + 1];
        fused = d.mul_add(s, fused);
        unfused += d * s;
    }
    (fused, unfused)
}
// STRA-329: row256 (STRATA_CPU_YMM=1 on an AVX-512 CPU) fuses the weight-scale times activation-sum correction like
// expert.cpp:242/:294. With an all-zero activation the integer dots vanish, so the result is exactly -corr and the
// scalar model below is the whole kernel.
#[test]
fn row256_correction_is_one_fused_multiply_add() {
    if !legacy_supported() {
        eprintln!("SKIP: Original AVX-512 capability required");
        return;
    }
    let mut seed = 0x0329_5eed_1234_abcdu64;
    let mut differed = 0;
    for round in 0..8 {
        let (codes, scales, a) = correction_case(round, &mut seed);
        let (fused, unfused) = correction_chains(&scales, &a);
        let mut out = [0.0f32];
        // SAFETY: legacy_supported() above; 40 blocks of 16 code bytes / 2 scale bytes, the ActQ holds 80 chunks.
        unsafe {
            row256(&codes, &scales, &[&a], &mut out);
        }
        assert_eq!(out[0].to_bits(), (-fused).to_bits(), "round {round}: -corr must be the fused chain");
        differed += (fused.to_bits() != unfused.to_bits()) as usize;
    }
    assert!(differed > 0, "the fixture must separate the fused and the unfused chain, or the test proves nothing");
}
