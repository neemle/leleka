//! Pins the legacy row leaves: rows longer than the 40-block activation are refused before any load, and the
//! row256 correction is one fused multiply-add, as in the pinned C++ reference.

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

// STRA-329: row256 (STRATA_CPU_YMM=1 on an AVX-512 CPU) fuses the weight-scale times activation-sum correction like
// expert.cpp:242/:294. With an all-zero activation the integer dots vanish, so the result is exactly -corr and the
// scalar model below is the whole kernel.
struct Row256Fixture {
    codes: Vec<u8>,
    scales: Vec<u8>,
    act: ActQ,
}

fn row256_fixture(next: &mut impl FnMut() -> u64, round: usize) -> Row256Fixture {
    let nb = 40usize;
    let mut scales = vec![0u8; nb * 2];
    let mut a = ActQ::default();
    let mut codes = vec![0u8; nb * 16];
    for v in codes.iter_mut() {
        *v = next() as u8;
    }
    for b in 0..nb {
        let e = 10 + (next() % 6) as u16;
        let m = (next() & 0x3ff) as u16;
        scales[b * 2..b * 2 + 2].copy_from_slice(&((e << 10) | m).to_le_bytes());
        for h in 0..2 {
            a.hx[b * 2 + h] = ((next() % 2_000_001) as f32 - 1_000_000.0) * (0.001 + 0.37 * round as f32);
        }
    }
    Row256Fixture { codes, scales, act: a }
}

fn row256_correction_chains(fx: &Row256Fixture) -> (f32, f32) {
    let (mut fused, mut unfused) = (0.0f32, 0.0f32);
    for b in 0..fx.scales.len() / 2 {
        let d = half(&fx.scales[b * 2..]);
        let s = fx.act.hx[b * 2] + fx.act.hx[b * 2 + 1];
        fused = d.mul_add(s, fused);
        unfused += d * s;
    }
    (fused, unfused)
}

fn row256_output(fx: &Row256Fixture) -> f32 {
    let mut out = [0.0f32];
    // SAFETY: legacy_supported() above; 40 blocks of 16 code bytes / 2 scale bytes, the ActQ holds 80 chunks.
    unsafe {
        row256(&fx.codes, &fx.scales, &[&fx.act], &mut out);
    }
    out[0]
}

#[test]
fn row256_correction_is_one_fused_multiply_add() {
    if !legacy_supported() {
        eprintln!("SKIP: Original AVX-512 capability required");
        return;
    }
    let mut seed = 0x0329_5eed_1234_abcdu64;
    let mut next = || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed
    };
    let mut differed = 0;
    for round in 0..8 {
        let fx = row256_fixture(&mut next, round);
        let (fused, unfused) = row256_correction_chains(&fx);
        let out = row256_output(&fx);
        assert_eq!(out.to_bits(), (-fused).to_bits(), "round {round}: -corr must be the fused chain");
        if fused.to_bits() != unfused.to_bits() {
            differed += 1;
        }
    }
    assert!(differed > 0, "the fixture must separate the fused and the unfused chain, or the test proves nothing");
}
