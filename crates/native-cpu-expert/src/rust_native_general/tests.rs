//! Moved out of the parent file by STRA-338 (same module path as before).

use super::super::rust_simd::{Dispatch, avx2_ok, avx512_ok};
use super::*;
fn xorshift(s: &mut u64) -> u64 {
    *s ^= *s << 13;
    *s ^= *s >> 7;
    *s ^= *s << 17;
    *s
}
fn dispatch_of(iq512: bool, iq256: bool, avx512: bool) -> Dispatch {
    Dispatch { iq512, iq256, iq4nl: true, mt_min: 2, gather: false, prefetch: 0, avx512 }
}
// native_expert.cpp native_gu_rows: `nt >= mt_min && (iq512_supported || (!cpu512 && iq256_supported))`, then AVX-512
// kernel first, else AVX2.
#[test]
fn gu_multi_route_follows_native_gu_rows() {
    let avx2_tree = dispatch_of(false, true, false);
    let avx512_tree = dispatch_of(true, true, true);
    let no_iq512 = dispatch_of(false, true, true);
    let no_iq256 = dispatch_of(true, false, true);
    let no_iq256_avx2 = dispatch_of(false, false, false);
    for k in [16, 17, 18, 21, 22] {
        assert_eq!(gu_multi_route(k, 2, &avx2_tree), Some(false), "k {k} avx2 tree");
        assert_eq!(gu_multi_route(k, 1, &avx2_tree), None, "k {k} one token is ggml's dot");
        assert_eq!(gu_multi_route(k, 3, &avx512_tree), Some(true), "k {k} avx512 tree");
        assert_eq!(gu_multi_route(k, 3, &no_iq512), Some(false), "k {k} STRATA_NO_IQ512");
        assert_eq!(gu_multi_route(k, 3, &no_iq256), Some(true), "k {k} STRATA_NO_IQ256 keeps the 512-bit kernel");
        assert_eq!(gu_multi_route(k, 3, &no_iq256_avx2), None);
    }
    // IQ4_XS: the 256-bit kernel only, and only where there is no AVX-512 CPU (an AVX-512 CPU keeps ggml's dot for it).
    assert_eq!(gu_multi_route(23, 2, &avx2_tree), Some(false));
    assert_eq!(gu_multi_route(23, 8, &avx2_tree), Some(false));
    assert_eq!(gu_multi_route(23, 1, &avx2_tree), None);
    assert_eq!(gu_multi_route(23, 3, &avx512_tree), None);
    assert_eq!(gu_multi_route(23, 3, &no_iq512), None);
    assert_eq!(gu_multi_route(23, 3, &no_iq256_avx2), None);
    for k in [2, 12, 20, 42] {
        assert_eq!(gu_multi_route(k, 4, &avx2_tree), None, "k {k} has no multi-token IQ kernel");
    }
}
const IQ4XS_TEST: &str = "iq4xs_gate_up_at_two_or_more_tokens_takes_the_avx2_multi_token_kernel";
/// Re-run this test in a child process with STRATA_FORCE_AVX2=1, so the AVX2 tree is chosen on an AVX-512 CPU.
fn rerun_on_avx2_tree() {
    assert!(std::env::var_os("LELEKA_TEST_AVX2_CHILD").is_none(), "STRATA_FORCE_AVX2=1 did not select the AVX2 tree");
    let path = module_path!();
    let path = &path[path.find("::").unwrap() + 2..];
    let status = std::process::Command::new(std::env::current_exe().unwrap())
        .args(["--exact", &format!("{path}::{IQ4XS_TEST}"), "--nocapture"])
        .env("STRATA_FORCE_AVX2", "1")
        .env("LELEKA_TEST_AVX2_CHILD", "1")
        .status()
        .unwrap();
    assert!(status.success(), "child run on the AVX2 tree failed");
}
/// A random IQ4_XS gate/up blob whose block scales are finite normal FP16 values.
fn random_blob(f: &NativeFormat, seed: &mut u64) -> Vec<u8> {
    let mut blob = vec![0u8; f.bytes];
    for v in blob.iter_mut() {
        *v = xorshift(seed) as u8;
    }
    for b in blob[..f.down_offset].chunks_exact_mut(136) {
        let e = 8 + (xorshift(seed) % 8) as u16;
        let m = (xorshift(seed) & 0x3ff) as u16;
        b[..2].copy_from_slice(&((e << 10) | m).to_le_bytes());
    }
    blob
}
/// `nt` activations of `n_embd` random values, scaled by the round, quantized for IQ4_XS.
fn quantized_acts(nt: usize, n_embd: usize, round: usize, seed: &mut u64) -> Vec<NativeActivation> {
    let mut acts: Vec<NativeActivation> = (0..nt).map(|_| NativeActivation::default()).collect();
    for a in acts.iter_mut() {
        let x: Vec<f32> =
            (0..n_embd).map(|_| ((xorshift(seed) % 20001) as f32 - 10000.0) * (0.001 + round as f32)).collect();
        a.quantize(Kind::Iq4Xs, &x).unwrap();
    }
    acts
}
/// native_gu_rows over every row of `f`, one output vector per activation.
fn native_ff(f: &NativeFormat, blob: &[u8], acts: &[NativeActivation]) -> Vec<Vec<f32>> {
    let refs: Vec<&NativeActivation> = acts.iter().collect();
    let mut ff = vec![vec![0.0f32; f.n_ff]; acts.len()];
    let mut outs: Vec<&mut [f32]> = ff.iter_mut().map(|v| v.as_mut_slice()).collect();
    native_gu_rows(f, blob, &refs, &mut outs, 0, f.n_ff).unwrap();
    ff
}
/// The Q8K blocks `quantize(Iq4Xs, n_embd)` wrote at the start of each activation.
fn q8k_blocks(acts: &[NativeActivation], n_embd: usize) -> Vec<&[Q8K]> {
    // SAFETY: quantize(Iq4Xs, n_embd) wrote n_embd/256 Q8K blocks at offset 0 of the 64-aligned activation.
    acts.iter().map(|a| unsafe { std::slice::from_raw_parts(a.raw().as_ptr().cast::<Q8K>(), n_embd / 256) }).collect()
}
/// Row `r` of the gate and up dots through the AVX2 multi-token kernel, combined as `silu(gate) * up`.
fn reference_row(f: &NativeFormat, blob: &[u8], ys: &[&[Q8K]], r: usize) -> ([f32; 8], [f32; 8]) {
    let (mut g, mut u) = ([0.0f32; 8], [0.0f32; 8]);
    let nt = ys.len();
    // SAFETY: avx2_ok() by the caller; rows are whole IQ4_XS rows of the validated blob and every activation has
    // n_embd/256 blocks.
    unsafe {
        super::super::rust_iq::dot_multi256(23, &blob[r * f.gu_row..(r + 1) * f.gu_row], ys, &mut g[..nt]);
        let up = &blob[f.up_offset + r * f.gu_row..f.up_offset + (r + 1) * f.gu_row];
        super::super::rust_iq::dot_multi256(23, up, ys, &mut u[..nt]);
    }
    (g, u)
}
fn assert_rows_match(f: &NativeFormat, blob: &[u8], acts: &[NativeActivation], round: usize) {
    let nt = acts.len();
    let ff = native_ff(f, blob, acts);
    let ys = q8k_blocks(acts, f.n_embd);
    for r in 0..f.n_ff {
        let (g, u) = reference_row(f, blob, &ys, r);
        for (t, cells) in ff.iter().enumerate() {
            let expected = super::super::rust_simd::silu(g[t], u[t]);
            assert_eq!(cells[r].to_bits(), expected.to_bits(), "round {round} nt {nt} row {r} token {t}");
        }
    }
}
// Differential: native_gu_rows with an IQ4_XS gate/up at 2..8 tokens on the AVX2 tree == the multi-token kernel row by
// row. The tree is chosen once per process (OnceLock), so on an AVX-512 CPU the test re-runs itself in a child with
// STRATA_FORCE_AVX2=1.
#[test]
fn iq4xs_gate_up_at_two_or_more_tokens_takes_the_avx2_multi_token_kernel() {
    if !avx2_ok() {
        eprintln!("SKIP: Original AVX2/F16C/FMA capability required");
        return;
    }
    if avx512_ok() {
        rerun_on_avx2_tree();
        return;
    }
    let (n_embd, n_ff) = (512usize, 32usize);
    let f = NativeFormat::new(Kind::Iq4Xs, Kind::Iq4Nl, n_embd, n_ff).unwrap();
    let mut seed = 0x5eed_0329_abcd_ef01u64;
    for round in 0..3 {
        let blob = random_blob(&f, &mut seed);
        for nt in [2usize, 3, 5, 8] {
            let acts = quantized_acts(nt, n_embd, round, &mut seed);
            assert_rows_match(&f, &blob, &acts, round);
        }
    }
}
