//! Tests that pin the IQ kernels: IQ3 single- and multi-token summation trees are bitwise equal, the AVX2 IQ4_XS
//! multi-token kernel matches a scalar model of the original row_dot bit for bit, plus a timing bench for IQ3.

use super::super::rust_quant::q8_k;
use super::*;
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
// Scalar model of iq_avx2.cpp row_dot<23,NT> (non-EX): per block one int32 accumulator per lane, sum over the 8
// sub-blocks of (ls-32) * (4 consecutive signed-codebook x activation products), then ONE fma per block and lane,
// then the original hsum.
fn model_iq4xs(row: &[u8], y: &[Q8K]) -> f32 {
    let mut acc = [0.0f32; 8];
    for (i, b) in row.chunks_exact(136).enumerate() {
        let d = h2f(u16(b, 0));
        let sh = u16(b, 2);
        let mut ai = [0i32; 8];
        for hh in 0..8 {
            let ls = (((b[4 + hh / 2] >> (4 * (hh & 1))) & 15) as i32) | ((((sh >> (2 * hh)) & 3) as i32) << 4);
            let sc = ls - 32;
            let w = |e: usize| -> i32 {
                let by = b[8 + 16 * hh + (e & 15)];
                (KVALUES_IQ4NL[if e < 16 { by & 15 } else { by >> 4 } as usize]) as i32
            };
            for l in 0..8 {
                let mut s = 0i32;
                for k in 0..4 {
                    let e = 4 * l + k;
                    s += w(e) * y[i].qs[32 * hh + e] as i32;
                }
                ai[l] += sc * s;
            }
        }
        for l in 0..8 {
            acc[l] = (d * y[i].d).mul_add(ai[l] as f32, acc[l]);
        }
    }
    let h = [acc[0] + acc[4], acc[1] + acc[5], acc[2] + acc[6], acc[3] + acc[7]];
    (h[0] + h[1]) + (h[2] + h[3])
}
fn random_rows(t: i32, nb: usize, rows: usize, seed: &mut u64) -> Vec<u8> {
    let bytes = format_bytes(t);
    let mut row = vec![0u8; rows * nb * bytes];
    for v in row.iter_mut() {
        *v = xorshift(seed) as u8;
    }
    for b in row.chunks_exact_mut(bytes) {
        let e = 8 + (xorshift(seed) % 8) as u16;
        let m = (xorshift(seed) & 0x3ff) as u16;
        b[..2].copy_from_slice(&((e << 10) | m).to_le_bytes());
    }
    row
}
fn random_act(nb: usize, scale: f32, seed: &mut u64) -> Vec<Q8K> {
    let x: Vec<f32> = (0..nb * 256).map(|_| ((xorshift(seed) % 20001) as f32 - 10000.0) * scale).collect();
    let mut y = vec![Q8K::default(); nb];
    q8_k(&x, &mut y);
    y
}
// The register-built IQ3 single-token tree against the generic one: every row of random blocks (all grid indices, high
// bits, sign words and scales) and activations of several magnitudes, compared bit for bit.
fn assert_iq3_row_equal(t: i32, r: &[u8], y: &[Q8K], round: i32) {
    // SAFETY: avx2_ok() is checked by the caller; every row is nb whole blocks and y has nb blocks.
    let (a, b) = unsafe {
        (dot_single_generic(t, r, y), if t == 21 { dot_single_iq3::<21>(r, y) } else { dot_single_iq3::<18>(r, y) })
    };
    assert_eq!(a.to_bits(), b.to_bits(), "type {t} round {round}");
}
fn assert_iq3_round_equal(t: i32, round: i32, seed: &mut u64) {
    let nb = 10usize;
    let rows = 64;
    let w = random_rows(t, nb, rows, seed);
    let y = random_act(nb, 0.0001 + round as f32 * 0.37, seed);
    for r in w.chunks_exact(nb * format_bytes(t)) {
        assert_iq3_row_equal(t, r, &y, round);
    }
}
#[test]
fn iq3_single_trees_are_bitwise_equal() {
    if !super::super::rust_simd::avx2_ok() {
        eprintln!("SKIP: Original AVX2/F16C/FMA capability required");
        return;
    }
    let mut seed = 0x1d3_5eed_0bad_cafeu64;
    for t in [21, 18] {
        for round in 0..8 {
            assert_iq3_round_equal(t, round, &mut seed);
        }
    }
}
struct IqBench {
    nb: usize,
    experts: usize,
    w: Vec<u8>,
    y: Vec<Q8K>,
}
impl IqBench {
    fn row_bytes(&self) -> usize {
        self.nb * format_bytes(21)
    }
}
// Runs `f` over every row of `w` (chunks of `rb` bytes) and returns the sum and the elapsed seconds.
fn bench_time(w: &[u8], rb: usize, mut f: impl FnMut(&[u8]) -> f32) -> (f32, f64) {
    let start = std::time::Instant::now();
    let mut s = 0.0f32;
    for r in w.chunks_exact(rb) {
        s += f(r);
    }
    (s, start.elapsed().as_secs_f64())
}
fn bench_single(pass: i32, b: &IqBench) {
    for (name, fast) in [("generic", false), ("iq3", true)] {
        let (s, el) = bench_time(&b.w, b.row_bytes(), |r| unsafe {
            if fast { dot_single_iq3::<21>(r, &b.y) } else { dot_single_generic(21, r, &b.y) }
        });
        eprintln!(
            "pass {pass} {name}: {:.1} us per expert gate+up, {:.2} GB/s (sum {s})",
            el * 1e6 / b.experts as f64,
            b.w.len() as f64 / el / 1e9
        );
    }
}
fn bench_multi512(pass: i32, b: &IqBench, seed: &mut u64) {
    if !(super::super::rust_simd::avx512_ok() && super::super::rust_simd::dq_ok()) {
        return;
    }
    let y2 = random_act(b.nb, 0.01, seed);
    let ys = [b.y.as_slice(), y2.as_slice()];
    for (label, register) in [("stack", false), ("register", true)] {
        let (s, el) = bench_time(&b.w, b.row_bytes(), |r| {
            let mut o = [0.0f32; 2];
            unsafe {
                dot_multi512_impl::<21, 2>(r, &ys, &mut o, register);
            }
            o[0]
        });
        eprintln!(
            "pass {pass} multi512 x2 {label}: {:.1} us per expert gate+up (sum {s})",
            el * 1e6 / b.experts as f64
        );
    }
}
// The down rows of the same experts: H=2560 rows of IQ4_NL over FF=640 (20 blocks of 18 bytes), one token.
fn bench_down(pass: i32, b: &IqBench, seed: &mut u64) {
    let dn = random_iq4nl(2560 * b.experts, 20, seed);
    let hq = random_q8zero(20, seed);
    let (s, el) = bench_time(&dn, 20 * 18, |r| {
        let mut o = [0.0f32];
        unsafe {
            iq4nl(r, &[hq.as_slice()], &mut o, true);
        }
        o[0]
    });
    eprintln!(
        "pass {pass} iq4nl down x1: {:.1} us per expert down, {:.2} GB/s (sum {s})",
        el * 1e6 / b.experts as f64,
        dn.len() as f64 / el / 1e9
    );
}
// Throughput of one token's gate+up rows (FF=640 rows x 2 matrices of H=2560) over 48 distinct experts (past the L3),
// generic against register-built, one thread.
// `cargo test --release -p leleka-native-cpu-expert iq3_single_bench -- --ignored --nocapture`
#[test]
#[ignore = "benchmark"]
fn iq3_single_bench() {
    if !super::super::rust_simd::avx2_ok() {
        eprintln!("SKIP");
        return;
    }
    let mut seed = 42u64;
    let (nb, experts, rows) = (10usize, 48usize, 1280usize);
    let w = random_rows(21, nb, rows * experts, &mut seed);
    let y = random_act(nb, 0.01, &mut seed);
    let b = IqBench { nb, experts, w, y };
    for pass in 0..3 {
        bench_single(pass, &b);
        bench_multi512(pass, &b, &mut seed);
        bench_down(pass, &b, &mut seed);
    }
}
fn random_iq4nl(rows: usize, nb: usize, seed: &mut u64) -> Vec<u8> {
    let mut v = vec![0u8; rows * nb * 18];
    for x in v.iter_mut() {
        *x = xorshift(seed) as u8;
    }
    for b in v.chunks_exact_mut(18) {
        let e = 8 + (xorshift(seed) % 8) as u16;
        let m = (xorshift(seed) & 0x3ff) as u16;
        b[..2].copy_from_slice(&((e << 10) | m).to_le_bytes());
    }
    v
}
fn random_q8zero(nb: usize, seed: &mut u64) -> Vec<Q8Zero> {
    let mut v = vec![Q8Zero::default(); nb];
    for b in v.iter_mut() {
        b.d = 0x3c00;
        for q in b.qs.iter_mut() {
            *q = xorshift(seed) as i8;
        }
    }
    v
}
macro_rules! cmp {
    ($nb:expr,$T:literal,$N:literal,$w:expr,$ys:expr) => {{
        let mut a = [0.0f32; $N];
        let mut b = [0.0f32; $N];
        for r in $w.chunks_exact($nb * format_bytes($T)) {
            unsafe {
                dot_multi512_impl::<$T, $N>(r, &$ys[..$N], &mut a, false);
                dot_multi512_impl::<$T, $N>(r, &$ys[..$N], &mut b, true);
            }
            for k in 0..$N {
                assert_eq!(a[k].to_bits(), b[k].to_bits(), "type {} tokens {} token {k}", $T, $N);
            }
        }
    }};
}
fn assert_iq3_multi_round_equal(round: i32, seed: &mut u64) {
    let nb = 10usize;
    let acts: Vec<Vec<Q8K>> = (0..4).map(|k| random_act(nb, 0.0003 + (round * 4 + k) as f32 * 0.21, seed)).collect();
    let ys: Vec<&[Q8K]> = acts.iter().map(|y| y.as_slice()).collect();
    let w21 = random_rows(21, nb, 32, seed);
    let w18 = random_rows(18, nb, 32, seed);
    cmp!(nb, 21, 1, w21, ys);
    cmp!(nb, 21, 2, w21, ys);
    cmp!(nb, 21, 3, w21, ys);
    cmp!(nb, 21, 4, w21, ys);
    cmp!(nb, 18, 1, w18, ys);
    cmp!(nb, 18, 2, w18, ys);
    cmp!(nb, 18, 3, w18, ys);
    cmp!(nb, 18, 4, w18, ys);
}
#[test]
fn iq3_multi_trees_are_bitwise_equal() {
    if !(super::super::rust_simd::avx512_ok() && super::super::rust_simd::dq_ok()) {
        eprintln!("SKIP: AVX-512");
        return;
    }
    let mut seed = 0x3e3e_5eed_7777_0001u64;
    for round in 0..6 {
        assert_iq3_multi_round_equal(round, &mut seed);
    }
}
fn assert_iq4xs_tokens_match_model(row: &[u8], ys: &[Vec<Q8K>], nt: usize, round: i32) {
    let refs: Vec<&[Q8K]> = ys[..nt].iter().map(|y| y.as_slice()).collect();
    let mut out = vec![0.0f32; nt];
    // SAFETY: avx2_ok() is checked by the caller; row is exactly nb blocks of 136 bytes and every Q8K row has nb
    // blocks.
    unsafe {
        dot_multi256(23, row, &refs, &mut out);
    }
    for t in 0..nt {
        assert_eq!(out[t].to_bits(), model_iq4xs(row, &ys[t]).to_bits(), "round {round} nt {nt} token {t}");
    }
}
// IQ4_XS gate/up rows at two or more tokens on the AVX2 tree take the multi-token kernel (iq_avx2.cpp
// iq256_gu_rows, native_expert.cpp `!cpu512 && iq256_supported(23)`), not ggml's single-token dot: its last bits
// differ, and a Q2_0 down projection (not requantized to int8 as IQ4_NL's is) exposed it in KAB1 (STRA-324: cases
// 23-42-r2/r3/r8).
#[test]
fn iq4xs_multi_token_avx2_kernel_matches_the_scalar_model_bitwise() {
    if !super::super::rust_simd::avx2_ok() {
        eprintln!("SKIP: Original AVX2/F16C/FMA capability required");
        return;
    }
    let mut seed = 0x5eed_1234_abcd_ef01u64;
    let nb = 10usize;
    for round in 0..6 {
        let row = random_rows(23, nb, 1, &mut seed);
        let ys: Vec<Vec<Q8K>> = (0..8).map(|_| random_act(nb, 0.001 + (round as f32), &mut seed)).collect();
        for nt in [1usize, 2, 3, 5, 8] {
            assert_iq4xs_tokens_match_model(&row, &ys, nt, round);
        }
    }
}
