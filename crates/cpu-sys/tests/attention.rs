//! The attention helpers: the AVX2 level against the portable one and against f64 references, for
//! groups of heads that share the keys and values.

use leleka_cpu_sys as sys;

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn f32(&mut self, spread: f32) -> f32 {
        ((self.next() >> 40) as f32 / (1u64 << 24) as f32 - 0.5) * 2.0 * spread
    }
}

/// (heads, head width, stride, positions): odd widths, strides wider than the head, blocks that do not
/// divide the position count, and the empty case.
const SHAPES: [(usize, usize, usize, usize); 9] = [
    (8, 64, 512, 37),
    (1, 64, 64, 5),
    (8, 64, 512, 16),
    (8, 64, 512, 17),
    (3, 8, 8, 1),
    (2, 13, 20, 9),
    (4, 100, 128, 33),
    (2, 1, 1, 4),
    (8, 64, 512, 0),
];

#[test]
fn scores_match_an_f64_reference_for_groups_of_heads() {
    let mut rng = Rng(11);
    for (heads, hd, stride, n) in SHAPES {
        let q: Vec<f32> = (0..heads * hd).map(|_| rng.f32(2.0)).collect();
        let extent = if n == 0 { 0 } else { (n - 1) * stride + hd };
        let keys: Vec<f32> = (0..extent).map(|_| rng.f32(2.0)).collect();
        let mut out_s = vec![0f32; heads * n];
        sys::attn_scores_scalar(&q, heads, &keys, stride, n, 0.125, &mut out_s).unwrap();
        let mut out_v = out_s.clone();
        if sys::avx2_available() {
            out_v.fill(f32::NAN);
            sys::attn_scores_avx2(&q, heads, &keys, stride, n, 0.125, &mut out_v).unwrap();
        }
        for g in 0..heads {
            for i in 0..n {
                let terms: Vec<f64> = (0..hd)
                    .map(|j| f64::from(q[g * hd + j]) * f64::from(keys[i * stride + j]))
                    .collect();
                let exact = terms.iter().sum::<f64>() * 0.125;
                let mag = terms.iter().map(|t| t.abs()).sum::<f64>() * 0.125;
                let tol = mag * (hd as f64 + 8.0) * 2f64.powi(-23);
                assert!(
                    (f64::from(out_s[g * n + i]) - exact).abs() <= tol,
                    "scalar {heads}x{hd} head {g} #{i}"
                );
                assert!(
                    (f64::from(out_v[g * n + i]) - exact).abs() <= tol,
                    "avx2 {heads}x{hd} head {g} #{i}"
                );
            }
        }
    }
}

#[test]
fn weighted_sums_match_an_f64_reference_for_groups_of_heads() {
    let mut rng = Rng(23);
    for (heads, hd, stride, n) in SHAPES {
        let weights: Vec<f32> = (0..heads * n).map(|_| rng.f32(1.0).abs()).collect();
        let extent = if n == 0 { 0 } else { (n - 1) * stride + hd };
        let values: Vec<f32> = (0..extent).map(|_| rng.f32(3.0)).collect();
        let mut out_s = vec![7f32; heads * hd];
        sys::attn_weighted_sum_scalar(&weights, heads, n, &values, stride, &mut out_s).unwrap();
        let mut out_v = out_s.clone();
        if sys::avx2_available() {
            out_v.fill(f32::NAN);
            sys::attn_weighted_sum_avx2(&weights, heads, n, &values, stride, &mut out_v).unwrap();
        }
        for g in 0..heads {
            for j in 0..hd {
                let terms: Vec<f64> = (0..n)
                    .map(|i| f64::from(weights[g * n + i]) * f64::from(values[i * stride + j]))
                    .collect();
                let exact: f64 = terms.iter().sum();
                let mag: f64 = terms.iter().map(|t| t.abs()).sum();
                let tol = mag * (n as f64 + 8.0) * 2f64.powi(-23);
                assert!(
                    (f64::from(out_s[g * hd + j]) - exact).abs() <= tol,
                    "scalar {heads}x{hd} head {g} col {j}"
                );
                assert!(
                    (f64::from(out_v[g * hd + j]) - exact).abs() <= tol,
                    "avx2 {heads}x{hd} head {g} col {j}"
                );
            }
        }
    }
}

#[test]
fn the_vector_exp_is_accurate_and_flushes_deep_underflow_to_zero() {
    if !sys::avx2_available() {
        return;
    }
    let mut rng = Rng(5);
    let mut inputs: Vec<f32> = (0..20_000).map(|_| rng.f32(20.0) - 10.0).collect();
    inputs.extend([
        0.0,
        -0.0,
        1e-8,
        -1e-8,
        88.0,
        -86.9,
        -87.5,
        -200.0,
        f32::NEG_INFINITY,
        0.5,
        -0.5,
        1.0,
    ]);
    inputs.truncate(inputs.len() / 8 * 8 + 3); // a ragged tail
    let max = 3.0f32;
    let mut vec_out = inputs.clone();
    let mut scalar_out = inputs.clone();
    let sv = sys::exp_shift_sum_avx2(&mut vec_out, max).unwrap();
    let ss = sys::exp_shift_sum_scalar(&mut scalar_out, max).unwrap();
    for (i, x) in inputs.iter().enumerate() {
        // the kernel subtracts in f32, so the argument it exponentiates is the f32 difference
        let exact = f64::from(*x - max).exp();
        let got = f64::from(vec_out[i]);
        if *x - max < -87.0 {
            assert!(
                vec_out[i] == 0.0 || (got - exact).abs() <= exact * 3e-7 + 1e-37,
                "{x}: {got} vs {exact}"
            );
        } else {
            assert!((got - exact).abs() <= exact * 3e-7, "{x}: {got} vs {exact}");
        }
    }
    assert!((f64::from(sv) - f64::from(ss)).abs() <= f64::from(ss) * 1e-4);
}

#[test]
fn bad_shapes_are_refused_before_any_read() {
    let q = [1.0f32; 16]; // two heads of width 8
    let keys = [0.0f32; 20];
    let mut out = [0.0f32; 6];
    let check = |name: &str, result: Result<(), sys::KernelError>| {
        assert_eq!(result, Err(sys::KernelError::LengthMismatch), "{name}");
    };
    // three positions at stride 8 need 8 * 2 + 8 = 24 floats
    check(
        "keys too short",
        sys::attn_scores_scalar(&q, 2, &keys, 8, 3, 1.0, &mut out),
    );
    check(
        "output too short",
        sys::attn_scores_scalar(&q, 2, &keys, 8, 2, 1.0, &mut out[..3]),
    );
    check(
        "no heads",
        sys::attn_scores_scalar(&q, 0, &keys, 8, 2, 1.0, &mut out),
    );
    check(
        "heads do not divide q",
        sys::attn_scores_scalar(&q, 3, &keys, 8, 2, 1.0, &mut out),
    );
    check(
        "empty q",
        sys::attn_scores_scalar(&[], 1, &keys, 8, 2, 1.0, &mut out),
    );
    check(
        "stride overflow",
        sys::attn_scores_scalar(&q, 2, &keys, usize::MAX, 3, 1.0, &mut out),
    );
    let mut o = [0.0f32; 16];
    check(
        "weights too short",
        sys::attn_weighted_sum_scalar(&[1.0; 5], 2, 3, &keys, 4, &mut o),
    );
    check(
        "values too short",
        sys::attn_weighted_sum_scalar(&[1.0; 6], 2, 3, &keys[..10], 8, &mut o),
    );
    check(
        "no heads",
        sys::attn_weighted_sum_scalar(&[1.0; 6], 0, 3, &keys, 4, &mut o),
    );
    if sys::avx2_available() {
        check(
            "avx2 keys too short",
            sys::attn_scores_avx2(&q, 2, &keys, 8, 3, 1.0, &mut out),
        );
        check(
            "avx2 values too short",
            sys::attn_weighted_sum_avx2(&[1.0; 6], 2, 3, &keys[..10], 8, &mut o),
        );
    }
}
