//! Moved out of rust_quant.rs by STRA-338 (same module path as before).

use super::*;
// Original expert.cpp scalar rule, evaluated FIRST without SIMD quantization.
// This bounded transport-free oracle covers tie rounding and the whole public
// activation extent. It does not qualify IQ dots or model output.
fn original_scalar(x: &[f32]) -> ActQ {
    let mut a = ActQ::default();
    a.nchunks = (x.len() / 32) as i32;
    for (k, xb) in x.chunks_exact(32).enumerate() {
        let mut maximum = 0.0f32;
        for &value in xb {
            maximum = maximum.max(value.abs());
        }
        let scale = if maximum > 0.0 { maximum / 127.0 } else { 0.0 };
        let inv = if scale > 0.0 { 1.0 / scale } else { 0.0 };
        let mut sum = 0i32;
        for (j, &value) in xb.iter().enumerate() {
            let t = value * inv;
            let rounded = t + if t >= 0.0 { 0.5 } else { -0.5 };
            let q = (rounded as i32).clamp(-127, 127);
            a.q[k * 32 + j] = q as i8;
            sum += q;
        }
        a.scale[k] = scale;
        a.sum[k] = sum;
        a.hx[k] = scale * sum as f32;
    }
    a
}
fn exact(actual: &ActQ, expected: &ActQ, n: usize) {
    assert_eq!(actual.nchunks, expected.nchunks);
    assert_eq!(&actual.q[..n], &expected.q[..n]);
    assert_eq!(&actual.sum[..n / 32], &expected.sum[..n / 32]);
    for k in 0..n / 32 {
        assert_eq!(actual.scale[k].to_bits(), expected.scale[k].to_bits());
        assert_eq!(actual.hx[k].to_bits(), expected.hx[k].to_bits());
    }
}
/// The first eight lanes of every chunk of the tie fixture: the fixed tie and zero cases.
const TIES: [f32; 8] = [127.0, -127.0, 0.5, -0.5, 1.5, -1.5, 0.0, -0.0];
/// Value `i` of the tie fixture.
fn tie_value(i: usize, changed: bool) -> f32 {
    match TIES.get(i % 32) {
        Some(&tie) => tie,
        None if changed => (i % 61) as f32 - 30.0,
        None => (i % 47) as f32 - 23.0,
    }
}
fn tie_fixture(n: usize, changed: bool) -> Vec<f32> {
    (0..n).map(|i| tie_value(i, changed)).collect()
}
fn check_avx2(x: &[f32], actual: &mut ActQ, expected: &ActQ, n: usize) {
    // SAFETY: actual CPUID/XCR0 admission by the caller; whole sanitized arrays.
    unsafe {
        q8_one_avx2(x, actual);
    }
    exact(actual, expected, n);
}
fn check_avx512(x: &[f32], actual: &mut ActQ, expected: &ActQ, n: usize) {
    // SAFETY: avx512_ok() and dq_ok() admitted by the caller; whole sanitized arrays.
    unsafe {
        q8_one_avx512(x, actual);
    }
    exact(actual, expected, n);
}
fn check_tie_case(n: usize, changed: bool) {
    let mut x = tie_fixture(n, changed);
    let expected = original_scalar(&x);
    let mut actual = ActQ::default();
    check_avx2(&x, &mut actual, &expected, n);
    if super::super::rust_simd::avx512_ok() && super::super::rust_simd::dq_ok() {
        check_avx512(&x, &mut actual, &expected, n);
    }
    x.fill(-0.0);
    let expected = original_scalar(&x);
    check_avx2(&x, &mut actual, &expected, n);
}
#[test]
fn original_scalar_first_q8_one_ties_zero_and_full_rows() {
    if !super::super::rust_simd::avx2_ok() {
        eprintln!("SKIP: Original AVX2/F16C/FMA capability required");
        return;
    }
    for n in [640usize, 2560] {
        for changed in [false, true] {
            check_tie_case(n, changed);
        }
    }
}
