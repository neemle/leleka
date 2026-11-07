//! MXFP4 x Q8_0 kernels against the pinned ggml reference code (llama.cpp commit
//! 3cf03257f219afbe7334045ff7c6a06ac68c627d, vendored in the control plane, reached through the
//! test-only `ggml-oracle` feature of leleka-cpu-sys).
//!
//! Rules written before the kernels were run:
//! * Per-block integer sums must be EXACTLY equal at every level and equal to a naive integer
//!   computation in this file. The table of MXFP4 values is read from ggml itself, not copied.
//! * The float result must satisfy |got - reference| <= (blocks + 16) * 2^-23 * sum|term|, where the
//!   reference is computed in f64 from ggml's own dequantized weights and activations and
//!   term = weight * activation. This allows float summation order and FMA to differ between levels.
//! * Single-term cases (scale conversion, half conversion) must match ggml EXACTLY.
//! * Activations are in [-127, 127] (the Q8_0 quantizer's range).

use leleka_cpu_kernels::{Dispatch, Isa, KernelError};
use leleka_cpu_sys::oracle;
use leleka_cpu_sys::{BLOCK_ELEMS, MXFP4_BLOCK_BYTES, Q8_0_BLOCK_BYTES};

struct Lcg(u64);

impl Lcg {
    fn next(&mut self) -> u64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        self.0 >> 11
    }
    fn unit(&mut self) -> f64 {
        (self.next() as f64 + 0.5) / (1u64 << 53) as f64
    }
    fn gauss(&mut self) -> f32 {
        let (a, b) = (self.unit(), self.unit());
        ((-2.0 * a.ln()).sqrt() * (2.0 * std::f64::consts::PI * b).cos()) as f32
    }
    fn byte(&mut self) -> u8 {
        (self.next() & 0xFF) as u8
    }
}

fn levels() -> Vec<Dispatch> {
    Isa::ALL
        .iter()
        .filter_map(|isa| Dispatch::with_isa(*isa).ok())
        .collect()
}

/// `(reference, sum of |terms|)` in f64 from ggml's dequantized values.
fn reference(x: &[u8], y: &[u8]) -> (f64, f64) {
    let w = oracle::dequantize_mxfp4(x);
    let a = oracle::dequantize_q8_0(y);
    assert_eq!(w.len(), a.len());
    let mut sum = 0f64;
    let mut abs = 0f64;
    for (wv, av) in w.iter().zip(&a) {
        let t = f64::from(*wv) * f64::from(*av);
        sum += t;
        abs += t.abs();
    }
    (sum, abs)
}

fn tolerance(blocks: usize, abs_sum: f64) -> f64 {
    (blocks as f64 + 16.0) * 2f64.powi(-23) * abs_sum
}

/// MXFP4 integer values as ggml defines them: dequantize a block whose scale is exactly 1.0
/// (E8M0 code 128 gives half-scale 1.0) with every nibble value present.
fn ggml_kvalues() -> [i32; 16] {
    let mut block = vec![0u8; MXFP4_BLOCK_BYTES];
    block[0] = 128;
    for j in 0..16 {
        block[1 + j] = (j as u8) | ((j as u8) << 4);
    }
    let values = oracle::dequantize_mxfp4(&block);
    let mut table = [0i32; 16];
    for (j, slot) in table.iter_mut().enumerate() {
        assert_eq!(values[j], values[j + 16]);
        assert_eq!(values[j].fract(), 0.0);
        *slot = values[j] as i32;
    }
    table
}

fn naive_isums(x: &[u8], y: &[u8]) -> Vec<i32> {
    let kv = ggml_kvalues();
    (0..x.len() / MXFP4_BLOCK_BYTES)
        .map(|b| {
            let xb = &x[b * MXFP4_BLOCK_BYTES..][..MXFP4_BLOCK_BYTES];
            let yb = &y[b * Q8_0_BLOCK_BYTES..][..Q8_0_BLOCK_BYTES];
            (0..16)
                .map(|j| {
                    let q = xb[1 + j];
                    kv[usize::from(q & 15)] * i32::from(yb[2 + j] as i8)
                        + kv[usize::from(q >> 4)] * i32::from(yb[2 + j + 16] as i8)
                })
                .sum()
        })
        .collect()
}

/// Weights quantized by ggml from gaussian floats, activations quantized by ggml's Q8_0 reference.
fn realistic(rng: &mut Lcg, blocks: usize) -> (Vec<u8>, Vec<u8>) {
    let n = blocks * BLOCK_ELEMS;
    let w: Vec<f32> = (0..n).map(|_| rng.gauss() * 0.05).collect();
    let a: Vec<f32> = (0..n).map(|_| rng.gauss()).collect();
    (oracle::quantize_mxfp4(&w), oracle::quantize_q8_0(&a))
}

/// Arbitrary nibble patterns with scales in a range that keeps products finite and normal.
fn raw(rng: &mut Lcg, blocks: usize) -> (Vec<u8>, Vec<u8>) {
    let mut x = Vec::with_capacity(blocks * MXFP4_BLOCK_BYTES);
    let mut y = Vec::with_capacity(blocks * Q8_0_BLOCK_BYTES);
    for _ in 0..blocks {
        x.push(96 + (rng.byte() % 64)); // E8M0 code 96..159
        x.extend((0..16).map(|_| rng.byte()));
        let half: u16 = ((rng.byte() as u16 & 1) << 15)
            | ((8 + (rng.byte() as u16 % 12)) << 10)
            | (rng.next() as u16 & 0x3FF);
        y.extend(half.to_le_bytes());
        y.extend((0..32).map(|_| ((rng.next() % 255) as i64 - 127) as i8 as u8));
    }
    (x, y)
}

const BLOCK_COUNTS: [usize; 14] = [0, 1, 2, 3, 4, 5, 7, 8, 9, 90, 91, 180, 181, 2000];

#[test]
fn the_pinned_ggml_has_the_block_geometry_the_kernels_assume() {
    assert_eq!(oracle::block_bytes(), (MXFP4_BLOCK_BYTES, Q8_0_BLOCK_BYTES));
    assert_eq!(
        ggml_kvalues(),
        [0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12]
    );
}

#[test]
fn block_sums_are_exact_at_every_level_for_realistic_and_raw_blocks() {
    let mut rng = Lcg(0xA11CE);
    for blocks in BLOCK_COUNTS {
        for (name, (x, y)) in [
            ("realistic", realistic(&mut rng, blocks)),
            ("raw", raw(&mut rng, blocks)),
        ] {
            let expected = naive_isums(&x, &y);
            for d in levels() {
                let mut got = vec![i32::MIN; blocks];
                d.mxfp4_q8_0_block_sums(&x, &y, &mut got).unwrap();
                assert_eq!(got, expected, "level {} {name} blocks {blocks}", d.isa());
            }
        }
    }
}

#[test]
fn dot_matches_the_ggml_reference_within_the_stated_tolerance() {
    let mut rng = Lcg(0xB0B);
    for blocks in BLOCK_COUNTS {
        for (name, (x, y)) in [
            ("realistic", realistic(&mut rng, blocks)),
            ("raw", raw(&mut rng, blocks)),
        ] {
            let (expected, abs_sum) = reference(&x, &y);
            let tol = tolerance(blocks, abs_sum);
            for d in levels() {
                let got = f64::from(d.dot_mxfp4_q8_0(&x, &y).unwrap());
                assert!(
                    (got - expected).abs() <= tol,
                    "level {} {name} blocks {blocks}: got {got}, expected {expected}, tol {tol}",
                    d.isa()
                );
            }
        }
    }
}

#[test]
fn scale_conversion_matches_ggml_exactly_for_every_e8m0_code() {
    for e in 0..=255u8 {
        // One nonzero term: nibble 1 (value 1) against activation 1 with scale 1.0.
        let mut x = vec![0u8; MXFP4_BLOCK_BYTES];
        x[0] = e;
        x[1] = 0x01;
        let mut y = vec![0u8; Q8_0_BLOCK_BYTES];
        y[..2].copy_from_slice(&0x3C00u16.to_le_bytes());
        y[2] = 1;
        let (expected, _) = reference(&x, &y);
        for d in levels() {
            let got = d.dot_mxfp4_q8_0(&x, &y).unwrap();
            assert_eq!(f64::from(got), expected, "level {} e8m0 code {e}", d.isa());
        }
    }
}

#[test]
fn half_scale_conversion_matches_ggml_exactly_for_every_non_nan_half() {
    let mut x = vec![0u8; MXFP4_BLOCK_BYTES];
    x[0] = 128; // scale exactly 1.0
    x[1] = 0x01;
    for bits in 0..=u16::MAX {
        // Infinite and NaN scales are outside the contract (see leleka_cpu.h): the f64 reference
        // would compute 0 * inf = NaN on the zero-weight elements while the kernels skip them.
        if (bits >> 10) & 0x1F == 0x1F {
            continue;
        }
        let mut y = vec![0u8; Q8_0_BLOCK_BYTES];
        y[..2].copy_from_slice(&bits.to_le_bytes());
        y[2] = 1;
        let (expected, _) = reference(&x, &y);
        for d in levels() {
            let got = f64::from(d.dot_mxfp4_q8_0(&x, &y).unwrap());
            assert_eq!(
                got.to_bits(),
                expected.to_bits(),
                "level {} half 0x{bits:04x}",
                d.isa()
            );
        }
    }
}

#[test]
fn unaligned_operands_give_the_same_answer() {
    let mut rng = Lcg(0xC0FFEE);
    let (x, y) = realistic(&mut rng, 40);
    let mut xs = vec![0u8; 3];
    xs.extend(&x);
    let mut ys = vec![0u8; 5];
    ys.extend(&y);
    for d in levels() {
        let base = d.dot_mxfp4_q8_0(&x, &y).unwrap();
        let shifted = d.dot_mxfp4_q8_0(&xs[3..], &ys[5..]).unwrap();
        assert_eq!(base.to_bits(), shifted.to_bits(), "level {}", d.isa());
    }
}

/// The EXPERIMENTAL "q8r" activation layout (f32 scales, contiguous int8) must give the same maths as
/// the ggml-layout kernels: `q8r` has the same accumulation structure as the ggml-layout AVX2 kernel,
/// so it must be bit-identical to it; `q8r4` sums in another order, so it must meet the tolerance.
#[cfg(target_arch = "x86_64")]
#[test]
fn experimental_q8r_layout_matches_the_ggml_layout_kernel() {
    if !leleka_cpu_sys::avx2_available() {
        return;
    }
    let mut rng = Lcg(0xFACE);
    for blocks in BLOCK_COUNTS {
        for (name, (x, y)) in [
            ("realistic", realistic(&mut rng, blocks)),
            ("raw", raw(&mut rng, blocks)),
        ] {
            check_q8r_case(name, blocks, &x, &y);
        }
    }
    assert_q8r_shape_errors();
}

/// One input: `q8r` is bit-identical to the ggml-layout kernel, `q8r4` meets the tolerance.
#[cfg(target_arch = "x86_64")]
fn check_q8r_case(name: &str, blocks: usize, x: &[u8], y: &[u8]) {
    let (ys, yq) = split_q8(y);
    let ggml_layout = leleka_cpu_sys::dot_mxfp4_q8_0_avx2(x, y).unwrap();
    let r = leleka_cpu_sys::dot_mxfp4_q8r_avx2(x, &ys, &yq).unwrap();
    assert_eq!(
        r.to_bits(),
        ggml_layout.to_bits(),
        "q8r {name} blocks {blocks}"
    );
    let (expected, abs_sum) = reference(x, y);
    let r4 = f64::from(leleka_cpu_sys::dot_mxfp4_q8r4_avx2(x, &ys, &yq).unwrap());
    assert!(
        (r4 - expected).abs() <= tolerance(blocks, abs_sum),
        "q8r4 {name} blocks {blocks}: got {r4}, expected {expected}"
    );
}

#[cfg(target_arch = "x86_64")]
fn assert_q8r_shape_errors() {
    assert_eq!(
        leleka_cpu_sys::dot_mxfp4_q8r_avx2(&[0; 17], &[1.0], &[0; 31]),
        Err(KernelError::LengthMismatch)
    );
    assert_eq!(
        leleka_cpu_sys::dot_mxfp4_q8r4_avx2(&[0; 16], &[1.0], &[0; 32]),
        Err(KernelError::LengthMismatch)
    );
}

/// Split ggml Q8_0 blocks into f32 scales (converted by ggml itself) and contiguous int8 quants.
fn split_q8(y: &[u8]) -> (Vec<f32>, Vec<i8>) {
    let mut scales = Vec::new();
    let mut quants = Vec::new();
    let (blocks, _) = y.as_chunks::<Q8_0_BLOCK_BYTES>();
    for block in blocks {
        let mut probe = block.to_vec();
        probe[2..].fill(0);
        probe[2] = 1; // one quant of value 1: the dequantized element is exactly the scale
        scales.push(oracle::dequantize_q8_0(&probe)[0]);
        quants.extend(block[2..].iter().map(|v| *v as i8));
    }
    (scales, quants)
}

/// The "q8r" activation layout through the dispatch table: every level within the stated tolerance of
/// the ggml-derived reference, and the AVX2 and AVX-VNNI four-accumulator kernels bit-identical (same
/// accumulation structure, exact integer block sums).
#[test]
fn q8r_dot_is_within_tolerance_at_every_level_and_avx2_equals_vnni() {
    let mut rng = Lcg(0xD0D0);
    for blocks in BLOCK_COUNTS {
        for (name, (x, y)) in [
            ("realistic", realistic(&mut rng, blocks)),
            ("raw", raw(&mut rng, blocks)),
        ] {
            let (ys, yq) = split_q8(&y);
            let (expected, abs_sum) = reference(&x, &y);
            let tol = tolerance(blocks, abs_sum);
            for d in levels() {
                let got = f64::from(d.dot_mxfp4_q8r(&x, &ys, &yq).unwrap());
                assert!(
                    (got - expected).abs() <= tol,
                    "level {} {name} blocks {blocks}: got {got}, expected {expected}, tol {tol}",
                    d.isa()
                );
            }
            #[cfg(target_arch = "x86_64")]
            if leleka_cpu_sys::avxvnni_available() {
                let a = leleka_cpu_sys::dot_mxfp4_q8r4_avx2(&x, &ys, &yq).unwrap();
                let v = leleka_cpu_sys::dot_mxfp4_q8r4_avxvnni(&x, &ys, &yq).unwrap();
                assert_eq!(a.to_bits(), v.to_bits(), "{name} blocks {blocks}");
            }
        }
    }
}

#[test]
fn bad_shapes_are_refused_at_every_level() {
    for d in levels() {
        assert_eq!(
            d.dot_mxfp4_q8_0(&[0; 16], &[0; 34]),
            Err(KernelError::LengthMismatch)
        );
        assert_eq!(
            d.dot_mxfp4_q8_0(&[0; 17], &[0; 33]),
            Err(KernelError::LengthMismatch)
        );
        assert_eq!(
            d.dot_mxfp4_q8_0(&[0; 34], &[0; 34]),
            Err(KernelError::LengthMismatch)
        );
        let mut out = [0i32; 1];
        assert_eq!(
            d.mxfp4_q8_0_block_sums(&[0; 34], &[0; 68], &mut out),
            Err(KernelError::LengthMismatch)
        );
        assert_eq!(d.dot_mxfp4_q8_0(&[], &[]), Ok(0.0));
    }
}
