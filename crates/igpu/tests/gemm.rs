//! The GPU matrix products against the CPU kernels. Weights and activations are random; the reference is
//! the exact per-block integer sums from the CPU kernels combined with the block scales in f64, and the
//! tolerance is the float32 accumulation bound `(blocks + 8) * 2^-23 * sum |terms|`.
//!
//! Skipped (with a message) when the machine has no GPU adapter.

use leleka_cpu_kernels::Dispatch;
use leleka_cpu_sys::simd::{e8m0_half, f16_to_f32};
use leleka_igpu::{Gpu, Operands, ProductOutput, WeightKind};

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn unit(&mut self) -> f32 {
        ((self.next() >> 40) as f32 / (1u64 << 24) as f32 - 0.5) * 8.0
    }
}

fn gpu() -> Option<Gpu> {
    match Gpu::new() {
        Ok(g) => {
            eprintln!("GPU: {}", g.adapter_name());
            Some(g)
        }
        Err(e) => {
            eprintln!("skipped: {e}");
            None
        }
    }
}

fn q8_weights(rng: &mut Rng, rows: usize, blocks: usize) -> Vec<u8> {
    let mut v = Vec::new();
    for _ in 0..rows * blocks {
        let scale = 0.0005 + (rng.next() % 2000) as f32 * 1e-5;
        v.extend_from_slice(&leleka_cpu_sys::simd::f32_to_f16(scale).to_le_bytes());
        v.extend((0..32).map(|_| rng.next() as u8)); // every int8 value, -128 included
    }
    v
}

fn mxfp4_weights(rng: &mut Rng, rows: usize, blocks: usize) -> Vec<u8> {
    let mut v = Vec::new();
    for _ in 0..rows * blocks {
        v.push(112 + (rng.next() % 24) as u8);
        v.extend((0..16).map(|_| rng.next() as u8));
    }
    v
}

fn quantize(d: &Dispatch, rng: &mut Rng, m: usize, blocks: usize) -> Vec<u8> {
    let x: Vec<f32> = (0..m * blocks * 32).map(|_| rng.unit()).collect();
    let mut out = vec![0u8; m * blocks * 34];
    d.quantize_q8_0(&x, &mut out).unwrap();
    out
}

/// The exact value (and the sum of the term magnitudes) of one output: the integer block sums combined with
/// the block scales in f64.
fn exact_output(
    d: &Dispatch,
    kind: WeightKind,
    arow: &[u8],
    wrow: &[u8],
    sums: &mut [i32],
) -> (f64, f64) {
    match kind {
        WeightKind::Q8_0 => d.q8_0_q8_0_block_sums(wrow, arow, sums).unwrap(),
        WeightKind::Mxfp4 => d.mxfp4_q8_0_block_sums(wrow, arow, sums).unwrap(),
    }
    let (mut exact, mut magnitude) = (0f64, 0f64);
    for b in 0..sums.len() {
        let sa = f64::from(f16_to_f32(u16::from_le_bytes([
            arow[b * 34],
            arow[b * 34 + 1],
        ])));
        let sw = match kind {
            WeightKind::Q8_0 => f64::from(f16_to_f32(u16::from_le_bytes([
                wrow[b * 34],
                wrow[b * 34 + 1],
            ]))),
            WeightKind::Mxfp4 => f64::from(e8m0_half(wrow[b * 17])),
        };
        let term = f64::from(sums[b]) * sa * sw;
        exact += term;
        magnitude += term.abs();
    }
    (exact, magnitude)
}

/// The size of a product: `m` activation rows, `n` weight rows, `blocks` blocks per row.
struct ProductSize {
    activation_rows: usize,
    weight_rows: usize,
    blocks: usize,
}

fn check(gpu: &Gpu, kind: WeightKind, shape: ProductSize, seed: u64) {
    let ProductSize { activation_rows: m, weight_rows: n, blocks } = shape;
    let d = Dispatch::best();
    let mut rng = Rng(seed);
    let (w, block_bytes) = match kind {
        WeightKind::Q8_0 => (q8_weights(&mut rng, n, blocks), 34),
        WeightKind::Mxfp4 => (mxfp4_weights(&mut rng, n, blocks), 17),
    };
    let a = quantize(&d, &mut rng, m, blocks);
    let wm = gpu.upload_matrix(kind, n, blocks * 32, &w).unwrap();
    let am = gpu.upload_activations(m, blocks * 32, &a).unwrap();
    let got = gpu.matmul(&wm, &am).unwrap();
    assert_eq!(got.len(), m * n);
    let mut sums = vec![0i32; blocks];
    for i in 0..m {
        let arow = &a[i * blocks * 34..(i + 1) * blocks * 34];
        for j in 0..n {
            let wrow = &w[j * blocks * block_bytes..(j + 1) * blocks * block_bytes];
            let (exact, magnitude) = exact_output(&d, kind, arow, wrow, &mut sums);
            let tolerance = magnitude * (blocks as f64 + 8.0) * 2f64.powi(-23);
            let error = (f64::from(got[i * n + j]) - exact).abs();
            assert!(
                error <= tolerance.max(1e-30),
                "{kind:?} {m}x{n}x{blocks} blocks, output ({i},{j}): gpu {} vs exact {exact} (tolerance {tolerance})",
                got[i * n + j]
            );
        }
    }
}

#[test]
fn q8_0_products_match_the_cpu_kernels_on_awkward_shapes() {
    let Some(gpu) = gpu() else { return };
    for (m, n, blocks) in [
        (1, 1, 1),
        (3, 5, 2),
        (37, 130, 90),
        (64, 64, 90),
        (65, 129, 3),
        (7, 200, 11),
    ] {
        let shape = ProductSize { activation_rows: m, weight_rows: n, blocks };
        check(&gpu, WeightKind::Q8_0, shape, 1000 + (m * 31 + n) as u64);
    }
}

#[test]
fn mxfp4_products_match_the_cpu_kernels_on_awkward_shapes() {
    let Some(gpu) = gpu() else { return };
    for (m, n, blocks) in [
        (1, 1, 1),
        (3, 5, 2),
        (37, 130, 90),
        (64, 64, 90),
        (65, 129, 3),
        (7, 200, 11),
    ] {
        let shape = ProductSize { activation_rows: m, weight_rows: n, blocks };
        check(&gpu, WeightKind::Mxfp4, shape, 2000 + (m * 31 + n) as u64);
    }
}

#[test]
fn shapes_that_do_not_fit_are_refused_without_touching_the_gpu_state() {
    let Some(gpu) = gpu() else { return };
    assert!(
        gpu.upload_matrix(WeightKind::Q8_0, 2, 33, &[0; 68])
            .is_err()
    ); // not a multiple of 32
    assert!(
        gpu.upload_matrix(WeightKind::Q8_0, 2, 32, &[0; 67])
            .is_err()
    ); // wrong byte count
    assert!(
        gpu.upload_matrix(WeightKind::Mxfp4, 1, 32, &[0; 16])
            .is_err()
    );
    assert!(gpu.upload_activations(2, 32, &[0; 67]).is_err());
    let w = gpu
        .upload_matrix(WeightKind::Q8_0, 1, 64, &[0; 68])
        .unwrap();
    let a = gpu.upload_activations(1, 32, &[0; 34]).unwrap();
    assert!(gpu.matmul(&w, &a).is_err()); // 2 blocks per weight row, 1 per activation row
    assert!(w.cols() == 64 && w.rows() == 1 && a.rows() == 1);
}

/// One epilogue variant against the plain product plus the bias and the starting values.
struct Epilogue<'a> {
    plain: &'a [f32],
    bias: &'a [f32],
    start: &'a [f32],
    dims: (usize, usize),
    flags: (bool, bool), // bias, accumulate
}

impl Epilogue<'_> {
    fn check(&self, got: &[f32]) {
        let ((m, n), (use_bias, accumulate)) = (self.dims, self.flags);
        for i in 0..m {
            for j in 0..n {
                let mut want = self.plain[i * n + j];
                if use_bias {
                    want += self.bias[j];
                }
                if accumulate {
                    want += self.start[i * n + j];
                }
                let g = got[i * n + j];
                // the same f32 adds in the same order inside the kernel: equal up to the one rounding
                assert!(
                    (g - want).abs() <= 1e-5 * (1.0 + want.abs()),
                    "bias={use_bias} acc={accumulate} ({i},{j}): {g} vs {want}"
                );
            }
        }
    }
}

/// The GPU product with the epilogue flags applied on top of `start`.
fn run_epilogue(
    gpu: &Gpu,
    (wm, am): (&leleka_igpu::GpuMatrix, &leleka_igpu::GpuActivations),
    (bias, start): (&[f32], &[f32]),
    (use_bias, accumulate): (bool, bool),
) -> Vec<f32> {
    let bias_buf = gpu.buf_f32(bias);
    let out = gpu.buf_f32(start);
    let mut rec = gpu.recorder();
    let io = ProductOutput { out: &out, bias: use_bias.then_some(&bias_buf) };
    rec.matmul(Operands { w: wm, a: am }, io, accumulate).unwrap();
    rec.submit().unwrap();
    gpu.read_f32(&out).unwrap()
}

#[test]
fn bias_and_accumulation_are_added_in_the_epilogue() {
    let Some(gpu) = gpu() else { return };
    let d = Dispatch::best();
    let mut rng = Rng(77);
    let (m, n, blocks) = (9usize, 21usize, 4usize);
    let w = q8_weights(&mut rng, n, blocks);
    let a = quantize(&d, &mut rng, m, blocks);
    let wm = gpu
        .upload_matrix(WeightKind::Q8_0, n, blocks * 32, &w)
        .unwrap();
    let am = gpu.upload_activations(m, blocks * 32, &a).unwrap();
    let plain = gpu.matmul(&wm, &am).unwrap();
    let bias: Vec<f32> = (0..n).map(|_| rng.unit()).collect();
    let start: Vec<f32> = (0..m * n).map(|_| rng.unit()).collect();
    for flags in [(true, false), (false, true), (true, true)] {
        let got = run_epilogue(&gpu, (&wm, &am), (&bias, &start), flags);
        let epilogue = Epilogue {
            plain: &plain,
            bias: &bias,
            start: &start,
            dims: (m, n),
            flags,
        };
        epilogue.check(&got);
    }
}
