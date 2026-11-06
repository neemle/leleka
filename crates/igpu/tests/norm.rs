//! RMSNorm plus Q8_0 quantization on the GPU against the CPU decoder's `rms_norm` and the CPU quantizer.
//!
//! The GPU sums squares in f32 and the CPU in f64, so the normalized values agree to a few ulps rather than
//! exactly, and a quantized value can differ by one step where a scaled value falls next to a rounding
//! boundary (and the half-rounded block scale by one ulp when the amax differs by an ulp). The test bounds
//! how rare and how small those differences are.
//!
//! Skipped (with a message) when the machine has no GPU adapter.

use leleka_cpu_kernels::Dispatch;
use leleka_cpu_sys::simd::f16_to_f32;
use leleka_gptoss::ops::rms_norm;
use leleka_igpu::Gpu;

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

struct GpuNorm {
    h: Vec<f32>,
    words: Vec<u32>,
    scales: Vec<f32>,
}

fn draw_norm_inputs(rng: &mut Rng, rows: usize, e: usize) -> (Vec<f32>, Vec<f32>) {
    let x: Vec<f32> = (0..rows * e).map(|_| rng.unit()).collect();
    let w: Vec<f32> = (0..e).map(|_| 0.5 + rng.unit().abs() * 0.25).collect();
    (x, w)
}

fn run_gpu_rmsnorm(gpu: &Gpu, x: &[f32], w: &[f32], eps: f32, rows: usize) -> GpuNorm {
    let e = w.len();
    let (xb, wb) = (gpu.buf_f32(x), gpu.buf_f32(w));
    let normalized = gpu.zeros(rows * e);
    let act = gpu.new_activations(rows, e).unwrap();
    let mut rec = gpu.recorder();
    rec.rmsnorm_quant(&xb, &wb, eps, rows, e, &normalized, &act)
        .unwrap();
    rec.submit().unwrap();
    let h = gpu.read_f32(&normalized).unwrap();
    let (words, scales) = gpu.read_activations(&act).unwrap();
    GpuNorm { h, words, scales }
}

fn assert_normalized_row(h: &[f32], want: &[f32], r: usize) {
    let e = want.len();
    for (i, wv) in want.iter().enumerate() {
        let g = h[r * e + i];
        assert!(
            (g - wv).abs() <= 1e-5 * (1.0 + wv.abs()),
            "row {r} element {i}: gpu {g} vs cpu {wv}"
        );
    }
}

/// Compare one quantized block with the CPU block; returns the number of values off by one step.
fn compare_block(got: &GpuNorm, blk: &[u8], r: usize, b: usize, blocks: usize) -> usize {
    let cpu_scale = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
    let gpu_scale = got.scales[r * blocks + b];
    assert!(
        gpu_scale == cpu_scale,
        "row {r} block {b}: scale {gpu_scale} vs {cpu_scale}"
    );
    let mut flips = 0usize;
    for i in 0..32 {
        let g = got.words[(r * blocks + b) * 8 + i / 4].to_le_bytes()[i % 4] as i8;
        let c = blk[2 + i] as i8;
        let diff = (i32::from(g) - i32::from(c)).abs();
        assert!(diff <= 1, "row {r} block {b} element {i}: {g} vs {c}");
        flips += usize::from(diff != 0);
    }
    flips
}

/// Compare the quantized blocks of one row with the CPU quantizer; returns the values off by one step.
fn compare_row_blocks(d: &Dispatch, got: &GpuNorm, want: &[f32], r: usize) -> usize {
    let blocks = want.len() / 32;
    let mut q = vec![0u8; blocks * 34];
    d.quantize_q8_0(want, &mut q).unwrap();
    let mut flips = 0usize;
    for b in 0..blocks {
        flips += compare_block(got, &q[b * 34..(b + 1) * 34], r, b, blocks);
    }
    flips
}

fn check(gpu: &Gpu, rows: usize, e: usize, seed: u64) {
    let d = Dispatch::best();
    let mut rng = Rng(seed);
    let (x, w) = draw_norm_inputs(&mut rng, rows, e);
    let eps = 1e-5f32;
    let got = run_gpu_rmsnorm(gpu, &x, &w, eps, rows);

    let mut flips = 0usize;
    for r in 0..rows {
        let mut want = vec![0f32; e];
        rms_norm(&x[r * e..(r + 1) * e], &w, eps, &mut want);
        assert_normalized_row(&got.h, &want, r);
        flips += compare_row_blocks(&d, &got, &want, r);
    }
    let total = rows * e;
    assert!(
        flips * 100 <= total,
        "{flips} of {total} quantized values differ from the CPU"
    );
    eprintln!("{rows}x{e}: {flips} of {total} quantized values differ by one step");
}

#[test]
fn rmsnorm_quant_matches_the_cpu() {
    let gpu = match Gpu::new() {
        Ok(g) => g,
        Err(e) => {
            eprintln!("skipped: {e}");
            return;
        }
    };
    for (rows, e, seed) in [(1, 32, 1), (5, 2880, 2), (64, 2880, 3), (3, 4096, 4)] {
        check(&gpu, rows, e, seed);
    }
}

#[test]
fn zero_rows_quantize_to_zero_without_nan() {
    let gpu = match Gpu::new() {
        Ok(g) => g,
        Err(e) => {
            eprintln!("skipped: {e}");
            return;
        }
    };
    let e = 64;
    let xb = gpu.buf_f32(&vec![0.0; e]);
    let wb = gpu.buf_f32(&vec![1.0; e]);
    let normalized = gpu.zeros(e);
    let act = gpu.new_activations(1, e).unwrap();
    let mut rec = gpu.recorder();
    rec.rmsnorm_quant(&xb, &wb, 1e-5, 1, e, &normalized, &act)
        .unwrap();
    rec.submit().unwrap();
    assert!(gpu.read_f32(&normalized).unwrap().iter().all(|v| *v == 0.0));
    let (words, scales) = gpu.read_activations(&act).unwrap();
    assert!(words.iter().all(|w| *w == 0));
    assert!(scales.iter().all(|s| *s == 0.0));
}
