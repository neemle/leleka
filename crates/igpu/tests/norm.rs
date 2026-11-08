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
use leleka_igpu::{Gpu, NormBufs, NormShape};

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

/// What the GPU produced for the rows: normalised values, packed quants and block scales.
struct GpuNorm {
    h: Vec<f32>,
    words: Vec<u32>,
    scales: Vec<f32>,
}

fn run_gpu_norm(gpu: &Gpu, x: &[f32], w: &[f32], (rows, e): (usize, usize), eps: f32) -> GpuNorm {
    let (xb, wb) = (gpu.buf_f32(x), gpu.buf_f32(w));
    let normalized = gpu.zeros(rows * e);
    let act = gpu.new_activations(rows, e).unwrap();
    let mut rec = gpu.recorder();
    let bufs = NormBufs { x: &xb, weight: &wb, normalized: &normalized, act: &act };
    rec.rmsnorm_quant(bufs, NormShape { epsilon: eps, row_count: rows, width: e }).unwrap();
    rec.submit().unwrap();
    let h = gpu.read_f32(&normalized).unwrap();
    let (words, scales) = gpu.read_activations(&act).unwrap();
    GpuNorm { h, words, scales }
}

/// The quantized blocks of row `r` against the CPU quantizer; returns the number of one-step differences.
fn check_row_quant(got: &GpuNorm, r: usize, want: &[f32]) -> usize {
    let e = want.len();
    let blocks = e / 32;
    let mut q = vec![0u8; blocks * 34];
    Dispatch::best().quantize_q8_0(want, &mut q).unwrap();
    let mut flips = 0usize;
    for b in 0..blocks {
        let blk = &q[b * 34..(b + 1) * 34];
        let cpu_scale = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
        let gpu_scale = got.scales[r * blocks + b];
        assert!(
            gpu_scale == cpu_scale,
            "row {r} block {b}: scale {gpu_scale} vs {cpu_scale}"
        );
        for i in 0..32 {
            let g = got.words[(r * blocks + b) * 8 + i / 4].to_le_bytes()[i % 4] as i8;
            let c = blk[2 + i] as i8;
            let diff = (i32::from(g) - i32::from(c)).abs();
            assert!(diff <= 1, "row {r} block {b} element {i}: {g} vs {c}");
            flips += usize::from(diff != 0);
        }
    }
    flips
}

fn check(gpu: &Gpu, rows: usize, e: usize, seed: u64) {
    let mut rng = Rng(seed);
    let x: Vec<f32> = (0..rows * e).map(|_| rng.unit()).collect();
    let w: Vec<f32> = (0..e).map(|_| 0.5 + rng.unit().abs() * 0.25).collect();
    let eps = 1e-5f32;
    let got = run_gpu_norm(gpu, &x, &w, (rows, e), eps);
    let mut flips = 0usize;
    for r in 0..rows {
        let mut want = vec![0f32; e];
        rms_norm(&x[r * e..(r + 1) * e], &w, eps, &mut want);
        for (i, wv) in want.iter().enumerate() {
            let g = got.h[r * e + i];
            assert!(
                (g - wv).abs() <= 1e-5 * (1.0 + wv.abs()),
                "row {r} element {i}: gpu {g} vs cpu {wv}"
            );
        }
        flips += check_row_quant(&got, r, &want);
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
    let bufs = NormBufs { x: &xb, weight: &wb, normalized: &normalized, act: &act };
    let shape = NormShape { epsilon: 1e-5, row_count: 1, width: e };
    rec.rmsnorm_quant(bufs, shape).unwrap();
    rec.submit().unwrap();
    assert!(gpu.read_f32(&normalized).unwrap().iter().all(|v| *v == 0.0));
    let (words, scales) = gpu.read_activations(&act).unwrap();
    assert!(words.iter().all(|w| *w == 0));
    assert!(scales.iter().all(|s| *s == 0.0));
}
