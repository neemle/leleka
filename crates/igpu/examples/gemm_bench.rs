//! Speed of the GPU matrix products on prefill-like shapes, in the ggml weight formats.
//!
//! Run: `cargo run --release -p leleka-igpu --example gemm_bench`
//! Reports milliseconds per product and the integer throughput (2 * m * n * k operations).

use leleka_cpu_kernels::Dispatch;
use leleka_igpu::{Gpu, GpuActivations, GpuMatrix, WeightKind};

const BLOCKS: usize = 90; // K = 2880, gpt-oss' hidden size

struct Rng(u64);

impl Rng {
    fn next_u64(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
}

/// LELEKA_IGPU_TILE=TMxTN picks the outputs per thread (default 4x4, the measured best).
fn read_tile() -> (u32, u32) {
    std::env::var("LELEKA_IGPU_TILE")
        .ok()
        .and_then(|s| {
            s.split_once('x')
                .map(|(a, b)| (a.parse().ok(), b.parse().ok()))
        })
        .and_then(|(a, b)| Some((a?, b?)))
        .unwrap_or((4, 4))
}

fn draw_q8_0_weights(rng: &mut Rng, n: usize) -> Vec<u8> {
    (0..n * BLOCKS)
        .flat_map(|_| {
            let mut b = vec![0x00, 0x2C]; // half 0.0625
            b.extend((0..32).map(|_| rng.next_u64() as u8));
            b
        })
        .collect()
}

fn draw_mxfp4_weights(rng: &mut Rng, n: usize) -> Vec<u8> {
    (0..n * BLOCKS)
        .flat_map(|_| {
            let mut b = vec![120u8];
            b.extend((0..16).map(|_| rng.next_u64() as u8));
            b
        })
        .collect()
}

fn draw_weights(rng: &mut Rng, kind: WeightKind, n: usize) -> Vec<u8> {
    match kind {
        WeightKind::Q8_0 => draw_q8_0_weights(rng, n),
        WeightKind::Mxfp4 => draw_mxfp4_weights(rng, n),
    }
}

fn draw_activations(d: &Dispatch, rng: &mut Rng, m: usize) -> Vec<u8> {
    let x: Vec<f32> = (0..m * BLOCKS * 32)
        .map(|_| (rng.next_u64() % 1000) as f32 / 100.0 - 5.0)
        .collect();
    let mut q = vec![0u8; m * BLOCKS * 34];
    d.quantize_q8_0(&x, &mut q).expect("quantize");
    q
}

/// The median of five timings of ten products.
fn time_median(gpu: &Gpu, wm: &GpuMatrix, am: &GpuActivations) -> f64 {
    let mut times: Vec<f64> = (0..5)
        .map(|_| gpu.time_matmul(wm, am, 10).expect("run"))
        .collect();
    times.sort_by(|a, b| a.total_cmp(b));
    times[2]
}

fn print_header() {
    println!(
        "{:<8} {:>5} {:>6} {:>10} {:>9}",
        "weights", "m", "n", "ms/product", "TOPS"
    );
}

fn print_row(kind: WeightKind, m: usize, n: usize, t: f64) {
    let ops = 2.0 * m as f64 * n as f64 * (BLOCKS * 32) as f64;
    println!(
        "{:<8} {:>5} {:>6} {:>10.3} {:>9.2}",
        format!("{kind:?}"),
        m,
        n,
        t * 1e3,
        ops / t / 1e12
    );
}

fn bench_product(
    gpu: &Gpu,
    d: &Dispatch,
    rng: &mut Rng,
    wm: &GpuMatrix,
    shape: (WeightKind, usize, usize),
) {
    let (kind, n, m) = shape;
    let q = draw_activations(d, rng, m);
    let am = gpu
        .upload_activations(m, BLOCKS * 32, &q)
        .expect("upload activations");
    print_row(kind, m, n, time_median(gpu, wm, &am));
}

fn bench_weights(gpu: &Gpu, d: &Dispatch, rng: &mut Rng, kind: WeightKind, n: usize) {
    let w = draw_weights(rng, kind, n);
    let wm = gpu.upload_matrix(kind, n, BLOCKS * 32, &w).expect("upload");
    for m in [8usize, 16, 32, 64, 128, 256] {
        bench_product(gpu, d, rng, &wm, (kind, n, m));
    }
}

fn main() {
    let (tm, tn) = read_tile();
    let gpu = Gpu::with_tile(tm, tn).expect("a GPU");
    println!(
        "adapter: {}, tile {tm}x{tn} outputs per thread",
        gpu.adapter_name()
    );
    let d = Dispatch::best();
    let mut rng = Rng(0x9E37_79B9_7F4A_7C15u64);
    print_header();
    for (kind, n) in [
        (WeightKind::Mxfp4, 2880usize),
        (WeightKind::Mxfp4, 5760),
        (WeightKind::Q8_0, 4096),
        (WeightKind::Q8_0, 2880),
    ] {
        bench_weights(&gpu, &d, &mut rng, kind, n);
    }
}
