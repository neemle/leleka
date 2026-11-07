//! Speed of the GPU matrix products on prefill-like shapes, in the ggml weight formats.
//!
//! Run: `cargo run --release -p leleka-igpu --example gemm_bench`
//! Reports milliseconds per product and the integer throughput (2 * m * n * k operations).

use leleka_cpu_kernels::Dispatch;
use leleka_igpu::{Gpu, GpuActivations, GpuMatrix, WeightKind};

/// LELEKA_IGPU_TILE=TMxTN picks the outputs per thread (default 4x4, the measured best)
fn tile_from_env() -> (u32, u32) {
    std::env::var("LELEKA_IGPU_TILE")
        .ok()
        .and_then(|s| {
            s.split_once('x')
                .map(|(a, b)| (a.parse().ok(), b.parse().ok()))
        })
        .and_then(|(a, b)| Some((a?, b?)))
        .unwrap_or((4, 4))
}

fn xorshift(mut seed: u64) -> impl FnMut() -> u64 {
    move || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed
    }
}

/// Random weights of `n` rows of `blocks` blocks in the given format.
fn random_weights(
    kind: WeightKind,
    n: usize,
    blocks: usize,
    next: &mut impl FnMut() -> u64,
) -> Vec<u8> {
    match kind {
        WeightKind::Q8_0 => (0..n * blocks)
            .flat_map(|_| {
                let mut b = vec![0x00, 0x2C]; // half 0.0625
                b.extend((0..32).map(|_| next() as u8));
                b
            })
            .collect(),
        WeightKind::Mxfp4 => (0..n * blocks)
            .flat_map(|_| {
                let mut b = vec![120u8];
                b.extend((0..16).map(|_| next() as u8));
                b
            })
            .collect(),
    }
}

/// Median seconds of five timings of the product.
fn median_seconds(gpu: &Gpu, wm: &GpuMatrix, am: &GpuActivations) -> f64 {
    let mut times: Vec<f64> = (0..5)
        .map(|_| gpu.time_matmul(wm, am, 10).expect("run"))
        .collect();
    times.sort_by(|a, b| a.total_cmp(b));
    times[2]
}

/// Time `m` activation rows against the uploaded weights; prints one row.
fn time_product(
    gpu: &Gpu,
    wm: &GpuMatrix,
    (kind, n, m): (WeightKind, usize, usize),
    next: &mut impl FnMut() -> u64,
) {
    let blocks = 90;
    let x: Vec<f32> = (0..m * blocks * 32)
        .map(|_| (next() % 1000) as f32 / 100.0 - 5.0)
        .collect();
    let mut q = vec![0u8; m * blocks * 34];
    Dispatch::best()
        .quantize_q8_0(&x, &mut q)
        .expect("quantize");
    let am = gpu
        .upload_activations(m, blocks * 32, &q)
        .expect("upload activations");
    let t = median_seconds(gpu, wm, &am);
    let ops = 2.0 * m as f64 * n as f64 * (blocks * 32) as f64;
    println!(
        "{:<8} {:>5} {:>6} {:>10.3} {:>9.2}",
        format!("{kind:?}"),
        m,
        n,
        t * 1e3,
        ops / t / 1e12
    );
}

fn main() {
    let (tm, tn) = tile_from_env();
    let gpu = Gpu::with_tile(tm, tn).expect("a GPU");
    println!(
        "adapter: {}, tile {tm}x{tn} outputs per thread",
        gpu.adapter_name()
    );
    let mut next = xorshift(0x9E37_79B9_7F4A_7C15u64);
    let blocks = 90; // K = 2880, gpt-oss' hidden size
    println!(
        "{:<8} {:>5} {:>6} {:>10} {:>9}",
        "weights", "m", "n", "ms/product", "TOPS"
    );
    for (kind, n) in [
        (WeightKind::Mxfp4, 2880usize),
        (WeightKind::Mxfp4, 5760),
        (WeightKind::Q8_0, 4096),
        (WeightKind::Q8_0, 2880),
    ] {
        let w = random_weights(kind, n, blocks, &mut next);
        let wm = gpu.upload_matrix(kind, n, blocks * 32, &w).expect("upload");
        for m in [8usize, 16, 32, 64, 128, 256] {
            time_product(&gpu, &wm, (kind, n, m), &mut next);
        }
    }
}
