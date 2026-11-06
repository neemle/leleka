//! Speed of the GPU attention kernel on prefill-shaped work (gpt-oss: 64 query heads, 8 KV heads, head
//! dimension 64). Run: `cargo run --release -p leleka-igpu --example attn_bench`
//!
//! Reports milliseconds for one layer's attention over a batch of `m` tokens ending at position `end`.

use leleka_igpu::{AttentionShape, Buf, Gpu};

const KV_WIDTH: usize = 512;
const Q_WIDTH: usize = 4096;
const CACHE_POSITIONS: usize = 8192;
/// (end, m, window) of each timed case.
const CASES: [(usize, usize, usize); 5] = [
    (512, 512, 0),
    (2048, 512, 0),
    (4096, 512, 0),
    (4096, 512, 128),
    (8192, 512, 0),
];

struct Layer {
    kcache: Buf,
    vcache: Buf,
    sinks: Buf,
}

fn allocate_layer(gpu: &Gpu) -> Layer {
    let kcache = gpu.zeros(CACHE_POSITIONS * KV_WIDTH / 2);
    let vcache = gpu.zeros(CACHE_POSITIONS * KV_WIDTH / 2);
    let sinks = gpu.zeros(64);
    Layer {
        kcache,
        vcache,
        sinks,
    }
}

fn case_shape(end: usize, m: usize, window: usize) -> AttentionShape {
    AttentionShape {
        m,
        pos0: end - m,
        window,
        kv_width: KV_WIDTH,
        q_width: Q_WIDTH,
        scale: 0.125,
    }
}

fn run_attention(
    gpu: &Gpu,
    layer: &Layer,
    shape: AttentionShape,
    buffers: (&Buf, &Buf),
    count: usize,
) {
    let (q, out) = buffers;
    let mut rec = gpu.recorder();
    for _ in 0..count {
        rec.attention(shape, q, &layer.kcache, &layer.vcache, &layer.sinks, out)
            .unwrap();
    }
    rec.submit().unwrap();
}

/// Milliseconds of one layer's attention: one warm-up run, then the mean of five.
fn time_attention(gpu: &Gpu, layer: &Layer, end: usize, m: usize, window: usize) -> f64 {
    let q = gpu.zeros(m * Q_WIDTH);
    let out = gpu.zeros(m * Q_WIDTH);
    let shape = case_shape(end, m, window);
    run_attention(gpu, layer, shape, (&q, &out), 1);
    let start = std::time::Instant::now();
    run_attention(gpu, layer, shape, (&q, &out), 5);
    start.elapsed().as_secs_f64() / 5.0 * 1e3
}

fn print_row(end: usize, m: usize, window: usize, ms: f64) {
    println!("{end:>6} {m:>6} {window:>7} {ms:>10.2}");
}

fn main() {
    let gpu = Gpu::new().expect("a GPU");
    println!("adapter: {}", gpu.adapter_name());
    let layer = allocate_layer(&gpu);
    println!("{:>6} {:>6} {:>7} {:>10}", "end", "m", "window", "ms");
    for (end, m, window) in CASES {
        print_row(end, m, window, time_attention(&gpu, &layer, end, m, window));
    }
}
