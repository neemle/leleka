//! Speed of the GPU attention kernel on prefill-shaped work (gpt-oss: 64 query heads, 8 KV heads, head
//! dimension 64). Run: `cargo run --release -p leleka-igpu --example attn_bench`
//!
//! Reports milliseconds for one layer's attention over a batch of `m` tokens ending at position `end`.

use leleka_igpu::{AttentionBufs, AttentionShape, Buf, Gpu};

/// Time five runs of one layer's attention over a batch of `m` tokens ending at `end`.
fn time_case(gpu: &Gpu, caches: &Caches, (end, m, window): (usize, usize, usize)) {
    let (kw, qw) = (512usize, 4096usize);
    let q = gpu.zeros(m * qw);
    let out = gpu.zeros(m * qw);
    let shape = AttentionShape {
        m,
        pos0: end - m,
        window,
        kv_width: kw,
        q_width: qw,
        scale: 0.125,
    };
    let bufs = AttentionBufs { queries: &q, keys: &caches.k, values: &caches.v, sinks: &caches.sinks, out: &out };
    let run = |count: usize| {
        let mut rec = gpu.recorder();
        for _ in 0..count {
            rec.attention(shape, bufs).unwrap();
        }
        rec.submit().unwrap();
    };
    run(1);
    let start = std::time::Instant::now();
    run(5);
    println!(
        "{end:>6} {m:>6} {window:>7} {:>10.2}",
        start.elapsed().as_secs_f64() / 5.0 * 1e3
    );
}

/// The key and value caches and the sinks the cases share.
struct Caches {
    k: Buf,
    v: Buf,
    sinks: Buf,
}

fn main() {
    let gpu = Gpu::new().expect("a GPU");
    println!("adapter: {}", gpu.adapter_name());
    let (kw, cap) = (512usize, 8192usize);
    let caches = Caches {
        k: gpu.zeros(cap * kw / 2),
        v: gpu.zeros(cap * kw / 2),
        sinks: gpu.zeros(64),
    };
    println!("{:>6} {:>6} {:>7} {:>10}", "end", "m", "window", "ms");
    for case in [
        (512usize, 512usize, 0usize),
        (2048, 512, 0),
        (4096, 512, 0),
        (4096, 512, 128),
        (8192, 512, 0),
    ] {
        time_case(&gpu, &caches, case);
    }
}
