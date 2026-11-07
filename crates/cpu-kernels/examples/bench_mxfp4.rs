//! Kernel-level throughput of MXFP4 x Q8_0 rows, per instruction-set level and thread count.
//!
//! This is a KERNEL benchmark, not an inference benchmark: it multiplies many MXFP4 rows of 2880
//! elements (90 blocks, the hidden size of gpt-oss-20b) by one Q8_0 activation row, over a buffer
//! much larger than the CPU caches, and reports weight bytes read per second. Compare with the
//! memory-bandwidth ceiling of the same machine; do not read it as tokens per second.
//!
//! Run: `cargo run --release -p leleka-cpu-kernels --example bench_mxfp4 -- [MiB] [repeats]`

use leleka_cpu_kernels::{Dispatch, Isa};
use std::time::Instant;

const BLOCKS_PER_ROW: usize = 90;
const MXFP4: usize = 17;
const Q8: usize = 34;

/// The buffers and sizes one run measures.
struct Workload {
    weights: Vec<u8>,
    act: Vec<u8>,
    rows: usize,
    row_bytes: usize,
}

/// Deterministic pseudo-random weights (valid scales) and one activation row.
fn build_workload(rows: usize, row_bytes: usize) -> Workload {
    let mut state = 0x1234_5678_9ABC_DEF0u64;
    let mut next = move || {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (state >> 33) as u32
    };
    let mut weights = vec![0u8; rows * row_bytes];
    for block in weights.as_chunks_mut::<MXFP4>().0.iter_mut() {
        block[0] = 112 + (next() % 16) as u8;
        for b in &mut block[1..] {
            *b = next() as u8;
        }
    }
    let mut act = vec![0u8; BLOCKS_PER_ROW * Q8];
    for block in act.as_chunks_mut::<Q8>().0.iter_mut() {
        block[..2].copy_from_slice(&0x2C00u16.to_le_bytes()); // 0.0625
        for b in &mut block[2..] {
            *b = ((next() % 255) as i64 - 127) as i8 as u8;
        }
    }
    Workload {
        weights,
        act,
        rows,
        row_bytes,
    }
}

/// One timed pass of all rows over `threads` threads; returns the checksum.
fn one_pass(d: Dispatch, w: &Workload, threads: usize) -> f32 {
    std::thread::scope(|s| {
        let per = w.rows.div_ceil(threads);
        let handles: Vec<_> = (0..threads)
            .map(|t| {
                let (weights, a) = (&w.weights, &w.act);
                let (rows, row_bytes) = (w.rows, w.row_bytes);
                s.spawn(move || {
                    let (lo, hi) = (t * per, ((t + 1) * per).min(rows));
                    let mut acc = 0f32;
                    for r in lo..hi {
                        let row = &weights[r * row_bytes..(r + 1) * row_bytes];
                        acc += d.dot_mxfp4_q8_0(row, a).unwrap();
                    }
                    acc
                })
            })
            .collect();
        handles.into_iter().map(|h| h.join().unwrap()).sum()
    })
}

/// The `(GB/s, Mrows/s)` samples of `repeats` passes and the summed checksum.
fn measure(d: Dispatch, w: &Workload, threads: usize, repeats: usize) -> (Vec<(f64, f64)>, f32) {
    let mut samples = Vec::new();
    let mut checksum = 0f32;
    for _ in 0..repeats {
        let start = Instant::now();
        let sum = one_pass(d, w, threads);
        let secs = start.elapsed().as_secs_f64();
        checksum += sum;
        samples.push((
            w.weights.len() as f64 / secs / 1e9,
            w.rows as f64 / secs / 1e6,
        ));
    }
    (samples, checksum)
}

fn report_threads(isa: Isa, d: Dispatch, w: &Workload, threads: usize, repeats: usize) {
    let (mut samples, checksum) = measure(d, w, threads, repeats);
    samples.sort_by(|a, b| a.0.total_cmp(&b.0));
    let best = samples[samples.len() - 1];
    let median = samples[samples.len() / 2];
    println!(
        "{:<10} {threads:>7}  {:>9.1}  {:>11.1}  {:>13.2}   (checksum {checksum:.1})",
        isa.name(),
        best.0,
        median.0,
        best.1
    );
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let mib: usize = args.get(1).and_then(|s| s.parse().ok()).unwrap_or(768);
    let repeats: usize = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(7);
    let row_bytes = BLOCKS_PER_ROW * MXFP4;
    let rows = (mib << 20) / row_bytes;
    let w = build_workload(rows, row_bytes);

    println!(
        "buffer {} MiB = {rows} rows x {BLOCKS_PER_ROW} blocks; {repeats} repeats; logical CPUs {}",
        w.weights.len() >> 20,
        std::thread::available_parallelism().map_or(0, |n| n.get())
    );
    println!("levels: {}", level_list());
    println!("level      threads  best GB/s  median GB/s  Mrows/s(best)");

    for isa in Isa::ALL {
        let Ok(d) = Dispatch::with_isa(isa) else {
            println!("{:<10} not supported on this host", isa.name());
            continue;
        };
        for threads in [1usize, 2, 4, 8, 10, 14] {
            report_threads(isa, d, &w, threads, repeats);
        }
    }
}

fn level_list() -> String {
    Isa::ALL
        .iter()
        .map(|i| format!("{}={}", i.name(), if i.supported() { "yes" } else { "no" }))
        .collect::<Vec<_>>()
        .join(" ")
}
