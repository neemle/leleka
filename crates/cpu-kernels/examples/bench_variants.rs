//! EXPERIMENT: paired comparison of MXFP4 x Q8 kernel variants on identical data.
//!
//! Single-kernel throughput only, never an inference result. Machine state drifts between runs
//! (power, thermals, other load), so variants are interleaved inside every repeat in a rotating order
//! and compared as PAIRED ratios against the first variant, not as absolute numbers from separate runs.
//!
//! Run: `cargo run --release -p leleka-cpu-kernels --example bench_variants -- [MiB] [repeats]`

use leleka_cpu_sys as sys;
use std::time::Instant;

const BLOCKS_PER_ROW: usize = 90;
const MXFP4: usize = 17;
const Q8: usize = 34;

type Kernel<'a> = Box<dyn Fn(&[u8]) -> f32 + Sync + 'a>;

/// The data every variant reads: the weights, the activation in both layouts.
struct Data {
    weights: Vec<u8>,
    act: Vec<u8>,
    ys: Vec<f32>,
    yq: Vec<i8>,
}

/// A Q8_0 activation row of `BLOCKS_PER_ROW` blocks with scale 0.0625 and random quants.
fn random_activation(next: &mut impl FnMut() -> u32) -> Vec<u8> {
    let mut act = vec![0u8; BLOCKS_PER_ROW * Q8];
    for block in act.as_chunks_mut::<Q8>().0.iter_mut() {
        block[..2].copy_from_slice(&0x2C00u16.to_le_bytes()); // 0.0625
        for b in &mut block[2..] {
            *b = ((next() % 255) as i64 - 127) as i8 as u8;
        }
    }
    act
}

fn make_data(rows: usize) -> Data {
    let row_bytes = BLOCKS_PER_ROW * MXFP4;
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
    let act = random_activation(&mut next);
    let ys = vec![0.0625f32; BLOCKS_PER_ROW];
    let yq: Vec<i8> = act
        .as_chunks::<Q8>()
        .0
        .iter()
        .flat_map(|b| b[2..].iter().map(|v| *v as i8))
        .collect();
    Data { weights, act, ys, yq }
}

/// The variants compared; the first is the baseline.
fn kernels(d: &Data) -> Vec<(&'static str, Kernel<'_>)> {
    vec![
        (
            "ggml-layout avx2 (baseline)",
            Box::new(|r| sys::dot_mxfp4_q8_0_avx2(r, &d.act).unwrap()),
        ),
        (
            "q8r avx2, 2 acc",
            Box::new(|r| sys::dot_mxfp4_q8r_avx2(r, &d.ys, &d.yq).unwrap()),
        ),
        (
            "q8r4 avx2, 4 acc",
            Box::new(|r| sys::dot_mxfp4_q8r4_avx2(r, &d.ys, &d.yq).unwrap()),
        ),
        (
            "ggml-layout avx-vnni",
            Box::new(|r| sys::dot_mxfp4_q8_0_avxvnni(r, &d.act).unwrap()),
        ),
    ]
}

/// One pass over all rows on `threads` workers; the gigabytes per second.
fn timed_pass(weights: &[u8], kernel: &Kernel<'_>, threads: usize) -> f64 {
    let row_bytes = BLOCKS_PER_ROW * MXFP4;
    let rows = weights.len() / row_bytes;
    let start = Instant::now();
    std::thread::scope(|s| {
        let per = rows.div_ceil(threads);
        for t in 0..threads {
            s.spawn(move || {
                let (lo, hi) = (t * per, ((t + 1) * per).min(rows));
                let mut acc = 0f32;
                for r in lo..hi {
                    acc += kernel(&weights[r * row_bytes..(r + 1) * row_bytes]);
                }
                std::hint::black_box(acc);
            });
        }
    });
    weights.len() as f64 / start.elapsed().as_secs_f64() / 1e9
}

/// The medians of each variant's samples and their paired ratios against the baseline.
fn report_variants(names: &[&str], samples: &[Vec<f64>]) {
    println!("{:<30} median GB/s   paired ratio median [min .. max]", "variant");
    for (i, name) in names.iter().enumerate() {
        let mut s = samples[i].clone();
        s.sort_by(|a, b| a.total_cmp(b));
        let mut ratios: Vec<f64> = samples[i].iter().zip(&samples[0]).map(|(a, b)| a / b).collect();
        ratios.sort_by(|a, b| a.total_cmp(b));
        println!(
            "{:<30} {:>11.1}   {:>6.3} [{:.3} .. {:.3}]",
            name,
            s[s.len() / 2],
            ratios[ratios.len() / 2],
            ratios[0],
            ratios[ratios.len() - 1]
        );
    }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let mib: usize = args.get(1).and_then(|s| s.parse().ok()).unwrap_or(768);
    let repeats: usize = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(15);
    let rows = (mib << 20) / (BLOCKS_PER_ROW * MXFP4);
    let data = make_data(rows);
    let kernels = kernels(&data);
    let names: Vec<&str> = kernels.iter().map(|(name, _)| *name).collect();
    println!(
        "buffer {} MiB = {rows} rows; {repeats} interleaved repeats; ratios are paired against the baseline",
        data.weights.len() >> 20
    );
    for threads in [1usize, 4, 8, 10] {
        let mut samples: Vec<Vec<f64>> = vec![Vec::new(); kernels.len()];
        for rep in 0..repeats {
            for k in 0..kernels.len() {
                let idx = (k + rep) % kernels.len(); // rotate the order each repeat
                samples[idx].push(timed_pass(&data.weights, &kernels[idx].1, threads));
            }
        }
        println!("-- {threads} thread(s)");
        report_variants(&names, &samples);
    }
}
