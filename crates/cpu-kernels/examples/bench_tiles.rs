//! EXPERIMENT: paired comparison of the register-tiled and multi-activation MXFP4 kernels with the one-row kernel.
//!
//! Two regimes: ACTS=1 (decode: memory-bound, every weight byte used once) and ACTS=8 (prefill: each
//! weight row is used against 8 activations, so compute matters). Variants are interleaved inside every
//! repeat in a rotating order and compared as paired ratios against the first variant. Kernel
//! throughput only, never an inference result.
//!
//! Run: `cargo run --release -p leleka-cpu-kernels --example bench_tiles -- [MiB] [repeats] [acts]`

use leleka_cpu_sys as sys;
use std::time::Instant;

const BLOCKS_PER_ROW: usize = 90;
const MXFP4: usize = 17;

struct Acts {
    ys: Vec<Vec<f32>>,
    yq: Vec<Vec<i8>>,
    prepared: Vec<sys::PreparedAct>,
}

/// Processes weight rows `lo..hi` against all activations; returns a checksum.
type Variant<'a> = Box<dyn Fn(&[u8], usize, usize, &Acts) -> f32 + Sync + 'a>;

fn one_row_loop(vnni: bool) -> Variant<'static> {
    Box::new(move |w, lo, hi, acts| {
        let mut sum = 0f32;
        for r in lo..hi {
            let row = &w[r * BLOCKS_PER_ROW * MXFP4..(r + 1) * BLOCKS_PER_ROW * MXFP4];
            for a in 0..acts.ys.len() {
                sum += if vnni {
                    sys::dot_mxfp4_q8r4_avxvnni(row, &acts.ys[a], &acts.yq[a]).unwrap()
                } else {
                    sys::dot_mxfp4_q8r4_avx2(row, &acts.ys[a], &acts.yq[a]).unwrap()
                };
            }
        }
        sum
    })
}

fn multi(vnni: bool) -> Variant<'static> {
    Box::new(move |w, lo, hi, acts| {
        let mut sum = 0f32;
        let rb = BLOCKS_PER_ROW * MXFP4;
        let refs: Vec<sys::Q8rRef> = acts
            .ys
            .iter()
            .zip(&acts.yq)
            .map(|(scales, quants)| sys::Q8rRef { scales, quants })
            .collect();
        let mut out = vec![0f32; refs.len()];
        for r in lo..hi {
            let row = &w[r * rb..(r + 1) * rb];
            for (group, o) in refs
                .chunks(sys::MULTI_MAX)
                .zip(out.chunks_mut(sys::MULTI_MAX))
            {
                if vnni {
                    sys::dot_mxfp4_q8r4_multi_avxvnni(row, group, o).unwrap();
                } else {
                    sys::dot_mxfp4_q8r4_multi_avx2(row, group, o).unwrap();
                }
            }
            sum += out.iter().sum::<f32>();
        }
        sum
    })
}

fn tiled(vnni: bool, tr: usize, ta: usize) -> Variant<'static> {
    Box::new(move |w, lo, hi, acts| {
        let mut sum = 0f32;
        let na = acts.ys.len();
        let rb = BLOCKS_PER_ROW * MXFP4;
        let (mut out, mut r) = (vec![0f32; tr * ta], lo);
        while r < hi {
            let nr = tr.min(hi - r);
            let rows: Vec<&[u8]> = (0..nr)
                .map(|i| &w[(r + i) * rb..(r + i + 1) * rb])
                .collect();
            let mut a = 0;
            while a < na {
                let nta = ta.min(na - a);
                let views: Vec<sys::ActRef> =
                    (a..a + nta).map(|i| acts.prepared[i].view()).collect();
                let o = &mut out[..nr * nta];
                if vnni {
                    sys::mxfp4_q8r_tile_avxvnni(&rows, &views, o).unwrap();
                } else {
                    sys::mxfp4_q8r_tile_avx2(&rows, &views, o).unwrap();
                }
                sum += o.iter().sum::<f32>();
                a += nta;
            }
            r += nr;
        }
        sum
    })
}

fn xorshift_source() -> impl FnMut() -> u32 {
    let mut state = 0x1234_5678_9ABC_DEF0u64;
    move || {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (state >> 33) as u32
    }
}

fn build_weights(rows: usize, row_bytes: usize, next: &mut impl FnMut() -> u32) -> Vec<u8> {
    let mut weights = vec![0u8; rows * row_bytes];
    for block in weights.as_chunks_mut::<MXFP4>().0.iter_mut() {
        block[0] = 112 + (next() % 16) as u8;
        for b in &mut block[1..] {
            *b = next() as u8;
        }
    }
    weights
}

fn build_acts(n_acts: usize, next: &mut impl FnMut() -> u32) -> Acts {
    let ys: Vec<Vec<f32>> = (0..n_acts)
        .map(|_| vec![0.0625f32; BLOCKS_PER_ROW])
        .collect();
    let yq: Vec<Vec<i8>> = (0..n_acts)
        .map(|_| {
            (0..BLOCKS_PER_ROW * 32)
                .map(|_| ((next() % 255) as i64 - 127) as i8)
                .collect()
        })
        .collect();
    let prepared = ys
        .iter()
        .zip(&yq)
        .map(|(s, q)| sys::PreparedAct::new(s.clone(), q.clone()).unwrap())
        .collect();
    Acts { ys, yq, prepared }
}

fn build_variants<'a>(vnni: bool, n_acts: usize) -> Vec<(String, Variant<'a>)> {
    let mut variants: Vec<(String, Variant)> = vec![(
        format!(
            "one-row q8r4, {} loop over acts",
            if vnni { "vnni" } else { "avx2" }
        ),
        one_row_loop(vnni),
    )];
    variants.push((
        "multi-activation q8r4 (bit-identical)".to_owned(),
        multi(vnni),
    ));
    for (tr, ta) in [
        (1, 1),
        (2, 1),
        (4, 1),
        (1, 4),
        (2, 2),
        (2, 4),
        (4, 2),
        (4, 4),
    ] {
        if ta > n_acts && ta > 1 {
            continue;
        }
        variants.push((format!("tile {tr}x{ta}"), tiled(vnni, tr, ta)));
    }
    variants
}

/// The weight GB/s of one timed run of `kernel` over `threads` threads.
fn time_variant(kernel: &Variant, weights: &[u8], acts: &Acts, rows: usize, threads: usize) -> f64 {
    let start = Instant::now();
    std::thread::scope(|s| {
        let per = rows.div_ceil(threads);
        for t in 0..threads {
            let (w, a) = (weights, acts);
            s.spawn(move || {
                let (lo, hi) = (t * per, ((t + 1) * per).min(rows));
                std::hint::black_box(kernel(w, lo, hi, a));
            });
        }
    });
    // weight GB/s read, and block-dot rate (rows x activations x blocks)
    weights.len() as f64 / start.elapsed().as_secs_f64() / 1e9
}

fn print_variant_row(name: &str, own: &[f64], first: &[f64]) {
    let mut s = own.to_vec();
    s.sort_by(|a, b| a.total_cmp(b));
    let mut ratios: Vec<f64> = own.iter().zip(first).map(|(a, b)| a / b).collect();
    ratios.sort_by(|a, b| a.total_cmp(b));
    println!(
        "{:<36} {:>7.1} GB/s   ratio {:>6.3} [{:.3} .. {:.3}]",
        name,
        s[s.len() / 2],
        ratios[ratios.len() / 2],
        ratios[0],
        ratios[ratios.len() - 1]
    );
}

/// Interleaved samples of every variant, in a rotating order.
fn collect_samples(
    variants: &[(String, Variant)],
    (weights, acts): (&[u8], &Acts),
    rows: usize,
    (threads, repeats): (usize, usize),
) -> Vec<Vec<f64>> {
    let mut samples: Vec<Vec<f64>> = vec![Vec::new(); variants.len()];
    for rep in 0..repeats {
        for k in 0..variants.len() {
            let idx = (k + rep) % variants.len();
            samples[idx].push(time_variant(&variants[idx].1, weights, acts, rows, threads));
        }
    }
    samples
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let mib: usize = args.get(1).and_then(|s| s.parse().ok()).unwrap_or(768);
    let repeats: usize = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(9);
    let n_acts: usize = args.get(3).and_then(|s| s.parse().ok()).unwrap_or(1);
    let row_bytes = BLOCKS_PER_ROW * MXFP4;
    let rows = (mib << 20) / row_bytes;

    let mut next = xorshift_source();
    let weights = build_weights(rows, row_bytes, &mut next);
    let acts = build_acts(n_acts, &mut next);
    let variants = build_variants(sys::avxvnni_available(), n_acts);

    println!(
        "buffer {} MiB = {rows} rows, {n_acts} activation(s); {repeats} interleaved repeats; ratios are paired against \
            the first variant",
        weights.len() >> 20
    );
    for threads in [1usize, 10] {
        let samples = collect_samples(&variants, (&weights, &acts), rows, (threads, repeats));
        println!(
            "-- {threads} thread(s); weight GB/s (each byte used against {n_acts} activation(s))"
        );
        for (i, (name, _)) in variants.iter().enumerate() {
            print_variant_row(name, &samples[i], &samples[0]);
        }
    }
}
