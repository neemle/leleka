//! Time of one decoder pass over n tokens (n = 1..=max) at a fixed position, as used by speculative verification:
//! `forward` for one token, `logits_after_each` for a batch. The cache is cut back to the prompt after every pass,
//! sizes are interleaved in a different order each round, and the median per size is printed.
//!
//! Run: `cargo run --release -p leleka-gptoss --example batch_cost -- <model.gguf> [prompt_tokens] [max_n] [rounds] [threads]`
//! The prompt is deterministic pseudo-random ids. Machine state is not controlled.

use leleka_cpu_kernels::Dispatch;
use leleka_cpu_sys::mapping::Mapping;
use leleka_gguf::Gguf;
use leleka_gptoss::{Model, State};
use std::fs::File;
use std::io::BufReader;
use std::path::Path;
use std::time::Instant;

fn ids(n: usize, mut s: u64) -> Vec<u32> {
    (0..n)
        .map(|_| {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            1000 + (s % 60_000) as u32
        })
        .collect()
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.is_empty() {
        eprintln!("usage: batch_cost <model.gguf> [prompt_tokens] [max_n] [rounds] [threads]");
        std::process::exit(2);
    }
    let arg = |i: usize, d: usize| args.get(i).and_then(|s| s.parse().ok()).unwrap_or(d);
    let (prompt_len, max_n, rounds) = (arg(1, 900), arg(2, 9), arg(3, 5));
    let threads = arg(
        4,
        std::thread::available_parallelism().map_or(1, |n| n.get()),
    );
    let path = Path::new(&args[0]);
    let size = std::fs::metadata(path).expect("model file").len();
    let gguf = Gguf::read(
        BufReader::with_capacity(1 << 20, File::open(path).expect("open")),
        size,
    )
    .expect("valid GGUF");
    let map = Mapping::open(path).expect("map model");
    map.touch_pages();
    let model = Model::load(
        std::sync::Arc::new(map),
        &gguf,
        Dispatch::from_env().expect("kernel level"),
        threads,
    )
    .expect("load model");
    let prompt = ids(prompt_len, 0x2545_F491_4F6C_DD1D);
    let mut state = State::new(&model.config, prompt_len + max_n + 1);
    let t = Instant::now();
    model.prefill(&mut state, &prompt, 0).expect("prefill");
    eprintln!(
        "prefill of {prompt_len} tokens: {:.1} s; {threads} threads",
        t.elapsed().as_secs_f64()
    );
    let mut times: Vec<Vec<f64>> = vec![Vec::new(); max_n + 1];
    for round in 0..rounds + 1 {
        let mut order: Vec<usize> = (1..=max_n).collect();
        order.rotate_left(round % max_n);
        if round % 2 == 1 {
            order.reverse();
        }
        for n in order {
            let batch = ids(n, 77 + round as u64 * 31 + n as u64);
            state.truncate(prompt_len);
            let t = Instant::now();
            if n == 1 {
                model
                    .forward(&mut state, batch[0], prompt_len)
                    .expect("forward");
            } else {
                model
                    .logits_after_each(&mut state, &batch, prompt_len)
                    .expect("batch");
            }
            if round > 0 {
                // round 0 is a warm-up
                times[n].push(t.elapsed().as_secs_f64() * 1000.0);
            }
        }
    }
    let single = {
        let mut v = times[1].clone();
        v.sort_by(f64::total_cmp);
        v[v.len() / 2]
    };
    println!("n\tmedian ms\tms per token\tcost vs n single steps");
    for (n, v) in times.iter_mut().enumerate().skip(1) {
        v.sort_by(f64::total_cmp);
        let m = v[v.len() / 2];
        println!(
            "{n}\t{m:.0}\t{:.0}\t{:.2}\t(runs {:?})",
            m / n as f64,
            m / (single * n as f64),
            v.iter().map(|x| x.round()).collect::<Vec<_>>()
        );
    }
}
