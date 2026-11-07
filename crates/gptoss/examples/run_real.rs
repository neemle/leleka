//! Run the decoder on a real gpt-oss GGUF from token ids and print the greedy continuation.
//!
//! Run: `cargo run --release -p leleka-gptoss --example run_real -- <model.gguf> <ids,comma,separated> [new_tokens]
//! [threads]`
//! Output: one line `ids: [...]` with the generated token ids, the top-5 log-probabilities of the first
//! generated position, and the per-token timings. Correctness probe, not a benchmark: it is single
//! stream, the first tokens page the weights in, and the machine state is not controlled.

use leleka_cpu_kernels::Dispatch;
use leleka_cpu_sys::mapping::Mapping;
use leleka_gguf::Gguf;
use leleka_gptoss::{Model, State};
use std::fs::File;
use std::io::BufReader;
use std::path::Path;
use std::time::Instant;

/// The prompt: `synth:N` makes a deterministic pseudo-random prompt of N ids (to time long prefills), else
/// comma separated token ids.
fn parse_prompt(arg: &str) -> Vec<u32> {
    if let Some(n) = arg.strip_prefix("synth:") {
        let mut s = 0x2545_F491_4F6C_DD1Du64;
        (0..n.parse::<usize>().expect("synth:N"))
            .map(|_| {
                s ^= s << 13;
                s ^= s >> 7;
                s ^= s << 17;
                1000 + (s % 60_000) as u32
            })
            .collect()
    } else {
        arg.split(',')
            .map(|s| s.trim().parse().expect("token ids are integers"))
            .collect()
    }
}

/// Load the model; `capacity` is only reported.
fn load_model(path: &Path, threads: usize, capacity: usize) -> Model {
    let size = std::fs::metadata(path).expect("model file").len();
    let gguf =
        Gguf::read(BufReader::with_capacity(1 << 20, File::open(path).expect("open")), size).expect("valid GGUF");
    let map = Mapping::open(path).expect("map model");
    if std::env::var_os("LELEKA_WARM").is_some() {
        let t = Instant::now();
        let sum = map.touch_pages();
        eprintln!(
            "touched every page in {:.2} s (checksum {sum})",
            t.elapsed().as_secs_f64()
        );
    }
    let dispatch = Dispatch::from_env().expect("kernel level");
    let t0 = Instant::now();
    let mut model = Model::load(std::sync::Arc::new(map), &gguf, dispatch, threads).expect("load model");
    if let Some(chunk) = std::env::var("LELEKA_PREFILL_CHUNK").ok().and_then(|s| s.parse().ok()) {
        model.set_prefill_chunk(chunk);
    }
    eprintln!(
        "loaded in {:.2} s; kernels {}; {threads} threads; context capacity {capacity}",
        t0.elapsed().as_secs_f64(),
        dispatch.isa(),
    );
    model
}

/// Top-5 log-probabilities (`id:logprob`) of the position the logits are for.
fn top5(logits: &[f32]) -> Vec<String> {
    let max = logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    let z: f64 = logits.iter().map(|l| f64::from(l - max).exp()).sum();
    let mut order: Vec<usize> = (0..logits.len()).collect();
    order.sort_by(|a, b| logits[*b].total_cmp(&logits[*a]));
    order
        .iter()
        .take(5)
        .map(|i| format!("{}:{:.4}", i, f64::from(logits[*i] - max) - z.ln()))
        .collect()
}

/// The gap between the two largest logits.
fn gap(logits: &[f32]) -> f32 {
    let (mut a, mut b) = (f32::NEG_INFINITY, f32::NEG_INFINITY);
    for l in logits {
        if *l > a {
            b = a;
            a = *l;
        } else if *l > b {
            b = *l;
        }
    }
    a - b
}

/// Decode greedily; the generated ids, the top1-top2 gaps and the milliseconds of every forward step.
fn decode(
    model: &Model,
    state: &mut State,
    mut next: u32,
    (start, new_tokens): (usize, usize),
) -> (Vec<u32>, Vec<f32>, Vec<f64>) {
    let mut out = Vec::new();
    let mut decode_ms = Vec::new();
    let mut margins = vec![gap(&state.logits)];
    for step in 0..new_tokens {
        let pos = start + step;
        out.push(next);
        if out.len() == new_tokens {
            break;
        }
        let t = Instant::now();
        next = model.forward(state, next, pos).expect("forward");
        margins.push(gap(&state.logits));
        decode_ms.push(t.elapsed().as_secs_f64() * 1000.0);
    }
    (out, margins, decode_ms)
}

/// Prefill the prompt; the greedy token after it and the milliseconds it took. The profile is then reset so it
/// covers the decode steps only.
fn timed_prefill(model: &Model, state: &mut State, prompt: &[u32]) -> (u32, f64) {
    let t_prefill = Instant::now();
    let next = model
        .prefill(state, prompt, 0)
        .expect("prefill")
        .expect("a non-empty prompt");
    let prefill_ms = t_prefill.elapsed().as_secs_f64() * 1000.0;
    if prompt.len() > 1 {
        eprintln!("prefill chunk {}: {}", model.prefill_chunk(), state.profile.report());
    }
    state.profile = Default::default();
    (next, prefill_ms)
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.len() < 2 {
        eprintln!("usage: run_real <model.gguf> <ids> [new_tokens] [threads]");
        std::process::exit(2);
    }
    let prompt = parse_prompt(&args[1]);
    let new_tokens: usize = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(16);
    let threads: usize = args
        .get(3)
        .and_then(|s| s.parse().ok())
        .unwrap_or_else(|| std::thread::available_parallelism().map_or(1, |n| n.get()));
    let model = load_model(Path::new(&args[0]), threads, prompt.len() + new_tokens + 1);

    let mut state = State::new(&model.config, prompt.len() + new_tokens + 1);
    let (next, prefill_ms) = timed_prefill(&model, &mut state, &prompt);
    let top = top5(&state.logits);
    let (out, margins, decode_ms) = decode(&model, &mut state, next, (prompt.len(), new_tokens));
    println!("ids: {out:?}");
    print_summary(&state, (&top, &margins), &decode_ms, (prompt.len(), prefill_ms));
}

/// The margins (when asked for), the first position's top 5, the profile and the timing line.
fn print_summary(
    state: &State,
    (top, margins): (&[String], &[f32]),
    decode_ms: &[f64],
    (prompt_len, prefill_ms): (usize, f64),
) {
    if std::env::var_os("LELEKA_MARGINS").is_some() {
        println!(
            "margin top1-top2 logit gap per generated token: {}",
            margins.iter().map(|m| format!("{m:.3}")).collect::<Vec<_>>().join(" ")
        );
    }
    println!(
        "top5 logprob (id:logprob) at first generated position: {}",
        top.join(" ")
    );
    let mean = decode_ms.iter().sum::<f64>() / decode_ms.len().max(1) as f64;
    println!("{}", state.profile.report());
    println!(
        "prefill {} tokens in {:.0} ms; decode mean {:.0} ms per token ({:.2} tokens/s) over {} tokens (cold start, \
            uncontrolled machine)",
        prompt_len,
        prefill_ms,
        mean,
        1000.0 / mean.max(1e-9),
        decode_ms.len()
    );
}
