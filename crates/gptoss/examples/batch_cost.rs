//! Time of one decoder pass over n tokens (n = 1..=max) at a fixed position, as used by speculative verification:
//! `forward` for one token, `logits_after_each` for a batch. The cache is cut back to the prompt after every pass,
//! sizes are interleaved in a different order each round, and the median per size is printed.
//! With `ab` every pass runs twice back to back, without and with the multi-activation kernels
//! ([`Model::set_multi_activation`], identical values), alternating which goes first, and the paired ratios are
//! printed.
//!
//! Run: `cargo run --release -p leleka-gptoss --example batch_cost -- <model.gguf> [prompt_tokens] [max_n] [rounds]
//! [threads] [ab]`
//! The prompt is deterministic pseudo-random ids. Machine state is not controlled.

use leleka_cpu_kernels::Dispatch;
use leleka_cpu_sys::mapping::Mapping;
use leleka_gguf::Gguf;
use leleka_gptoss::{Model, Profile, State};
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

/// What `main` reads from the command line.
struct Settings {
    path: String,
    prompt_len: usize,
    max_n: usize,
    rounds: usize,
    threads: usize,
    paired: bool,
}

fn parse_settings() -> Settings {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.is_empty() {
        eprintln!("usage: batch_cost <model.gguf> [prompt_tokens] [max_n] [rounds] [threads] [ab]");
        std::process::exit(2);
    }
    let arg = |i: usize, d: usize| args.get(i).and_then(|s| s.parse().ok()).unwrap_or(d);
    Settings {
        prompt_len: arg(1, 900),
        max_n: arg(2, 9),
        rounds: arg(3, 5),
        threads: arg(4, std::thread::available_parallelism().map_or(1, |n| n.get())),
        paired: args.get(5).is_some_and(|s| s == "ab"),
        path: args[0].clone(),
    }
}

fn load_model(path: &Path, threads: usize) -> Model {
    let size = std::fs::metadata(path).expect("model file").len();
    let gguf =
        Gguf::read(BufReader::with_capacity(1 << 20, File::open(path).expect("open")), size).expect("valid GGUF");
    let map = Mapping::open(path).expect("map model");
    map.touch_pages();
    Model::load(
        std::sync::Arc::new(map),
        &gguf,
        Dispatch::from_env().expect("kernel level"),
        threads,
    )
    .expect("load model")
}

/// The timings and phase profiles of every arm, indexed `[arm][n]`.
struct Measurements {
    times: Vec<Vec<Vec<f64>>>,
    profiles: Vec<Vec<Profile>>,
    /// Paired passes whose two arms gave identical logits.
    identical: usize,
}

/// Logits of one pass over `batch`, as bits: one forward step for one token, else a batch.
fn run_pass(model: &Model, state: &mut State, batch: &[u32], prompt_len: usize) -> Vec<Vec<u32>> {
    let logits = if batch.len() == 1 {
        model.forward(state, batch[0], prompt_len).expect("forward");
        vec![state.logits.clone()]
    } else {
        model.logits_after_each(state, batch, prompt_len).expect("batch")
    };
    logits.iter().map(|l| l.iter().map(|x| x.to_bits()).collect()).collect()
}

/// Time the arms of one pass back to back, alternating which goes first.
fn measure_size(
    model: &mut Model,
    state: &mut State,
    (settings, arms): (&Settings, &[bool]),
    (round, n): (usize, usize),
    m: &mut Measurements,
) {
    let batch = ids(n, 77 + round as u64 * 31 + n as u64);
    let mut first_arm: Option<Vec<Vec<u32>>> = None;
    for k in 0..arms.len() {
        let arm = (k + round + n) % arms.len();
        model.set_multi_activation(arms[arm]);
        state.truncate(settings.prompt_len);
        let (bits, elapsed) = timed_pass(
            model,
            state,
            (&batch, settings.prompt_len),
            &mut m.profiles[arm][n],
            round > 0,
        );
        m.identical += usize::from(same_logits(&mut first_arm, bits, (round, n)));
        if round > 0 {
            // round 0 is a warm-up
            m.times[arm][n].push(elapsed.as_secs_f64() * 1000.0);
        }
    }
}

/// Keep the first arm's logits; the second arm's must be the same bit for bit (true when compared).
fn same_logits(first_arm: &mut Option<Vec<Vec<u32>>>, bits: Vec<Vec<u32>>, (round, n): (usize, usize)) -> bool {
    match first_arm {
        None => {
            *first_arm = Some(bits);
            false
        }
        Some(first) => {
            assert!(*first == bits, "the arms differ: round {round}, {n} tokens");
            true
        }
    }
}

/// One timed pass; it accumulates into `profile` (into a discarded one when `measured` is false).
fn timed_pass(
    model: &Model,
    state: &mut State,
    (batch, prompt_len): (&[u32], usize),
    profile: &mut Profile,
    measured: bool,
) -> (Vec<Vec<u32>>, std::time::Duration) {
    let mut warm_up = Profile::default();
    let profile = if measured { profile } else { &mut warm_up };
    std::mem::swap(&mut state.profile, profile);
    let t = Instant::now();
    let bits = run_pass(model, state, batch, prompt_len);
    let elapsed = t.elapsed();
    std::mem::swap(&mut state.profile, profile);
    (bits, elapsed)
}

fn median(v: &[f64]) -> f64 {
    let mut v = v.to_vec();
    v.sort_by(f64::total_cmp);
    v[v.len() / 2]
}

fn report_arm(arm: usize, multi: bool, m: &Measurements, (rounds, blocks): (usize, usize)) {
    let label = if multi {
        "multi-activation kernels"
    } else {
        "one-token kernel per token"
    };
    println!("{label}:");
    let single = median(&m.times[arm][1]);
    println!("n\tmedian ms\tms per token\tcost vs n single steps");
    for (n, v) in m.times[arm].iter().enumerate().skip(1) {
        let med = median(v);
        println!(
            "{n}\t{med:.0}\t{:.0}\t{:.2}\t(runs {:?})",
            med / n as f64,
            med / (single * n as f64),
            v.iter().map(|x| x.round()).collect::<Vec<_>>()
        );
    }
    println!("phase breakdown, per token, summed over the measured rounds:");
    for (n, p) in m.profiles[arm].iter().enumerate().skip(1) {
        let experts = p.experts_read as f64 / (rounds * blocks) as f64;
        println!("{n}\t{} | distinct experts per layer {experts:.1}", p.report());
    }
}

fn report_paired(m: &Measurements) {
    println!(
        "logits of the two arms identical bit for bit in all {} paired passes",
        m.identical
    );
    println!("paired: time with multi-activation kernels / time without, per round");
    println!("n\tmedian ratio\t(ratios)");
    for (n, (with, without)) in m.times[1].iter().zip(&m.times[0]).enumerate().skip(1) {
        let ratios: Vec<f64> = with.iter().zip(without).map(|(on, off)| on / off).collect();
        println!(
            "{n}\t{:.3}\t{:?}",
            median(&ratios),
            ratios.iter().map(|r| (r * 1000.0).round() / 1000.0).collect::<Vec<_>>()
        );
    }
}

/// Prefill the prompt (untimed in the results; its time goes to standard error).
fn warm_prefill(model: &Model, state: &mut State, prompt: &[u32], settings: &Settings) {
    let t = Instant::now();
    model.prefill(state, prompt, 0).expect("prefill");
    eprintln!(
        "prefill of {} tokens: {:.1} s; {} threads",
        settings.prompt_len,
        t.elapsed().as_secs_f64(),
        settings.threads
    );
}

/// The warm-up round and the measured rounds; sizes are interleaved in a different order each round.
fn run_rounds(model: &mut Model, state: &mut State, (settings, arms): (&Settings, &[bool]), m: &mut Measurements) {
    for round in 0..settings.rounds + 1 {
        let mut order: Vec<usize> = (1..=settings.max_n).collect();
        order.rotate_left(round % settings.max_n);
        if round % 2 == 1 {
            order.reverse();
        }
        for n in order {
            measure_size(model, state, (settings, arms), (round, n), m);
        }
    }
}

fn main() {
    let settings = parse_settings();
    let mut model = load_model(Path::new(&settings.path), settings.threads);
    let prompt = ids(settings.prompt_len, 0x2545_F491_4F6C_DD1D);
    let mut state = State::new(&model.config, settings.prompt_len + settings.max_n + 1);
    warm_prefill(&model, &mut state, &prompt, &settings);
    // arm 0: one-token kernel per token, arm 1: multi-activation kernels (the default)
    let arms: Vec<bool> = if settings.paired { vec![false, true] } else { vec![true] };
    let mut m = Measurements {
        times: vec![vec![Vec::new(); settings.max_n + 1]; arms.len()],
        profiles: vec![vec![Profile::default(); settings.max_n + 1]; arms.len()],
        identical: 0,
    };
    run_rounds(&mut model, &mut state, (&settings, &arms), &mut m);
    for (arm, multi) in arms.iter().enumerate() {
        report_arm(arm, *multi, &m, (settings.rounds, model.config.blocks));
    }
    if settings.paired {
        report_paired(&m);
    }
}
