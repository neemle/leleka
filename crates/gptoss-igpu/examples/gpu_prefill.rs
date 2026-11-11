//! Prefill the same prompt on the CPU and on the GPU and compare what they leave behind: the last-token
//! distribution (top-1, KL divergence, largest logit gap), the KV caches, and the next few greedy tokens
//! decoded by the CPU from each cache. Also reports the times. Correctness probe, not a benchmark: one
//! run, the machine state is not controlled.
//!
//! Run: `cargo run --release -p leleka-gptoss-igpu --example gpu_prefill -- <model.gguf> <ids|synth:N> [decode_tokens]
//! [batch]`

use leleka_cpu_kernels::Dispatch;
use leleka_cpu_sys::mapping::Mapping;
use leleka_gguf::Gguf;
use leleka_gptoss::{Model, State};
use leleka_gptoss_igpu::GpuPrefill;
use std::fs::File;
use std::io::BufReader;
use std::path::Path;
use std::time::Instant;

fn log_softmax(logits: &[f32]) -> Vec<f64> {
    let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let z: f64 = logits.iter().map(|l| f64::from(l - max).exp()).sum();
    logits.iter().map(|l| f64::from(l - max) - z.ln()).collect()
}

/// The prompt token ids: `synth:N` makes N deterministic pseudo-random ids, else a comma separated list.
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

fn load_model(path: &Path) -> Model {
    let size = std::fs::metadata(path).expect("model file").len();
    let gguf =
        Gguf::read(BufReader::with_capacity(1 << 20, File::open(path).expect("open")), size).expect("valid GGUF");
    let threads = std::thread::available_parallelism().map_or(1, |n| n.get());
    Model::load(
        std::sync::Arc::new(Mapping::open(path).expect("map model")),
        &gguf,
        Dispatch::from_env().expect("kernel level"),
        threads,
    )
    .expect("load model")
}

/// Prefill on the GPU; the state, the next token and the seconds it took.
fn gpu_prefill(model: &Model, accel: &mut GpuPrefill, prompt: &[u32], capacity: usize) -> (State, u32, f64) {
    let mut state = State::new(&model.config, capacity);
    let t = Instant::now();
    let accelerate = leleka_gptoss::PrefillOffload {
        accelerator: accel,
        min_tokens: 1,
    };
    let reuse = model
        .prefill_reuse_accelerated(&mut state, prompt, accelerate, &mut |_, _| true)
        .expect("gpu prefill")
        .expect("not cancelled");
    (state, reuse.next, t.elapsed().as_secs_f64())
}

fn report_gpu_prefill(accel: &GpuPrefill, tokens: usize, next: u32, seconds: f64) {
    println!(
        "gpu prefill: {} tokens in {:.2} s ({:.1} tok/s), next {}\n  {}",
        tokens,
        seconds,
        tokens as f64 / seconds,
        next,
        accel.timings().report()
    );
}

/// GPU timing only (long prompts, where the CPU run would take minutes).
fn gpu_only(model: &Model, prompt: &[u32], capacity: usize, batch: usize) {
    let mut accel = GpuPrefill::new().expect("a GPU").with_batch(batch);
    println!(
        "estimated memory for this prompt: {} MiB",
        accel.estimate_bytes(model, prompt.len()) >> 20
    );
    let (_, next, seconds) = gpu_prefill(model, &mut accel, prompt, capacity);
    report_gpu_prefill(&accel, prompt.len(), next, seconds);
}

/// The distributions after the last prompt token: top-1 agreement, KL divergence, largest logit gap.
fn compare_distributions(cpu: &State, gpu: &State, (cpu_next, gpu_next): (u32, u32)) {
    let (lp_cpu, lp_gpu) = (log_softmax(&cpu.logits), log_softmax(&gpu.logits));
    let kl: f64 = lp_cpu.iter().zip(&lp_gpu).map(|(p, q)| p.exp() * (p - q)).sum();
    let max_gap = cpu
        .logits
        .iter()
        .zip(&gpu.logits)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    println!(
        "last token: top-1 {} (cpu {cpu_next} gpu {gpu_next}), KL(cpu||gpu) {kl:.6}, max logit gap {max_gap:.4}",
        if cpu_next == gpu_next { "agree" } else { "DIFFER" },
    );
}

/// Fraction of halves that differ between two caches.
fn differing_fraction(a: &[u16], b: &[u16]) -> f64 {
    a.iter().zip(b).filter(|(x, y)| x != y).count() as f64 / a.len() as f64
}

/// Largest difference in ulps and relative rms error between two caches.
fn cache_error(a: &[u16], b: &[u16]) -> String {
    let (mut max_ulp, mut num, mut den) = (0i32, 0f64, 0f64);
    for (x, y) in a.iter().zip(b) {
        max_ulp = max_ulp.max((i32::from(*x) - i32::from(*y)).abs());
        let (fx, fy) = (f64::from(half(*x)), f64::from(half(*y)));
        num += (fx - fy) * (fx - fy);
        den += fx * fx;
    }
    format!("max {max_ulp} ulp, relative rms error {:.2e}", (num / den).sqrt())
}

/// The KV caches of four layers: fraction of halves that differ, largest relative difference.
fn compare_caches(model: &Model, cpu: &State, gpu: &State, tokens: usize) {
    for l in [0usize, 1, model.config.blocks / 2, model.config.blocks - 1] {
        let (ck, cv) = cpu.kv_rows(l, 0, tokens);
        let (gk, gv) = gpu.kv_rows(l, 0, tokens);
        println!(
            "layer {l}: halves differing  keys {:.4}  values {:.4}",
            differing_fraction(&ck, &gk),
            differing_fraction(&cv, &gv)
        );
        println!(
            "        keys {} | values {}",
            cache_error(&ck, &gk),
            cache_error(&cv, &gv)
        );
    }
}

/// Greedy continuation of `decode` tokens from each cache.
fn compare_continuations(
    model: &Model,
    (cpu, gpu): (&mut State, &mut State),
    nexts: (u32, u32),
    (len, decode): (usize, usize),
) {
    let (mut a, mut b) = nexts;
    let (mut seq_a, mut seq_b) = (vec![a], vec![b]);
    for i in 0..decode {
        a = model.forward(cpu, a, len + i).expect("cpu decode");
        b = model.forward(gpu, b, len + i).expect("gpu-cache decode");
        seq_a.push(a);
        seq_b.push(b);
    }
    println!("continuation from cpu cache: {seq_a:?}");
    println!("continuation from gpu cache: {seq_b:?}");
}

/// Prefill on the CPU and report the time; the state and the next token.
fn cpu_prefill(model: &Model, prompt: &[u32], capacity: usize) -> (State, u32) {
    let mut cpu = State::new(&model.config, capacity);
    let t = Instant::now();
    let cpu_reuse = model.prefill_reuse(&mut cpu, prompt).expect("cpu prefill");
    let cpu_s = t.elapsed().as_secs_f64();
    println!(
        "cpu prefill: {} tokens in {:.2} s ({:.1} tok/s), next {}",
        prompt.len(),
        cpu_s,
        prompt.len() as f64 / cpu_s,
        cpu_reuse.next
    );
    (cpu, cpu_reuse.next)
}

/// Open the GPU and say which one it is and how much memory the prompt needs.
fn open_gpu(model: &Model, tokens: usize, batch: usize) -> GpuPrefill {
    let accel = GpuPrefill::new().expect("a GPU").with_batch(batch);
    println!(
        "gpu: {}, batch {batch}, estimated memory for this prompt {} MiB",
        accel.adapter_name(),
        accel.estimate_bytes(model, tokens) >> 20
    );
    accel
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.len() < 2 {
        eprintln!("usage: gpu_prefill <model.gguf> <ids|synth:N> [decode_tokens] [batch]");
        std::process::exit(2);
    }
    let prompt = parse_prompt(&args[1]);
    let decode: usize = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(8);
    let batch: usize = args
        .get(3)
        .and_then(|s| s.parse().ok())
        .unwrap_or(leleka_gptoss_igpu::DEFAULT_BATCH);
    let model = load_model(Path::new(&args[0]));
    let capacity = prompt.len() + decode + 1;
    if std::env::var_os("LELEKA_SKIP_CPU").is_some() {
        return gpu_only(&model, &prompt, capacity, batch);
    }

    let (mut cpu, cpu_next) = cpu_prefill(&model, &prompt, capacity);

    // GPU
    let mut accel = open_gpu(&model, prompt.len(), batch);
    let (mut gpu_state, gpu_next, gpu_s) = gpu_prefill(&model, &mut accel, &prompt, capacity);
    report_gpu_prefill(&accel, prompt.len(), gpu_next, gpu_s);
    let nexts = (cpu_next, gpu_next);
    compare_distributions(&cpu, &gpu_state, nexts);
    compare_caches(&model, &cpu, &gpu_state, prompt.len());
    compare_continuations(&model, (&mut cpu, &mut gpu_state), nexts, (prompt.len(), decode));
}

fn half(bits: u16) -> f32 {
    let sign = if bits & 0x8000 != 0 { -1.0f32 } else { 1.0 };
    let exp = i32::from((bits >> 10) & 0x1F);
    let man = f32::from(bits & 0x3FF);
    match exp {
        0 => sign * man * 2f32.powi(-24),
        31 => f32::NAN,
        _ => sign * (1.0 + man / 1024.0) * 2f32.powi(exp - 15),
    }
}
