//! Prefill the same prompt on the CPU and on the GPU and compare what they leave behind: the last-token
//! distribution (top-1, KL divergence, largest logit gap), the KV caches, and the next few greedy tokens
//! decoded by the CPU from each cache. Also reports the times. Correctness probe, not a benchmark: one
//! run, the machine state is not controlled.
//!
//! Run: `cargo run --release -p leleka-gptoss-igpu --example gpu_prefill -- <model.gguf> <ids|synth:N> [decode_tokens] [batch]`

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

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.len() < 2 {
        eprintln!("usage: gpu_prefill <model.gguf> <ids|synth:N> [decode_tokens] [batch]");
        std::process::exit(2);
    }
    let prompt: Vec<u32> = if let Some(n) = args[1].strip_prefix("synth:") {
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
        args[1]
            .split(',')
            .map(|s| s.trim().parse().expect("token ids are integers"))
            .collect()
    };
    let decode: usize = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(8);
    let batch: usize = args
        .get(3)
        .and_then(|s| s.parse().ok())
        .unwrap_or(leleka_gptoss_igpu::DEFAULT_BATCH);
    let path = Path::new(&args[0]);
    let size = std::fs::metadata(path).expect("model file").len();
    let gguf = Gguf::read(
        BufReader::with_capacity(1 << 20, File::open(path).expect("open")),
        size,
    )
    .expect("valid GGUF");
    let threads = std::thread::available_parallelism().map_or(1, |n| n.get());
    let model = Model::load(
        std::sync::Arc::new(Mapping::open(path).expect("map model")),
        &gguf,
        Dispatch::from_env().expect("kernel level"),
        threads,
    )
    .expect("load model");
    let capacity = prompt.len() + decode + 1;

    if std::env::var_os("LELEKA_SKIP_CPU").is_some() {
        // GPU timing only (long prompts, where the CPU run would take minutes)
        let mut accel = GpuPrefill::new().expect("a GPU").with_batch(batch);
        println!(
            "estimated memory for this prompt: {} MiB",
            accel.estimate_bytes(&model, prompt.len()) >> 20
        );
        let mut state = State::new(&model.config, capacity);
        let t = Instant::now();
        let reuse = model
            .prefill_reuse_accelerated(&mut state, &prompt, &mut accel, 1, &mut |_, _| true)
            .expect("gpu prefill")
            .expect("not cancelled");
        let s = t.elapsed().as_secs_f64();
        println!(
            "gpu prefill: {} tokens in {:.2} s ({:.1} tok/s), next {}\n  {}",
            prompt.len(),
            s,
            prompt.len() as f64 / s,
            reuse.next,
            accel.timings().report()
        );
        return;
    }

    // CPU
    let mut cpu = State::new(&model.config, capacity);
    let t = Instant::now();
    let cpu_reuse = model.prefill_reuse(&mut cpu, &prompt).expect("cpu prefill");
    let cpu_s = t.elapsed().as_secs_f64();
    println!(
        "cpu prefill: {} tokens in {:.2} s ({:.1} tok/s), next {}",
        prompt.len(),
        cpu_s,
        prompt.len() as f64 / cpu_s,
        cpu_reuse.next
    );

    // GPU
    let mut accel = GpuPrefill::new().expect("a GPU").with_batch(batch);
    println!(
        "gpu: {}, batch {batch}, estimated memory for this prompt {} MiB",
        accel.adapter_name(),
        accel.estimate_bytes(&model, prompt.len()) >> 20
    );
    let mut gpu_state = State::new(&model.config, capacity);
    let t = Instant::now();
    let gpu_reuse = model
        .prefill_reuse_accelerated(&mut gpu_state, &prompt, &mut accel, 1, &mut |_, _| true)
        .expect("gpu prefill")
        .expect("not cancelled");
    let gpu_s = t.elapsed().as_secs_f64();
    println!(
        "gpu prefill: {} tokens in {:.2} s ({:.1} tok/s), next {}\n  {}",
        prompt.len(),
        gpu_s,
        prompt.len() as f64 / gpu_s,
        gpu_reuse.next,
        accel.timings().report()
    );

    // distributions after the last prompt token
    let (lp_cpu, lp_gpu) = (log_softmax(&cpu.logits), log_softmax(&gpu_state.logits));
    let kl: f64 = lp_cpu
        .iter()
        .zip(&lp_gpu)
        .map(|(p, q)| p.exp() * (p - q))
        .sum();
    let max_gap = cpu
        .logits
        .iter()
        .zip(&gpu_state.logits)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    println!(
        "last token: top-1 {} (cpu {} gpu {}), KL(cpu||gpu) {kl:.6}, max logit gap {max_gap:.4}",
        if cpu_reuse.next == gpu_reuse.next {
            "agree"
        } else {
            "DIFFER"
        },
        cpu_reuse.next,
        gpu_reuse.next
    );

    // caches: fraction of halves that differ, largest relative difference
    for l in [0usize, 1, model.config.blocks / 2, model.config.blocks - 1] {
        let (ck, cv) = cpu.kv_rows(l, 0, prompt.len());
        let (gk, gv) = gpu_state.kv_rows(l, 0, prompt.len());
        let diff = |a: &[u16], b: &[u16]| {
            a.iter().zip(b).filter(|(x, y)| x != y).count() as f64 / a.len() as f64
        };
        println!(
            "layer {l}: halves differing  keys {:.4}  values {:.4}",
            diff(&ck, &gk),
            diff(&cv, &gv)
        );
        let stats = |a: &[u16], b: &[u16]| {
            let (mut max_ulp, mut num, mut den) = (0i32, 0f64, 0f64);
            for (x, y) in a.iter().zip(b) {
                max_ulp = max_ulp.max((i32::from(*x) - i32::from(*y)).abs());
                let (fx, fy) = (f64::from(half(*x)), f64::from(half(*y)));
                num += (fx - fy) * (fx - fy);
                den += fx * fx;
            }
            format!(
                "max {max_ulp} ulp, relative rms error {:.2e}",
                (num / den).sqrt()
            )
        };
        println!(
            "        keys {} | values {}",
            stats(&ck, &gk),
            stats(&cv, &gv)
        );
    }

    // greedy continuation from each cache
    let (mut a, mut b) = (cpu_reuse.next, gpu_reuse.next);
    let (mut seq_a, mut seq_b) = (vec![a], vec![b]);
    for i in 0..decode {
        a = model
            .forward(&mut cpu, a, prompt.len() + i)
            .expect("cpu decode");
        b = model
            .forward(&mut gpu_state, b, prompt.len() + i)
            .expect("gpu-cache decode");
        seq_a.push(a);
        seq_b.push(b);
    }
    println!("continuation from cpu cache: {seq_a:?}");
    println!("continuation from gpu cache: {seq_b:?}");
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
