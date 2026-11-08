//! Prefill the same prompt on the CPU and with the NPU service and compare what they leave behind (last-token
//! distribution, KV caches, greedy continuation) and the times.
//!
//! Run: `cargo run --release -p leleka-gptoss-npu --example npu_prefill -- <model.gguf> <openvino root> <service exe>
//! <device> <ids|synth:N> [batch] [decode]`
//! Set `LELEKA_SKIP_CPU=1` to time the NPU path only.

use leleka_cpu_kernels::Dispatch;
use leleka_cpu_sys::mapping::Mapping;
use leleka_gguf::Gguf;
use leleka_gptoss::{Model, State};
use leleka_gptoss_npu::NpuPrefill;
use leleka_gptoss_npu::client::ServiceConfig;
use std::fs::File;
use std::io::BufReader;
use std::path::{Path, PathBuf};
use std::time::Instant;

fn log_softmax(logits: &[f32]) -> Vec<f64> {
    let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let z: f64 = logits.iter().map(|l| f64::from(l - max).exp()).sum();
    logits.iter().map(|l| f64::from(l - max) - z.ln()).collect()
}

/// The prompt: `synth:N` makes N deterministic pseudo-random ids, else comma separated token ids.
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
        arg.split(',').map(|s| s.trim().parse().expect("token id")).collect()
    }
}

fn load_model(path: &Path) -> Model {
    let size = std::fs::metadata(path).expect("model file").len();
    let gguf =
        Gguf::read(BufReader::with_capacity(1 << 20, File::open(path).expect("open")), size).expect("valid GGUF");
    Model::load(
        std::sync::Arc::new(Mapping::open(path).expect("map model")),
        &gguf,
        Dispatch::from_env().expect("kernel level"),
        std::thread::available_parallelism().map_or(1, |n| n.get()),
    )
    .expect("load model")
}

/// The NPU service, with a shadow service on `LELEKA_SHADOW_DEVICE` when that is set.
fn start_accelerator(a: &[String], path: &Path, batch: usize) -> NpuPrefill {
    let config = ServiceConfig {
        service: PathBuf::from(&a[2]),
        openvino_root: PathBuf::from(&a[1]),
        device: a[3].clone(),
        model: path.to_path_buf(),
        cache_dir: None,
    };
    let mut accel = NpuPrefill::start(&config, batch).expect("start the NPU service");
    if let Ok(shadow_device) = std::env::var("LELEKA_SHADOW_DEVICE") {
        let shadow = ServiceConfig {
            device: shadow_device,
            ..config.clone()
        };
        accel = accel.with_shadow(&shadow).expect("start the shadow service");
    }
    accel
}

/// Prefill on the NPU and report the time; the state and the next token.
fn npu_prefill(model: &Model, accel: &mut NpuPrefill, prompt: &[u32], capacity: usize) -> (State, u32) {
    let mut npu_state = State::new(&model.config, capacity);
    let t = Instant::now();
    let accelerate = leleka_gptoss::PrefillOffload {
        accelerator: accel,
        min_tokens: 1,
    };
    let npu = model
        .prefill_reuse_accelerated(&mut npu_state, prompt, accelerate, &mut |_, _| true)
        .expect("npu prefill")
        .expect("not cancelled");
    let s = t.elapsed().as_secs_f64();
    println!(
        "npu prefill: {} tokens in {s:.2} s ({:.1} tok/s), next {}
  {}",
        prompt.len(),
        prompt.len() as f64 / s,
        npu.next,
        accel.timings().report()
    );
    (npu_state, npu.next)
}

/// Prefill on the CPU and report the time; the state and the next token.
fn cpu_prefill(model: &Model, prompt: &[u32], capacity: usize) -> (State, u32) {
    let mut cpu = State::new(&model.config, capacity);
    let t = Instant::now();
    let cpu_reuse = model.prefill_reuse(&mut cpu, prompt).expect("cpu prefill");
    let s = t.elapsed().as_secs_f64();
    println!(
        "cpu prefill: {} tokens in {s:.2} s ({:.1} tok/s), next {}",
        prompt.len(),
        prompt.len() as f64 / s,
        cpu_reuse.next
    );
    (cpu, cpu_reuse.next)
}

/// The last-token distributions: top-1 agreement, KL divergence and largest logit gap.
fn compare_last_token(cpu: &State, npu_state: &State, (cpu_next, npu_next): (u32, u32)) {
    let (lc, ln) = (log_softmax(&cpu.logits), log_softmax(&npu_state.logits));
    let kl: f64 = lc.iter().zip(&ln).map(|(p, q)| p.exp() * (p - q)).sum();
    let gap = cpu
        .logits
        .iter()
        .zip(&npu_state.logits)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0f32, f32::max);
    println!(
        "last token: top-1 {} (cpu {cpu_next} npu {npu_next}), KL(cpu||npu) {kl:.6}, max logit gap {gap:.4}",
        if cpu_next == npu_next { "agree" } else { "DIFFER" },
    );
}

/// Greedy continuation of `decode` tokens from each cache.
fn compare_continuations(
    model: &Model,
    (cpu, npu_state): (&mut State, &mut State),
    (x0, y0): (u32, u32),
    (len, decode): (usize, usize),
) {
    let (mut x, mut y) = (x0, y0);
    let (mut sx, mut sy) = (vec![x], vec![y]);
    for i in 0..decode {
        x = model.forward(cpu, x, len + i).expect("cpu decode");
        y = model.forward(npu_state, y, len + i).expect("npu-cache decode");
        sx.push(x);
        sy.push(y);
    }
    println!(
        "continuation from cpu cache: {sx:?}
continuation from npu cache: {sy:?}"
    );
}

/// The optional service batch and number of tokens to decode.
fn parse_batch_decode(a: &[String]) -> (usize, usize) {
    let batch = a
        .get(5)
        .and_then(|s| s.parse().ok())
        .unwrap_or(leleka_gptoss_npu::DEFAULT_BATCH);
    (batch, a.get(6).and_then(|s| s.parse().ok()).unwrap_or(8))
}

fn main() {
    let a: Vec<String> = std::env::args().skip(1).collect();
    if a.len() < 5 {
        eprintln!(
            "usage: npu_prefill <model.gguf> <openvino root> <service exe> <device> <ids|synth:N> [batch] [decode]"
        );
        std::process::exit(2);
    }
    let prompt = parse_prompt(&a[4]);
    let (batch, decode) = parse_batch_decode(&a);
    let path = Path::new(&a[0]);
    let model = load_model(path);
    let capacity = prompt.len() + decode + 1;
    let mut accel = start_accelerator(&a, path, batch);
    println!("service device: {}, batch {batch}", accel.device_name());

    let (mut npu_state, npu_next) = npu_prefill(&model, &mut accel, &prompt, capacity);
    if std::env::var_os("LELEKA_SKIP_CPU").is_some() {
        return;
    }
    let (mut cpu, cpu_next) = cpu_prefill(&model, &prompt, capacity);
    compare_last_token(&cpu, &npu_state, (cpu_next, npu_next));
    layer_report(&model, &cpu, &npu_state, prompt.len());
    compare_continuations(
        &model,
        (&mut cpu, &mut npu_state),
        (cpu_next, npu_next),
        (prompt.len(), decode),
    );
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

/// Relative rms difference of two half-precision arrays.
fn rel_rms(a: &[u16], b: &[u16]) -> f64 {
    let (mut num, mut den) = (0f64, 0f64);
    for (x, y) in a.iter().zip(b) {
        let (fx, fy) = (f64::from(half(*x)), f64::from(half(*y)));
        num += (fx - fy) * (fx - fy);
        den += fx * fx;
    }
    (num / den).sqrt()
}

/// Per-layer cache differences between two states, to find where two prefills first part.
#[allow(dead_code)]
fn layer_report(model: &Model, a: &State, b: &State, tokens: usize) {
    for l in 0..model.config.blocks {
        let (ak, av) = a.kv_rows(l, 0, tokens);
        let (bk, bv) = b.kv_rows(l, 0, tokens);
        println!(
            "layer {l:>2}: keys {:.2e} values {:.2e}",
            rel_rms(&ak, &bk),
            rel_rms(&av, &bv)
        );
    }
}
