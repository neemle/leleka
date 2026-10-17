//! `leleka-igpu-worker --serve --model <gpt-oss.gguf> [--threads N] [--ctx N] [--no-warm] [--seed N]
//! [--gpu-min-tokens N] [--gpu-batch N] [--speculate] [--cache-slots N]` (experimental)
//!
//! The CPU worker's decoder and protocol with one addition: prompts that need at least `--gpu-min-tokens`
//! tokens computed are prefilled on the integrated GPU (STRA-219, `docs/igpu-prefill.md`); decoding stays on
//! the CPU. If no GPU is usable the worker says so on standard error and serves from the CPU only; if a GPU
//! prefill fails it is redone on the CPU and the GPU is not used again in that session.

use leleka_cpu_worker::engine::{self, LoadOptions};
use leleka_cpu_worker::serve::serve;
use leleka_gptoss_igpu::GpuPrefill;
use std::io::{self, BufReader};
use std::path::PathBuf;
use std::process::ExitCode;

const DEFAULT_CONTEXT: usize = 32_768;
/// Below this many tokens to compute the CPU is as fast or faster (128 tokens: CPU 7.0 s, GPU 11.3 s).
const DEFAULT_GPU_MIN_TOKENS: usize = 256;

struct Args {
    model: PathBuf,
    threads: usize,
    context: usize,
    warm: bool,
    seed: u64,
    gpu_min_tokens: usize,
    gpu_batch: usize,
    speculate: bool,
    cache_slots: usize,
}

fn usage() -> &'static str {
    "usage: leleka-igpu-worker --serve --model <gpt-oss.gguf> [--threads N] [--ctx N] [--no-warm] [--seed N] [--gpu-min-tokens N] [--gpu-batch N] [--speculate] [--cache-slots N]"
}

fn parse_args() -> Result<Args, String> {
    let mut args = std::env::args().skip(1);
    let mut model = None;
    let mut threads = std::thread::available_parallelism().map_or(1, |n| n.get());
    let mut context = DEFAULT_CONTEXT;
    let mut warm = true;
    let mut seed = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0x5EED, |d| d.as_nanos() as u64);
    let mut gpu_min_tokens = DEFAULT_GPU_MIN_TOKENS;
    let mut gpu_batch = leleka_gptoss_igpu::DEFAULT_BATCH;
    let mut speculate = false;
    let mut cache_slots = 1usize;
    let mut serving = false;
    let number = |name: &str, value: Option<String>| -> Result<u64, String> {
        value
            .and_then(|v| v.parse::<u64>().ok())
            .ok_or_else(|| format!("{name} needs a number"))
    };
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--serve" => serving = true,
            "--model" => model = Some(PathBuf::from(args.next().ok_or("--model needs a path")?)),
            "--threads" => threads = number("--threads", args.next())?.max(1) as usize,
            "--ctx" => context = number("--ctx", args.next())?.max(16) as usize,
            "--no-warm" => warm = false,
            "--speculate" => speculate = true,
            "--cache-slots" => {
                cache_slots = number("--cache-slots", args.next())?.clamp(1, 64) as usize
            }
            "--seed" => seed = number("--seed", args.next())?,
            "--gpu-min-tokens" => {
                gpu_min_tokens = number("--gpu-min-tokens", args.next())?.max(1) as usize;
            }
            "--gpu-batch" => gpu_batch = number("--gpu-batch", args.next())?.max(1) as usize,
            other => return Err(format!("unknown argument {other}")),
        }
    }
    if !serving {
        return Err("only --serve mode exists".into());
    }
    Ok(Args {
        model: model.ok_or("--model is required")?,
        threads,
        context,
        warm,
        seed,
        gpu_min_tokens,
        gpu_batch,
        speculate,
        cache_slots,
    })
}

fn main() -> ExitCode {
    let args = match parse_args() {
        Ok(args) => args,
        Err(message) => {
            eprintln!("leleka-igpu-worker: {message}\n{}", usage());
            return ExitCode::from(2);
        }
    };
    let loaded = match engine::load(&LoadOptions {
        model: &args.model,
        threads: args.threads,
        context: args.context,
        warm: args.warm,
    }) {
        Ok(loaded) => loaded,
        Err(message) => {
            eprintln!("leleka-igpu-worker: {message}");
            return ExitCode::FAILURE;
        }
    };
    let mut engine = loaded.engine;
    engine.set_speculation(args.speculate);
    engine.set_cache_slots(args.cache_slots);
    match GpuPrefill::new() {
        Ok(gpu) => {
            eprintln!(
                "leleka-igpu-worker: GPU prefill on {} for prompts of at least {} tokens (batch {})",
                gpu.adapter_name(),
                args.gpu_min_tokens,
                args.gpu_batch
            );
            engine.set_accelerator(
                Box::new(
                    gpu.with_batch(args.gpu_batch)
                        .with_memory_probe(Box::new(available_memory)),
                ),
                args.gpu_min_tokens,
            );
        }
        Err(e) => eprintln!("leleka-igpu-worker: {e}; serving from the CPU only"),
    }
    let stdin = BufReader::new(io::stdin());
    match serve(
        &mut engine,
        stdin,
        io::stdout(),
        &loaded.stop_tokens,
        args.seed,
    ) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("leleka-igpu-worker: {e}");
            ExitCode::FAILURE
        }
    }
}

/// Memory the OS can hand out without paging (free plus reclaimable cache), in bytes.
fn available_memory() -> Option<u64> {
    let mut system = sysinfo::System::new();
    system.refresh_memory();
    Some(system.available_memory()).filter(|bytes| *bytes > 0)
}
