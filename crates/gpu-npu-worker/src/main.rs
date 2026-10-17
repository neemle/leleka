//! `leleka-gpu-npu-worker --serve --model <gpt-oss.gguf> --openvino-root <dir> [--npu-service <exe>] [--npu-device NPU]
//! [--gpu-min-tokens N] [--gpu-batch N] [--npu-batch N] [--npu-share F] [--split-min-tokens N] [--threads N] [--ctx N]
//! [--no-warm] [--seed N] [--speculate] [--cache-slots N]` (experimental)
//!
//! The CPU worker's decoder and protocol, with long prompts prefilled by the integrated GPU and the NPU together
//! (`leleka_gpu_npu_worker::GpuNpuPrefill`): prompts with at least `--split-min-tokens` tokens to compute give the
//! first `--npu-share` of them to the NPU service process and the rest to the GPU, at the same time; prompts with at
//! least `--gpu-min-tokens` but fewer than `--split-min-tokens` go to the GPU alone; shorter ones and all decoding
//! stay on the CPU. Without a usable GPU this worker serves from the CPU only (`leleka-npu-worker` is the NPU-only
//! worker); without the NPU service it prefills on the GPU alone. If a prefill fails it is redone on the CPU and the
//! accelerators are not used again in that session.

use leleka_cpu_worker::engine::{self, LoadOptions};
use leleka_cpu_worker::serve::serve;
use leleka_gptoss_igpu::GpuPrefill;
use leleka_gptoss_npu::NpuPrefill;
use leleka_gptoss_npu::client::ServiceConfig;
use leleka_gpu_npu_worker::{DEFAULT_NPU_SHARE, DEFAULT_SPLIT_MIN_TOKENS, GpuNpuPrefill};
use std::io::{self, BufReader};
use std::path::PathBuf;
use std::process::ExitCode;

const DEFAULT_CONTEXT: usize = 32_768;
/// Below this many tokens the CPU is as fast or faster than the GPU (see docs/igpu-prefill.md).
const DEFAULT_GPU_MIN_TOKENS: usize = 256;

struct Args {
    model: PathBuf,
    threads: usize,
    context: usize,
    warm: bool,
    seed: u64,
    speculate: bool,
    cache_slots: usize,
    openvino_root: Option<PathBuf>,
    service: Option<PathBuf>,
    device: String,
    gpu_min_tokens: usize,
    gpu_batch: usize,
    npu_batch: usize,
    npu_share: f64,
    split_min_tokens: usize,
}

fn usage() -> &'static str {
    "usage: leleka-gpu-npu-worker --serve --model <gpt-oss.gguf> --openvino-root <dir> [--npu-service <exe>] [--npu-device NPU] [--gpu-min-tokens N] [--gpu-batch N] [--npu-batch N] [--npu-share F] [--split-min-tokens N] [--threads N] [--ctx N] [--no-warm] [--seed N] [--speculate] [--cache-slots N]"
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
    let mut speculate = false;
    let mut cache_slots = 1usize;
    let mut openvino_root = std::env::var_os("LELEKA_OPENVINO_ROOT").map(PathBuf::from);
    let mut service = None;
    let mut device = "NPU".to_owned();
    let mut gpu_min_tokens = DEFAULT_GPU_MIN_TOKENS;
    let mut gpu_batch = leleka_gptoss_igpu::DEFAULT_BATCH;
    let mut npu_batch = leleka_gptoss_npu::DEFAULT_BATCH;
    let mut npu_share = DEFAULT_NPU_SHARE;
    let mut split_min_tokens = DEFAULT_SPLIT_MIN_TOKENS;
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
            "--openvino-root" => {
                openvino_root = Some(PathBuf::from(
                    args.next().ok_or("--openvino-root needs a path")?,
                ));
            }
            "--npu-service" => {
                service = Some(PathBuf::from(
                    args.next().ok_or("--npu-service needs a path")?,
                ));
            }
            "--npu-device" => device = args.next().ok_or("--npu-device needs a name")?,
            "--gpu-min-tokens" => {
                gpu_min_tokens = number("--gpu-min-tokens", args.next())?.max(1) as usize;
            }
            "--gpu-batch" => gpu_batch = number("--gpu-batch", args.next())?.max(1) as usize,
            "--npu-batch" => npu_batch = number("--npu-batch", args.next())?.max(1) as usize,
            "--npu-share" => {
                npu_share = args
                    .next()
                    .and_then(|v| v.parse::<f64>().ok())
                    .filter(|f| (0.0..=1.0).contains(f))
                    .ok_or("--npu-share needs a fraction between 0 and 1")?;
            }
            "--split-min-tokens" => {
                split_min_tokens = number("--split-min-tokens", args.next())? as usize;
            }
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
        speculate,
        cache_slots,
        openvino_root,
        service,
        device,
        gpu_min_tokens,
        gpu_batch,
        npu_batch,
        npu_share,
        split_min_tokens,
    })
}

/// The service executable next to this one, unless the caller named another.
fn default_service() -> PathBuf {
    let name = if cfg!(windows) {
        "leleka-npu-service.exe"
    } else {
        "leleka-npu-service"
    };
    std::env::current_exe()
        .ok()
        .and_then(|exe| exe.parent().map(|dir| dir.join(name)))
        .unwrap_or_else(|| PathBuf::from(name))
}

fn main() -> ExitCode {
    let args = match parse_args() {
        Ok(args) => args,
        Err(message) => {
            eprintln!("leleka-gpu-npu-worker: {message}\n{}", usage());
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
            eprintln!("leleka-gpu-npu-worker: {message}");
            return ExitCode::FAILURE;
        }
    };
    let mut engine = loaded.engine;
    engine.set_speculation(args.speculate);
    engine.set_cache_slots(args.cache_slots);
    let gpu = match GpuPrefill::new() {
        Ok(gpu) => gpu.with_batch(args.gpu_batch),
        Err(e) => {
            eprintln!("leleka-gpu-npu-worker: {e}; serving from the CPU only");
            return run(&mut engine, &loaded.stop_tokens, args.seed);
        }
    };
    let adapter = gpu.adapter_name();
    let npu = match args.openvino_root.clone() {
        None => Err("no --openvino-root (or LELEKA_OPENVINO_ROOT)".to_owned()),
        Some(openvino_root) => NpuPrefill::start(
            &ServiceConfig {
                service: args.service.clone().unwrap_or_else(default_service),
                openvino_root,
                device: args.device.clone(),
                model: args.model.clone(),
                cache_dir: None,
            },
            args.npu_batch,
        ),
    };
    match npu {
        Ok(npu) => {
            eprintln!(
                "leleka-gpu-npu-worker: prompts of at least {} tokens split between the GPU ({adapter}, batch {}) and the NPU ({}, batch {}, share {}); from {} tokens the GPU alone",
                args.split_min_tokens,
                args.gpu_batch,
                npu.device_name(),
                args.npu_batch,
                args.npu_share,
                args.gpu_min_tokens
            );
            engine.set_accelerator(
                Box::new(
                    GpuNpuPrefill::new(gpu, npu)
                        .with_npu_share(args.npu_share)
                        .with_split_min_tokens(args.split_min_tokens)
                        .with_memory_probe(Box::new(available_memory)),
                ),
                args.gpu_min_tokens,
            );
        }
        Err(e) => {
            eprintln!(
                "leleka-gpu-npu-worker: NPU unavailable ({e}); prefilling on the GPU ({adapter}) alone from {} tokens",
                args.gpu_min_tokens
            );
            engine.set_accelerator(
                Box::new(gpu.with_memory_probe(Box::new(available_memory))),
                args.gpu_min_tokens,
            );
        }
    }
    run(&mut engine, &loaded.stop_tokens, args.seed)
}

fn run(engine: &mut engine::GptOssEngine, stop_tokens: &[u32], seed: u64) -> ExitCode {
    match serve(
        engine,
        BufReader::new(io::stdin()),
        io::stdout(),
        stop_tokens,
        seed,
    ) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("leleka-gpu-npu-worker: {e}");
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
