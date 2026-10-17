//! `leleka-npu-worker --serve --model <gpt-oss.gguf> --openvino-root <dir> [--npu-service <exe>] [--npu-device NPU]
//! [--npu-min-tokens N] [--npu-batch N] [--threads N] [--ctx N] [--no-warm] [--seed N] [--speculate] [--cache-slots N]` (experimental)
//!
//! The CPU worker's decoder and protocol with one addition: prompts that need at least `--npu-min-tokens`
//! tokens computed have their matrix products run by the NPU service process (`leleka-npu-service`, which
//! loads OpenVINO and reads the model itself; this worker loads no OpenVINO code); everything else, and all
//! decoding, stays on the CPU. If the service cannot start the worker says so on standard error and serves from
//! the CPU only; if an NPU prefill fails it is redone on the CPU and the NPU is not used again in that session.

use leleka_cpu_worker::engine::{self, LoadOptions};
use leleka_cpu_worker::serve::serve;
use leleka_gptoss_npu::client::ServiceConfig;
use leleka_gptoss_npu::{DEFAULT_BATCH, NpuPrefill};
use std::io::{self, BufReader};
use std::path::PathBuf;
use std::process::ExitCode;

const DEFAULT_CONTEXT: usize = 32_768;
/// Below this many tokens the CPU is as fast or faster (see docs/npu-service.md).
const DEFAULT_NPU_MIN_TOKENS: usize = 1024;

struct Args {
    model: PathBuf,
    threads: usize,
    context: usize,
    warm: bool,
    seed: u64,
    openvino_root: Option<PathBuf>,
    service: Option<PathBuf>,
    device: String,
    min_tokens: usize,
    batch: usize,
    speculate: bool,
    cache_slots: usize,
}

fn usage() -> &'static str {
    "usage: leleka-npu-worker --serve --model <gpt-oss.gguf> --openvino-root <dir> [--npu-service <exe>] [--npu-device NPU] [--npu-min-tokens N] [--npu-batch N] [--threads N] [--ctx N] [--no-warm] [--seed N] [--speculate] [--cache-slots N]"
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
    let mut openvino_root = std::env::var_os("LELEKA_OPENVINO_ROOT").map(PathBuf::from);
    let mut service = None;
    let mut device = "NPU".to_owned();
    let mut min_tokens = DEFAULT_NPU_MIN_TOKENS;
    let mut batch = DEFAULT_BATCH;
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
            "--npu-min-tokens" => {
                min_tokens = number("--npu-min-tokens", args.next())?.max(1) as usize;
            }
            "--npu-batch" => batch = number("--npu-batch", args.next())?.max(1) as usize,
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
        openvino_root,
        service,
        device,
        min_tokens,
        batch,
        speculate,
        cache_slots,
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
            eprintln!("leleka-npu-worker: {message}\n{}", usage());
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
            eprintln!("leleka-npu-worker: {message}");
            return ExitCode::FAILURE;
        }
    };
    let mut engine = loaded.engine;
    engine.set_speculation(args.speculate);
    engine.set_cache_slots(args.cache_slots);
    match args.openvino_root.clone() {
        None => eprintln!(
            "leleka-npu-worker: no --openvino-root (or LELEKA_OPENVINO_ROOT); serving from the CPU only"
        ),
        Some(openvino_root) => {
            let config = ServiceConfig {
                service: args.service.clone().unwrap_or_else(default_service),
                openvino_root,
                device: args.device.clone(),
                model: args.model.clone(),
                cache_dir: None,
            };
            match NpuPrefill::start(&config, args.batch) {
                Ok(npu) => {
                    eprintln!(
                        "leleka-npu-worker: NPU prefill on {} for prompts of at least {} tokens (batch {})",
                        npu.device_name(),
                        args.min_tokens,
                        args.batch
                    );
                    engine.set_accelerator(
                        Box::new(npu.with_memory_probe(Box::new(available_memory))),
                        args.min_tokens,
                    );
                }
                Err(e) => eprintln!("leleka-npu-worker: {e}; serving from the CPU only"),
            }
        }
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
            eprintln!("leleka-npu-worker: {e}");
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
