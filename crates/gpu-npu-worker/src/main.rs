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
    "usage: leleka-gpu-npu-worker --serve --model <gpt-oss.gguf> --openvino-root <dir> \
     [--npu-service <exe>] [--npu-device NPU] [--gpu-min-tokens N] [--gpu-batch N] [--npu-batch \
     N] [--npu-share F] [--split-min-tokens N] [--threads N] [--ctx N] [--no-warm] [--seed N] \
     [--speculate] [--cache-slots N]"
}

/// The options as they are read, before the required ones are checked.
struct Parsed {
    model: Option<PathBuf>,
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
    serving: bool,
}

fn number(name: &str, value: Option<String>) -> Result<u64, String> {
    value
        .and_then(|v| v.parse::<u64>().ok())
        .ok_or_else(|| format!("{name} needs a number"))
}

/// The path after an option.
fn path_after(name: &str, args: &mut impl Iterator<Item = String>) -> Result<PathBuf, String> {
    args.next()
        .map(PathBuf::from)
        .ok_or_else(|| format!("{name} needs a path"))
}

impl Parsed {
    fn new() -> Self {
        Self {
            model: None,
            threads: std::thread::available_parallelism().map_or(1, |n| n.get()),
            context: DEFAULT_CONTEXT,
            warm: true,
            seed: std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map_or(0x5EED, |d| d.as_nanos() as u64),
            speculate: false,
            cache_slots: 1,
            openvino_root: std::env::var_os("LELEKA_OPENVINO_ROOT").map(PathBuf::from),
            service: None,
            device: "NPU".to_owned(),
            gpu_min_tokens: DEFAULT_GPU_MIN_TOKENS,
            gpu_batch: leleka_gptoss_igpu::DEFAULT_BATCH,
            npu_batch: leleka_gptoss_npu::DEFAULT_BATCH,
            npu_share: DEFAULT_NPU_SHARE,
            split_min_tokens: DEFAULT_SPLIT_MIN_TOKENS,
            serving: false,
        }
    }

    /// Take one argument, and the values that follow it from `rest`.
    fn apply(&mut self, arg: &str, rest: &mut impl Iterator<Item = String>) -> Result<(), String> {
        match arg {
            "--serve" => self.serving = true,
            "--no-warm" => self.warm = false,
            "--speculate" => self.speculate = true,
            "--model" => self.model = Some(path_after("--model", rest)?),
            "--openvino-root" => self.openvino_root = Some(path_after("--openvino-root", rest)?),
            "--npu-service" => self.service = Some(path_after("--npu-service", rest)?),
            _ => return self.apply_number(arg, rest.next()),
        }
        Ok(())
    }

    /// The options that take a number (`value` is the argument after the option).
    fn apply_number(&mut self, arg: &str, value: Option<String>) -> Result<(), String> {
        match arg {
            "--threads" => self.threads = number("--threads", value)?.max(1) as usize,
            "--ctx" => self.context = number("--ctx", value)?.max(16) as usize,
            "--cache-slots" => self.cache_slots = number("--cache-slots", value)?.clamp(1, 64) as usize,
            "--seed" => self.seed = number("--seed", value)?,
            _ => return self.apply_accelerator(arg, value),
        }
        Ok(())
    }

    /// The GPU and NPU options (`value` is the argument after the option).
    fn apply_accelerator(&mut self, arg: &str, value: Option<String>) -> Result<(), String> {
        match arg {
            "--npu-device" => self.device = value.ok_or("--npu-device needs a name")?,
            "--gpu-min-tokens" => self.gpu_min_tokens = number("--gpu-min-tokens", value)?.max(1) as usize,
            "--gpu-batch" => self.gpu_batch = number("--gpu-batch", value)?.max(1) as usize,
            "--npu-batch" => self.npu_batch = number("--npu-batch", value)?.max(1) as usize,
            _ => return self.apply_split(arg, value),
        }
        Ok(())
    }

    /// The split options (`value` is the argument after the option).
    fn apply_split(&mut self, arg: &str, value: Option<String>) -> Result<(), String> {
        match arg {
            "--npu-share" => {
                self.npu_share = value
                    .and_then(|v| v.parse::<f64>().ok())
                    .filter(|f| (0.0..=1.0).contains(f))
                    .ok_or("--npu-share needs a fraction between 0 and 1")?;
            }
            "--split-min-tokens" => self.split_min_tokens = number("--split-min-tokens", value)? as usize,
            other => return Err(format!("unknown argument {other}")),
        }
        Ok(())
    }

    fn finish(self) -> Result<Args, String> {
        if !self.serving {
            return Err("only --serve mode exists".into());
        }
        Ok(Args {
            model: self.model.ok_or("--model is required")?,
            threads: self.threads,
            context: self.context,
            warm: self.warm,
            seed: self.seed,
            speculate: self.speculate,
            cache_slots: self.cache_slots,
            openvino_root: self.openvino_root,
            service: self.service,
            device: self.device,
            gpu_min_tokens: self.gpu_min_tokens,
            gpu_batch: self.gpu_batch,
            npu_batch: self.npu_batch,
            npu_share: self.npu_share,
            split_min_tokens: self.split_min_tokens,
        })
    }
}

fn parse_args() -> Result<Args, String> {
    let mut args = std::env::args().skip(1);
    let mut parsed = Parsed::new();
    while let Some(arg) = args.next() {
        parsed.apply(&arg, &mut args)?;
    }
    parsed.finish()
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
    let options = LoadOptions {
        model: &args.model,
        threads: args.threads,
        context: args.context,
        warm: args.warm,
    };
    match engine::load(&options) {
        Ok(loaded) => serve_with_accelerators(&args, loaded),
        Err(message) => {
            eprintln!("leleka-gpu-npu-worker: {message}");
            ExitCode::FAILURE
        }
    }
}

/// Install the GPU, or the GPU and NPU split, as the prefill accelerator and serve.
fn serve_with_accelerators(args: &Args, loaded: engine::Loaded) -> ExitCode {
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
    install_accelerator(&mut engine, gpu, args);
    run(&mut engine, &loaded.stop_tokens, args.seed)
}

/// Start the NPU service; with it the prefill is split between the GPU and the NPU, without it the GPU works alone.
fn install_accelerator(engine: &mut engine::GptOssEngine, gpu: GpuPrefill, args: &Args) {
    let adapter = gpu.adapter_name();
    match start_npu(args) {
        Ok(npu) => {
            announce_split(args, &adapter, npu.device_name());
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
                concat!(
                    "leleka-gpu-npu-worker: NPU unavailable ({}); ",
                    "prefilling on the GPU ({}) alone from {} tokens"
                ),
                e, adapter, args.gpu_min_tokens
            );
            engine.set_accelerator(
                Box::new(gpu.with_memory_probe(Box::new(available_memory))),
                args.gpu_min_tokens,
            );
        }
    }
}

/// Say on standard error how prompts are split between the GPU and the NPU.
fn announce_split(args: &Args, adapter: &str, npu_device: &str) {
    eprintln!(
        concat!(
            "leleka-gpu-npu-worker: prompts of at least {} tokens split between the GPU ({}, batch {}) ",
            "and the NPU ({}, batch {}, share {}); from {} tokens the GPU alone"
        ),
        args.split_min_tokens, adapter, args.gpu_batch, npu_device, args.npu_batch, args.npu_share, args.gpu_min_tokens
    );
}

/// The NPU prefill, or why there is none.
fn start_npu(args: &Args) -> Result<NpuPrefill, String> {
    let Some(openvino_root) = args.openvino_root.clone() else {
        return Err("no --openvino-root (or LELEKA_OPENVINO_ROOT)".to_owned());
    };
    let config = ServiceConfig {
        service: args.service.clone().unwrap_or_else(default_service),
        openvino_root,
        device: args.device.clone(),
        model: args.model.clone(),
        cache_dir: None,
    };
    NpuPrefill::start(&config, args.npu_batch)
}

fn run(engine: &mut engine::GptOssEngine, stop_tokens: &[u32], seed: u64) -> ExitCode {
    match serve(engine, BufReader::new(io::stdin()), io::stdout(), stop_tokens, seed) {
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
