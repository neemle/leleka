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
    "usage: leleka-igpu-worker --serve --model <gpt-oss.gguf> [--threads N] [--ctx N] [--no-warm] [--seed N] \
        [--gpu-min-tokens N] [--gpu-batch N] [--speculate] [--cache-slots N]"
}

/// The options as they are read, before the required ones are checked.
struct Parsed {
    model: Option<PathBuf>,
    threads: usize,
    context: usize,
    warm: bool,
    seed: u64,
    gpu_min_tokens: usize,
    gpu_batch: usize,
    speculate: bool,
    cache_slots: usize,
    serving: bool,
}

fn number(name: &str, value: Option<String>) -> Result<u64, String> {
    value
        .and_then(|v| v.parse::<u64>().ok())
        .ok_or_else(|| format!("{name} needs a number"))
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
            gpu_min_tokens: DEFAULT_GPU_MIN_TOKENS,
            gpu_batch: leleka_gptoss_igpu::DEFAULT_BATCH,
            speculate: false,
            cache_slots: 1,
            serving: false,
        }
    }

    /// Take one argument, and the values that follow it from `rest`.
    fn apply(&mut self, arg: &str, rest: &mut impl Iterator<Item = String>) -> Result<(), String> {
        match arg {
            "--serve" => self.serving = true,
            "--model" => self.model = Some(PathBuf::from(rest.next().ok_or("--model needs a path")?)),
            "--no-warm" => self.warm = false,
            "--speculate" => self.speculate = true,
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
            _ => return self.apply_gpu(arg, value),
        }
        Ok(())
    }

    /// The GPU options (`value` is the argument after the option).
    fn apply_gpu(&mut self, arg: &str, value: Option<String>) -> Result<(), String> {
        match arg {
            "--gpu-min-tokens" => self.gpu_min_tokens = number("--gpu-min-tokens", value)?.max(1) as usize,
            "--gpu-batch" => self.gpu_batch = number("--gpu-batch", value)?.max(1) as usize,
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
            gpu_min_tokens: self.gpu_min_tokens,
            gpu_batch: self.gpu_batch,
            speculate: self.speculate,
            cache_slots: self.cache_slots,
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

fn main() -> ExitCode {
    let args = match parse_args() {
        Ok(args) => args,
        Err(message) => {
            eprintln!("leleka-igpu-worker: {message}\n{}", usage());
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
        Ok(loaded) => serve_stdin(&args, loaded),
        Err(message) => {
            eprintln!("leleka-igpu-worker: {message}");
            ExitCode::FAILURE
        }
    }
}

/// Open the GPU for long prefills; the worker serves from the CPU only when there is none.
fn attach_gpu(engine: &mut engine::GptOssEngine, args: &Args) {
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
}

/// Serve the control plane's requests on standard input and output until it quits.
fn serve_stdin(args: &Args, loaded: engine::Loaded) -> ExitCode {
    let mut engine = loaded.engine;
    engine.set_speculation(args.speculate);
    engine.set_cache_slots(args.cache_slots);
    attach_gpu(&mut engine, args);
    let stdin = BufReader::new(io::stdin());
    match serve(&mut engine, stdin, io::stdout(), &loaded.stop_tokens, args.seed) {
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
