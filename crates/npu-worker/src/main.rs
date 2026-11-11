//! `leleka-npu-worker --serve --model <gpt-oss.gguf> --openvino-root <dir> [--npu-service <exe>] [--npu-device NPU]
//! [--npu-min-tokens N] [--npu-batch N] [--threads N] [--ctx N] [--no-warm] [--seed N] [--speculate] [--cache-slots N]`
//! (experimental)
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
    "usage: leleka-npu-worker --serve --model <gpt-oss.gguf> --openvino-root <dir> [--npu-service <exe>] [--npu-device \
        NPU] [--npu-min-tokens N] [--npu-batch N] [--threads N] [--ctx N] [--no-warm] [--seed N] [--speculate] \
        [--cache-slots N]"
}

/// The options as they are read, before the required ones are checked.
struct Parsed {
    model: Option<PathBuf>,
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
            openvino_root: std::env::var_os("LELEKA_OPENVINO_ROOT").map(PathBuf::from),
            service: None,
            device: "NPU".to_owned(),
            min_tokens: DEFAULT_NPU_MIN_TOKENS,
            batch: DEFAULT_BATCH,
            speculate: false,
            cache_slots: 1,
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
            _ => return self.apply_npu(arg, value),
        }
        Ok(())
    }

    /// The NPU options (`value` is the argument after the option).
    fn apply_npu(&mut self, arg: &str, value: Option<String>) -> Result<(), String> {
        match arg {
            "--npu-device" => self.device = value.ok_or("--npu-device needs a name")?,
            "--npu-min-tokens" => self.min_tokens = number("--npu-min-tokens", value)?.max(1) as usize,
            "--npu-batch" => self.batch = number("--npu-batch", value)?.max(1) as usize,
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
            openvino_root: self.openvino_root,
            service: self.service,
            device: self.device,
            min_tokens: self.min_tokens,
            batch: self.batch,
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
    let options = LoadOptions {
        model: &args.model,
        threads: args.threads,
        context: args.context,
        warm: args.warm,
    };
    match engine::load(&options) {
        Ok(loaded) => serve_stdin(&args, loaded),
        Err(message) => {
            eprintln!("leleka-npu-worker: {message}");
            ExitCode::FAILURE
        }
    }
}

/// Start the NPU service for long prefills; the worker serves from the CPU only when it cannot.
fn attach_npu(engine: &mut engine::GptOssEngine, args: &Args) {
    let Some(openvino_root) = args.openvino_root.clone() else {
        eprintln!("leleka-npu-worker: no --openvino-root (or LELEKA_OPENVINO_ROOT); serving from the CPU only");
        return;
    };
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

/// Serve the control plane's requests on standard input and output until it quits.
fn serve_stdin(args: &Args, loaded: engine::Loaded) -> ExitCode {
    let mut engine = loaded.engine;
    engine.set_speculation(args.speculate);
    engine.set_cache_slots(args.cache_slots);
    attach_npu(&mut engine, args);
    let stdin = BufReader::new(io::stdin());
    match serve(&mut engine, stdin, io::stdout(), &loaded.stop_tokens, args.seed) {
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
