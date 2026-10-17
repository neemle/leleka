//! `leleka-cpu-worker --serve --model <gpt-oss.gguf> [--threads N] [--ctx N] [--no-warm] [--seed N] [--speculate] [--cache-slots N]`
//!
//! Started by the control plane, which writes requests to its standard input and reads protocol lines
//! from its standard output (see `protocol`). Logs go to standard error.

use leleka_cpu_worker::engine::{self, LoadOptions};
use leleka_cpu_worker::serve::serve;
use std::io::{self, BufReader};
use std::path::PathBuf;
use std::process::ExitCode;

const DEFAULT_CONTEXT: usize = 32_768;

struct Args {
    model: PathBuf,
    threads: usize,
    context: usize,
    warm: bool,
    seed: u64,
    speculate: bool,
    cache_slots: usize,
}

fn usage() -> &'static str {
    "usage: leleka-cpu-worker --serve --model <gpt-oss.gguf> [--threads N] [--ctx N] [--no-warm] [--seed N] [--speculate] [--cache-slots N]"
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
    })
}

fn main() -> ExitCode {
    let args = match parse_args() {
        Ok(args) => args,
        Err(message) => {
            eprintln!("leleka-cpu-worker: {message}\n{}", usage());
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
            eprintln!("leleka-cpu-worker: {message}");
            return ExitCode::FAILURE;
        }
    };
    let mut engine = loaded.engine;
    engine.set_speculation(args.speculate);
    engine.set_cache_slots(args.cache_slots);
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
            eprintln!("leleka-cpu-worker: {e}");
            ExitCode::FAILURE
        }
    }
}
