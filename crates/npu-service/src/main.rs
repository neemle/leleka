//! `leleka-npu-service --openvino <openvino_c.dll> --model <gpt-oss.gguf> --shm <region file> [--device NPU]`
//!
//! Started by a client that already created the shared region file. Writes `READY <device>` to standard output
//! and then answers one protocol line per request (see `protocol`). Logs go to standard error.

use leleka_npu_service::engine::{Done, Engine, Options, Product};
use leleka_npu_service::protocol::{self, Command};
use std::io::{BufRead, Write};
use std::path::PathBuf;
use std::process::ExitCode;

/// The options as they are read, before the required ones are checked.
struct Parsed {
    dll: Option<PathBuf>,
    model: Option<PathBuf>,
    shm: Option<PathBuf>,
    cache_dir: Option<PathBuf>,
    device: String,
}

/// The value after an option.
fn value(name: &str, args: &mut impl Iterator<Item = String>) -> Result<String, String> {
    args.next().ok_or_else(|| format!("{name} needs a value"))
}

impl Parsed {
    /// Take one argument and the value that follows it.
    fn apply(&mut self, arg: &str, args: &mut impl Iterator<Item = String>) -> Result<(), String> {
        match arg {
            "--openvino" => self.dll = Some(PathBuf::from(value("--openvino", args)?)),
            "--model" => self.model = Some(PathBuf::from(value("--model", args)?)),
            "--shm" => self.shm = Some(PathBuf::from(value("--shm", args)?)),
            "--cache-dir" => self.cache_dir = Some(PathBuf::from(value("--cache-dir", args)?)),
            other => return self.apply_device(other, args),
        }
        Ok(())
    }

    fn apply_device(&mut self, arg: &str, args: &mut impl Iterator<Item = String>) -> Result<(), String> {
        match arg {
            "--device" => self.device = value("--device", args)?,
            other => return Err(format!("unknown argument {other}")),
        }
        Ok(())
    }
}

fn parse_args() -> Result<Options, String> {
    let mut args = std::env::args().skip(1);
    let mut parsed = Parsed {
        dll: None,
        model: None,
        shm: None,
        cache_dir: None,
        device: "NPU".to_owned(),
    };
    while let Some(arg) = args.next() {
        parsed.apply(&arg, &mut args)?;
    }
    Ok(Options {
        openvino_dll: parsed.dll.ok_or("--openvino is required")?,
        device: parsed.device,
        model: parsed.model.ok_or("--model is required")?,
        shm: parsed.shm.ok_or("--shm is required")?,
        cache_dir: parsed.cache_dir,
    })
}

fn reply(out: &mut std::io::Stdout, line: &str) -> std::io::Result<()> {
    out.write_all(line.as_bytes())
        .and_then(|()| out.write_all(b"\n"))
        .and_then(|()| out.flush())
}

/// The reply line for one finished product.
fn answer_line(result: Result<Done, String>) -> String {
    match result {
        Ok(done) => protocol::ok_line(done),
        Err(m) => protocol::err_line(&m),
    }
}

/// The next `count` lines as products; reads them all so each one's successor is known. Any line that is not a
/// product (or the end of the input) leaves an error text, the last one wins.
fn read_batch(
    lines: &mut impl Iterator<Item = std::io::Result<String>>,
    count: usize,
) -> (Vec<Product>, Option<String>) {
    let mut products = Vec::with_capacity(count);
    let mut bad = None;
    for _ in 0..count {
        let Some(Ok(next)) = lines.next() else {
            bad = Some("the input ended inside a batch".to_owned());
            break;
        };
        match protocol::parse(&next) {
            Ok(Command::Product(p)) => products.push(p),
            _ => bad = Some(format!("not a product inside a batch: {next}")),
        }
    }
    (products, bad)
}

/// Run a batch and reply to each product; true when a reply could not be written.
fn serve_batch(
    engine: &mut Engine,
    lines: &mut impl Iterator<Item = std::io::Result<String>>,
    count: usize,
    out: &mut std::io::Stdout,
) -> bool {
    let (products, bad) = read_batch(lines, count);
    let results = match &bad {
        Some(m) => vec![Err(m.clone()); count],
        None => engine.run_batch(&products),
    };
    let mut broken = false;
    for result in results {
        broken |= reply(out, &answer_line(result)).is_err();
    }
    broken
}

/// Answer one protocol line per request until `QUIT`, the end of the input or a failed reply.
fn serve_commands(engine: &mut Engine, out: &mut std::io::Stdout) {
    let stdin = std::io::stdin();
    let mut lines = stdin.lock().lines();
    while let Some(Ok(line)) = lines.next() {
        let answer = match protocol::parse(&line) {
            Ok(Command::Quit) => break,
            Ok(Command::Ping) => "PONG".to_owned(),
            Ok(Command::Batch(count)) => {
                if serve_batch(engine, &mut lines, count, out) {
                    break;
                }
                continue;
            }
            Ok(Command::Product(p)) => answer_line(engine.run(&p)),
            Err(m) => protocol::err_line(&m),
        };
        if reply(out, &answer).is_err() {
            break;
        }
    }
}

fn main() -> ExitCode {
    let options = match parse_args() {
        Ok(o) => o,
        Err(m) => {
            eprintln!(
                concat!(
                    "leleka-npu-service: {}\nusage: leleka-npu-service --openvino <openvino_c.dll> ",
                    "--model <gguf> --shm <file> [--device NPU]"
                ),
                m
            );
            return ExitCode::from(2);
        }
    };
    let mut engine = match Engine::new(&options) {
        Ok(e) => e,
        Err(m) => {
            eprintln!("leleka-npu-service: {m}");
            return ExitCode::FAILURE;
        }
    };
    let mut out = std::io::stdout();
    if reply(&mut out, &protocol::ready_line(engine.device_name())).is_err() {
        return ExitCode::FAILURE;
    }
    serve_commands(&mut engine, &mut out);
    if std::env::var_os("LELEKA_NPU_PROFILE").is_some() {
        eprintln!("leleka-npu-service: {}", engine.profile_report());
    }
    ExitCode::SUCCESS
}
