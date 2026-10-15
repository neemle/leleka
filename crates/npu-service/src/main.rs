//! `leleka-npu-service --openvino <openvino_c.dll> --model <gpt-oss.gguf> --shm <region file> [--device NPU]`
//!
//! Started by a client that already created the shared region file. Writes `READY <device>` to standard output
//! and then answers one protocol line per request (see `protocol`). Logs go to standard error.

use leleka_npu_service::engine::{Engine, Options};
use leleka_npu_service::protocol::{self, Command};
use std::io::{BufRead, Write};
use std::path::PathBuf;
use std::process::ExitCode;

fn parse_args() -> Result<Options, String> {
    let mut args = std::env::args().skip(1);
    let (mut dll, mut model, mut shm, mut cache_dir) = (None, None, None, None);
    let mut device = "NPU".to_owned();
    while let Some(arg) = args.next() {
        let mut value = |name: &str| args.next().ok_or_else(|| format!("{name} needs a value"));
        match arg.as_str() {
            "--openvino" => dll = Some(PathBuf::from(value("--openvino")?)),
            "--model" => model = Some(PathBuf::from(value("--model")?)),
            "--shm" => shm = Some(PathBuf::from(value("--shm")?)),
            "--cache-dir" => cache_dir = Some(PathBuf::from(value("--cache-dir")?)),
            "--device" => device = value("--device")?,
            other => return Err(format!("unknown argument {other}")),
        }
    }
    Ok(Options {
        openvino_dll: dll.ok_or("--openvino is required")?,
        device,
        model: model.ok_or("--model is required")?,
        shm: shm.ok_or("--shm is required")?,
        cache_dir,
    })
}

fn main() -> ExitCode {
    let options = match parse_args() {
        Ok(o) => o,
        Err(m) => {
            eprintln!(
                "leleka-npu-service: {m}\nusage: leleka-npu-service --openvino <openvino_c.dll> --model <gguf> --shm <file> [--device NPU]"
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
    let reply = |out: &mut std::io::Stdout, line: &str| {
        out.write_all(line.as_bytes())
            .and_then(|()| out.write_all(b"\n"))
            .and_then(|()| out.flush())
    };
    if reply(&mut out, &protocol::ready_line(engine.device_name())).is_err() {
        return ExitCode::FAILURE;
    }
    let stdin = std::io::stdin();
    let mut lines = stdin.lock().lines();
    while let Some(Ok(line)) = lines.next() {
        let answer = match protocol::parse(&line) {
            Ok(Command::Quit) => break,
            Ok(Command::Ping) => "PONG".to_owned(),
            Ok(Command::Batch(count)) => {
                // read all the products first so each one's successor is known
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
                let results = match &bad {
                    Some(m) => vec![Err(m.clone()); count],
                    None => engine.run_batch(&products),
                };
                let mut broken = false;
                for result in results {
                    let line = match result {
                        Ok(done) => protocol::ok_line(done),
                        Err(m) => protocol::err_line(&m),
                    };
                    broken |= reply(&mut out, &line).is_err();
                }
                if broken {
                    break;
                }
                continue;
            }
            Ok(Command::Product(p)) => match engine.run(&p) {
                Ok(done) => protocol::ok_line(done),
                Err(m) => protocol::err_line(&m),
            },
            Err(m) => protocol::err_line(&m),
        };
        if reply(&mut out, &answer).is_err() {
            break;
        }
    }
    if std::env::var_os("LELEKA_NPU_PROFILE").is_some() {
        eprintln!("leleka-npu-service: {}", engine.profile_report());
    }
    ExitCode::SUCCESS
}
