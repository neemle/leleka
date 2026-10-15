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
    let (mut dll, mut model, mut shm) = (None, None, None);
    let mut device = "NPU".to_owned();
    while let Some(arg) = args.next() {
        let mut value = |name: &str| args.next().ok_or_else(|| format!("{name} needs a value"));
        match arg.as_str() {
            "--openvino" => dll = Some(PathBuf::from(value("--openvino")?)),
            "--model" => model = Some(PathBuf::from(value("--model")?)),
            "--shm" => shm = Some(PathBuf::from(value("--shm")?)),
            "--device" => device = value("--device")?,
            other => return Err(format!("unknown argument {other}")),
        }
    }
    Ok(Options {
        openvino_dll: dll.ok_or("--openvino is required")?,
        device,
        model: model.ok_or("--model is required")?,
        shm: shm.ok_or("--shm is required")?,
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
    for line in std::io::stdin().lock().lines() {
        let Ok(line) = line else { break };
        let answer = match protocol::parse(&line) {
            Ok(Command::Quit) => break,
            Ok(Command::Ping) => "PONG".to_owned(),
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
