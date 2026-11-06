//! Test double for the six runtime programs, selected by the name it is invoked as (symlinks named
//! `leleka-inference`, `leleka-daemon`, `leleka-cli`, `strata-next`). Used only by the integration tests of
//! `leleka-deploy` (`--features test-fakes`); it speaks just enough of each program's command line and of the
//! HTTP readiness contract to exercise the supervisor and the `up` flow without a GPU or a model.
//!
//! Shared state lives in `PREFIX/fake/` (found from the invocation path `PREFIX/bin/NAME`): `engine.pid`,
//! `loaded`, `calls.log`, and the one-shot switches `crash-engine-once` / `fail-engine`.
use std::{
    fs,
    io::{Read, Write},
    net::{TcpListener, TcpStream},
    path::{Path, PathBuf},
    time::Duration,
};

fn main() {
    let mut args = std::env::args();
    let invoked = args.next().unwrap_or_default();
    let name = Path::new(&invoked)
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("")
        .trim_end_matches(".exe")
        .to_owned();
    let args: Vec<String> = args.collect();
    let bin_dir = Path::new(&invoked)
        .parent()
        .map(Path::to_path_buf)
        .unwrap_or_default();
    let fake = bin_dir
        .parent()
        .map(|p| p.join("fake"))
        .unwrap_or_else(|| PathBuf::from("fake"));
    let _ = fs::create_dir_all(&fake);
    log_call(&fake, &name, &args);
    match name.as_str() {
        "leleka-inference" => engine(&fake, &args),
        "leleka-daemon" => daemon(&args),
        "leleka-cli" => cli(&fake, &args),
        "strata-next" => strata(&fake, &args),
        other => {
            eprintln!("fake runtime invoked as {other:?}");
            std::process::exit(64);
        }
    }
}

fn log_call(fake: &Path, name: &str, args: &[String]) {
    // Tokens never appear on a command line; the log is for call counting.
    if let Ok(mut file) = fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(fake.join("calls.log"))
    {
        let _ = writeln!(file, "{name} {}", args.join(" "));
    }
}

fn flag<'a>(args: &'a [String], name: &str) -> Option<&'a str> {
    args.iter()
        .position(|a| a == name)
        .and_then(|i| args.get(i + 1))
        .map(String::as_str)
}

fn daemon(args: &[String]) {
    let config: serde_json::Value = flag(args, "--config")
        .and_then(|p| fs::read_to_string(p).ok())
        .and_then(|t| serde_json::from_str(&t).ok())
        .unwrap_or_default();
    let listen = config["listen"]
        .as_str()
        .unwrap_or("127.0.0.1:0")
        .to_owned();
    if std::env::var("LELEKA_GATEWAY_TOKEN")
        .unwrap_or_default()
        .len()
        < 32
    {
        eprintln!("fake daemon: LELEKA_GATEWAY_TOKEN missing");
        std::process::exit(2);
    }
    let listener = TcpListener::bind(&listen).unwrap_or_else(|e| {
        eprintln!("fake daemon: cannot bind {listen}: {e}");
        std::process::exit(6);
    });
    for stream in listener.incoming() {
        drop(stream);
    }
}

mod engine_double;
#[allow(unused_imports)]
use engine_double::alive;
#[allow(unused_imports)]
use engine_double::engine;
mod cli_double;
#[allow(unused_imports)]
use cli_double::cli;
#[allow(unused_imports)]
use cli_double::fetch_shards;
mod gateway_double;
#[allow(unused_imports)]
use gateway_double::api;
#[allow(unused_imports)]
use gateway_double::respond;
#[allow(unused_imports)]
use gateway_double::strata;
