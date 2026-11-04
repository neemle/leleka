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

fn alive(address: &str) -> bool {
    address
        .parse()
        .is_ok_and(|a| TcpStream::connect_timeout(&a, Duration::from_secs(2)).is_ok())
}

fn engine(fake: &Path, args: &[String]) {
    if args.iter().any(|a| a == "--verify-only") {
        // `--verify-only`: the load-time source verification, no listener, no model.
        if fake.join("fail-verify").exists() {
            eprintln!("fake engine: a file does not match its pinned digest");
            std::process::exit(1);
        }
        eprintln!("leleka-load-time phase=all_sources_verified seconds=0.01 total=0.01");
        return;
    }
    if fake.join("fail-engine").exists() {
        eprintln!("fake engine: failing on request");
        std::process::exit(7);
    }
    let token = std::env::var("LELEKA_RUNTIME_TOKEN").unwrap_or_default();
    if token.len() < 32 {
        eprintln!("fake engine: LELEKA_RUNTIME_TOKEN missing");
        std::process::exit(2);
    }
    if std::env::var_os("HF_TOKEN").is_some() {
        eprintln!("fake engine: HF_TOKEN leaked into the engine environment");
        std::process::exit(3);
    }
    // `fail-engine-budget` holds a `--gpu-budget` value (bytes) the engine refuses to start with: a new setting that
    // does not come up, while the previous one does.
    if let (Ok(refused), Some(budget)) = (
        fs::read_to_string(fake.join("fail-engine-budget")),
        flag(args, "--gpu-budget"),
    ) && refused.trim() == budget
    {
        eprintln!("fake engine: refusing a budget of {budget} bytes");
        std::process::exit(9);
    }
    let listen = flag(args, "--listen").unwrap_or("127.0.0.1:0").to_owned();
    if let Some(fd) = flag(args, "--kar-archive-fd") {
        // The shim must have moved the descriptor to >= 3 and the engine must find a sealed, unlinked memfd.
        let number: u32 = fd.parse().unwrap_or(0);
        let path = format!("/proc/self/fd/{number}");
        let meta = fs::metadata(&path);
        let ok = number >= 3 && meta.as_ref().is_ok_and(|m| m.is_file());
        if !ok {
            eprintln!("fake engine: descriptor {fd} is not an inherited regular file");
            std::process::exit(4);
        }
        eprintln!(
            "fake engine: kar fd {number} bytes {}",
            meta.map(|m| m.len()).unwrap_or(0)
        );
    } else if let Some(file) = flag(args, "--kar-archive-file") {
        if !Path::new(file).is_file() {
            eprintln!("fake engine: archive file {file} missing");
            std::process::exit(4);
        }
    } else {
        eprintln!("fake engine: no archive argument");
        std::process::exit(5);
    }
    let listener = TcpListener::bind(&listen).unwrap_or_else(|e| {
        eprintln!("fake engine: cannot bind {listen}: {e}");
        std::process::exit(6);
    });
    let _ = fs::remove_file(fake.join("loaded"));
    let _ = fs::write(fake.join("engine.pid"), std::process::id().to_string());
    eprintln!(
        "fake engine: listening on {listen} pid {}",
        std::process::id()
    );
    if fake.join("fail-load").exists() {
        // The real engine reports a failed load on its own stderr and stays up.
        eprintln!("leleka-load phase=OriginalStack class=BackendUnavailable");
    }
    if fake.join("crash-engine-once").exists() {
        let _ = fs::remove_file(fake.join("crash-engine-once"));
        std::thread::spawn(|| {
            std::thread::sleep(Duration::from_millis(1500));
            eprintln!("fake engine: crashing on request");
            std::process::exit(9);
        });
    }
    for stream in listener.incoming() {
        drop(stream);
    }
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

fn cli(fake: &Path, args: &[String]) {
    let config: serde_json::Value = flag(args, "--config")
        .and_then(|p| fs::read_to_string(p).ok())
        .and_then(|t| serde_json::from_str(&t).ok())
        .unwrap_or_default();
    let engine_address = config["runtimes"][0]["address"]
        .as_str()
        .unwrap_or("")
        .to_owned();
    let id = config["runtimes"][0]["id"]
        .as_str()
        .unwrap_or("")
        .to_owned();
    let rest: Vec<&str> = args.iter().skip(2).map(String::as_str).collect();
    match rest.as_slice() {
        ["status"] => {
            let connected = alive(&engine_address);
            let ready = connected && fake.join("loaded").exists();
            println!(
                "{}",
                serde_json::json!({"schema_version":1,"runtimes":[{"id":id,"connected":connected,"epoch":"e","loaded_handle":null,"model_ready":ready,"configuration_action_required":false}]})
            );
        }
        ["load-mtp", model, profile] => {
            if *model != id || *profile != "qwen4exp-kar-ple-mtp-v1" || !alive(&engine_address) {
                eprintln!("Error: \"runtime_not_connected\"");
                std::process::exit(1);
            }
            // Like the real CLI: the operation id and epoch are printed before the command is sent.
            println!("{{\"operation_id\":\"op-1\",\"epoch\":\"e\",\"model\":\"{id}\"}}");
            // Loading takes a moment in the real engine.
            std::thread::sleep(Duration::from_millis(700));
            if !fake.join("fail-load").exists() {
                let _ = fs::write(fake.join("loaded"), "1");
            }
            println!("{{\"state\":1}}");
        }
        ["operation", model, "op-1", "e"] if *model == id => {
            let state = if fake.join("fail-load").exists() {
                3
            } else if fake.join("loaded").exists() {
                2
            } else {
                1
            };
            println!(
                "{{
  \"state\": {state}
}}"
            );
        }
        _ => {
            eprintln!("fake cli: unsupported {rest:?}");
            std::process::exit(2);
        }
    }
}

fn strata(fake: &Path, args: &[String]) {
    let args: Vec<&str> = args.iter().map(String::as_str).collect();
    match args.as_slice() {
        ["api-key", "init", "--file", file] => {
            if !Path::new(file).exists() {
                let key = "fake-api-key-0123456789abcdef0123456789abcdef";
                let mut options = fs::OpenOptions::new();
                options.create_new(true).write(true);
                #[cfg(unix)]
                {
                    use std::os::unix::fs::OpenOptionsExt;
                    options.mode(0o600);
                }
                let _ = options
                    .open(file)
                    .and_then(|mut f| f.write_all(key.as_bytes()));
            }
            println!("{{\"created\":false}}");
        }
        ["model", "fetch", _, "--output", dir] => {
            fetch_shards(dir);
            println!("fetched");
        }
        ["model", "verify", _, "--output", _] => println!("verified"),
        [
            "model",
            "ensure-sharded-streamed",
            _,
            "--source-dir",
            source_dir,
            "--output",
            kar,
            "--levels",
            "2",
        ] => {
            // Like the real tool: fetch and verify the shards first.
            fetch_shards(source_dir);
            if !Path::new(kar).exists() {
                fs::File::create(kar)
                    .and_then(|f| f.set_len(55_295_529_472))
                    .expect("sparse archive");
                fs::write(format!("{kar}.provenance.json"), "{}").expect("provenance");
            }
            println!("created and verified experimental streamed KAR-2: {kar}");
        }
        ["model", "extract-tokenizer", _, "--output", dir] => {
            fs::create_dir_all(Path::new(dir).join("tokenizer")).expect("tokenizer dir");
            fs::write(Path::new(dir).join("tokenizer/tokenizer.json"), "{}")
                .expect("tokenizer file");
        }
        ["serve", "--config", config] => api(fake, config),
        other => {
            eprintln!("fake strata-next: unsupported {other:?}");
            std::process::exit(2);
        }
    }
}

fn fetch_shards(dir: &str) {
    fs::create_dir_all(dir).expect("model dir");
    for (name, size) in [
        (
            "Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf",
            54_817_524_224u64,
        ),
        (
            "Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00002-of-00002.gguf",
            28_800_138_432u64,
        ),
    ] {
        let path = Path::new(dir).join(name);
        if !path.exists() {
            fs::File::create(&path)
                .and_then(|f| f.set_len(size))
                .expect("sparse shard");
        }
    }
}

fn api(fake: &Path, config: &str) {
    let config: serde_json::Value = fs::read_to_string(config)
        .ok()
        .and_then(|t| serde_json::from_str(&t).ok())
        .unwrap_or_default();
    let bind = config["bind"].as_str().unwrap_or("127.0.0.1:0").to_owned();
    let engine_address = config["runtime"]["address"]
        .as_str()
        .unwrap_or("")
        .to_owned();
    let key = config["api_key_file"]
        .as_str()
        .and_then(|p| fs::read_to_string(p).ok())
        .unwrap_or_default()
        .trim()
        .to_owned();
    if std::env::var("LELEKA_RUNTIME_TOKEN")
        .unwrap_or_default()
        .len()
        < 32
    {
        eprintln!("fake api: LELEKA_RUNTIME_TOKEN missing");
        std::process::exit(2);
    }
    let listener = TcpListener::bind(&bind).unwrap_or_else(|e| {
        eprintln!("fake api: cannot bind {bind}: {e}");
        std::process::exit(6);
    });
    for stream in listener.incoming().flatten() {
        let (fake, engine_address, key) = (fake.to_path_buf(), engine_address.clone(), key.clone());
        std::thread::spawn(move || respond(stream, &fake, &engine_address, &key));
    }
}

fn respond(mut stream: TcpStream, fake: &Path, engine_address: &str, key: &str) {
    // The head and the body of a POST may arrive in separate segments: read until Content-Length bytes of body are in.
    let _ = stream.set_read_timeout(Some(Duration::from_secs(2)));
    let mut raw: Vec<u8> = Vec::new();
    let mut buffer = [0u8; 4096];
    loop {
        let count = stream.read(&mut buffer).unwrap_or(0);
        raw.extend_from_slice(&buffer[..count]);
        let text = String::from_utf8_lossy(&raw).into_owned();
        let complete = text.split_once("\r\n\r\n").is_some_and(|(head, body)| {
            let wanted = head
                .lines()
                .find_map(|l| {
                    l.to_ascii_lowercase()
                        .strip_prefix("content-length:")
                        .and_then(|v| v.trim().parse::<usize>().ok())
                })
                .unwrap_or(0);
            body.len() >= wanted
        });
        if count == 0 || complete {
            break;
        }
    }
    let request = String::from_utf8_lossy(&raw).into_owned();
    let path = request.split_whitespace().nth(1).unwrap_or("/").to_owned();
    let authorized = request.contains(&format!("Authorization: Bearer {key}\r\n"));
    let ready = alive(engine_address) && fake.join("loaded").exists();
    let (status, body) = match path.as_str() {
        "/health" => ("200 OK", "{\"ok\":true}".to_owned()),
        _ if !authorized => (
            "401 Unauthorized",
            "{\"error\":\"unauthorized\"}".to_owned(),
        ),
        "/ready" if ready => (
            "200 OK",
            "{\"service\":\"strata-control\",\"ready\":true}".to_owned(),
        ),
        "/ready" => (
            "503 Service Unavailable",
            "{\"service\":\"strata-control\",\"ready\":false}".to_owned(),
        ),
        // The gateway status document with an engine telemetry block, as `leleka status` renders it.
        // The control plane's own view: the worker state and the request that is active (a switch file makes one stay active).
        // One-shot: the next answer after it is a healthy one (the restarted engine is not hung).
        "/metrics" if fake.join("hang-decode").exists() => {
            let _ = fs::remove_file(fake.join("hang-decode"));
            (
                "200 OK",
                "{\"worker\":\"ready\",\"up\":true,\"active\":true,\"active_elapsed_ms\":600000}".to_owned(),
            )
        }
        "/metrics" => (
            "200 OK",
            format!("{{\"worker\":\"{}\",\"up\":{ready},\"active\":false,\"active_elapsed_ms\":null}}", if ready { "ready" } else { "failed" }),
        ),
        "/v1/status" if ready => (
            "200 OK",
            "{\"loaded\":true,\"machine\":{\"phase\":\"idle\",\"gpu\":null,\"cpu\":null,\"ram\":null,\"throughput\":{},\"cache\":{},\"context\":{\"live_tokens\":0,\"max_tokens\":8192}},\"prefix_cache\":null}".to_owned(),
        ),
        // `POST /v1/reconfigure`: accept and echo the settings the way the real gateway answers.
        "/v1/reconfigure" if request.starts_with("POST") && ready => {
            let body = request.split("\r\n\r\n").nth(1).unwrap_or("{}");
            let settings: serde_json::Value = serde_json::from_str(body).unwrap_or_default();
            ("200 OK", serde_json::json!({"settings": settings}).to_string())
        }
        _ => ("404 Not Found", "{}".to_owned()),
    };
    let _ = write!(
        stream,
        "HTTP/1.1 {status}\r\ncontent-type: application/json\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{body}",
        body.len()
    );
}
