//! The gateway and API doubles: the strata process and its HTTP readiness answers.

use super::*;

pub(super) fn strata(fake: &Path, args: &[String]) {
    let args: Vec<&str> = args.iter().map(String::as_str).collect();
    match args.as_slice() {
        ["api-key", "init", "--file", file] => init_api_key(file),
        ["model", "fetch", _, "--output", dir] => fetch_and_say(dir),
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
        ] => ensure_streamed_archive(source_dir, kar),
        ["model", "extract-tokenizer", _, "--output", dir] => extract_tokenizer(dir),
        ["serve", "--config", config] => api(fake, config),
        other => {
            eprintln!("fake strata-next: unsupported {other:?}");
            std::process::exit(2);
        }
    }
}

fn fetch_and_say(dir: &str) {
    fetch_shards(dir);
    println!("fetched");
}

fn extract_tokenizer(dir: &str) {
    fs::create_dir_all(Path::new(dir).join("tokenizer")).expect("tokenizer dir");
    fs::write(Path::new(dir).join("tokenizer/tokenizer.json"), "{}").expect("tokenizer file");
}

fn init_api_key(file: &str) {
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

fn ensure_streamed_archive(source_dir: &str, kar: &str) {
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

pub(super) fn api(fake: &Path, config: &str) {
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
    require_runtime_token();
    let listener = TcpListener::bind(&bind).unwrap_or_else(|e| {
        eprintln!("fake api: cannot bind {bind}: {e}");
        std::process::exit(6);
    });
    for stream in listener.incoming().flatten() {
        let (fake, engine_address, key) = (fake.to_path_buf(), engine_address.clone(), key.clone());
        std::thread::spawn(move || respond(stream, &fake, &engine_address, &key));
    }
}

fn require_runtime_token() {
    if std::env::var("LELEKA_RUNTIME_TOKEN")
        .unwrap_or_default()
        .len()
        < 32
    {
        eprintln!("fake api: LELEKA_RUNTIME_TOKEN missing");
        std::process::exit(2);
    }
}

pub(super) fn respond(mut stream: TcpStream, fake: &Path, engine_address: &str, key: &str) {
    let request = read_request(&mut stream);
    let path = request.split_whitespace().nth(1).unwrap_or("/").to_owned();
    let authorized = request.contains(&format!("Authorization: Bearer {key}\r\n"));
    let ready = alive(engine_address) && fake.join("loaded").exists();
    let (status, body) = answer(&request, &path, fake, (authorized, ready));
    let _ = write!(
        stream,
        "HTTP/1.1 {status}\r\ncontent-type: application/json\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{body}",
        body.len()
    );
}

/// The head and the body of a POST may arrive in separate segments: read until Content-Length bytes of body are in.
fn read_request(stream: &mut TcpStream) -> String {
    let _ = stream.set_read_timeout(Some(Duration::from_secs(2)));
    let mut raw: Vec<u8> = Vec::new();
    let mut buffer = [0u8; 4096];
    loop {
        let count = stream.read(&mut buffer).unwrap_or(0);
        raw.extend_from_slice(&buffer[..count]);
        if count == 0 || request_complete(&raw) {
            break;
        }
    }
    String::from_utf8_lossy(&raw).into_owned()
}

/// Is the whole body, as far as `Content-Length` says, in `raw`?
fn request_complete(raw: &[u8]) -> bool {
    let text = String::from_utf8_lossy(raw).into_owned();
    text.split_once("\r\n\r\n").is_some_and(|(head, body)| {
        let wanted = head
            .lines()
            .find_map(|l| {
                l.to_ascii_lowercase()
                    .strip_prefix("content-length:")
                    .and_then(|v| v.trim().parse::<usize>().ok())
            })
            .unwrap_or(0);
        body.len() >= wanted
    })
}

/// The status line and the body for `path`. `state`: whether the key was sent, and whether the engine is loaded.
fn answer(request: &str, path: &str, fake: &Path, state: (bool, bool)) -> (&'static str, String) {
    let (authorized, ready) = state;
    match path {
        "/health" => ("200 OK", "{\"ok\":true}".to_owned()),
        _ if !authorized => (
            "401 Unauthorized",
            "{\"error\":\"unauthorized\"}".to_owned(),
        ),
        "/ready" => ready_answer(ready),
        "/metrics" => metrics_answer(fake, ready),
        "/v1/status" if ready => (
            "200 OK",
            concat!(
                "{\"loaded\":true,\"machine\":{\"phase\":\"idle\",\"gpu\":null,\"cpu\":null,\"ram\":null,",
                "\"throughput\":{},\"cache\":{},\"context\":{\"live_tokens\":0,\"max_tokens\":8192}},",
                "\"prefix_cache\":null}"
            )
            .to_owned(),
        ),
        "/v1/reconfigure" => reconfigure_answer(request, ready),
        _ => ("404 Not Found", "{}".to_owned()),
    }
}

fn ready_answer(ready: bool) -> (&'static str, String) {
    if ready {
        (
            "200 OK",
            "{\"service\":\"strata-control\",\"ready\":true}".to_owned(),
        )
    } else {
        (
            "503 Service Unavailable",
            "{\"service\":\"strata-control\",\"ready\":false}".to_owned(),
        )
    }
}

/// `POST /v1/reconfigure`: accept and echo the settings the way the real gateway answers.
fn reconfigure_answer(request: &str, ready: bool) -> (&'static str, String) {
    if !(request.starts_with("POST") && ready) {
        return ("404 Not Found", "{}".to_owned());
    }
    let body = request.split("\r\n\r\n").nth(1).unwrap_or("{}");
    let settings: serde_json::Value = serde_json::from_str(body).unwrap_or_default();
    (
        "200 OK",
        serde_json::json!({"settings": settings}).to_string(),
    )
}

/// The control plane's own view: the worker state and the request that is active (a switch file makes one stay active).
/// One-shot: the next answer after it is a healthy one (the restarted engine is not hung).
fn metrics_answer(fake: &Path, ready: bool) -> (&'static str, String) {
    if fake.join("hang-decode").exists() {
        let _ = fs::remove_file(fake.join("hang-decode"));
        return (
            "200 OK",
            "{\"worker\":\"ready\",\"up\":true,\"active\":true,\"active_elapsed_ms\":600000}"
                .to_owned(),
        );
    }
    (
        "200 OK",
        format!(
            "{{\"worker\":\"{}\",\"up\":{ready},\"active\":false,\"active_elapsed_ms\":null}}",
            if ready { "ready" } else { "failed" }
        ),
    )
}
