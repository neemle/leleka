//! The HTTP client side of the replay: requests, sessions captured from a run, and latency percentiles.

use super::*;

/// `Authorization` value for `--live` runs (the key is read from a file and never printed).
pub(super) static AUTH: std::sync::OnceLock<String> = std::sync::OnceLock::new();

pub(super) static MODEL: std::sync::OnceLock<String> = std::sync::OnceLock::new();

pub(super) static MAX_OUTPUT: AtomicU64 = AtomicU64::new(0);

/// `--store`: send `store: true` (Codex sends false; the Responses API default is true).
pub(super) static STORE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

pub(super) fn unix_ms() -> u128 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_millis())
}

pub(super) fn number_after(text: &[u8], key: &[u8]) -> u64 {
    find(text, 0, key)
        .map(|at| {
            text[at + key.len()..]
                .iter()
                .take_while(|b| b.is_ascii_digit())
                .fold(0u64, |n, b| n * 10 + u64::from(b - b'0'))
        })
        .unwrap_or(0)
}

pub(super) fn find(haystack: &[u8], from: usize, needle: &[u8]) -> Option<usize> {
    let start = from.saturating_sub(needle.len());
    haystack[start.min(haystack.len())..]
        .windows(needle.len())
        .position(|w| w == needle)
        .map(|p| p + start)
}

/// One request on an open keep-alive connection; timestamps are taken as the bytes arrive.
pub(super) async fn request(conn: &mut TcpStream, path: &str, body: &[u8], stream: bool) -> Reply {
    let auth = AUTH
        .get()
        .map(|value| format!("Authorization: Bearer {value}\r\n"))
        .unwrap_or_default();
    let head = format!(
        "POST {path} HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\nAccept: {}\r\n{auth}\r\n",
        body.len(),
        if stream {
            "text/event-stream"
        } else {
            "application/json"
        }
    );
    conn.write_all(head.as_bytes()).await.unwrap();
    conn.write_all(body).await.unwrap();
    conn.flush().await.unwrap();
    let t_sent = now_ns();
    let sent_unix_ms = unix_ms();
    let mut t_created = 0;
    let mut data: Vec<u8> = Vec::with_capacity(64 * 1024);
    let mut buf = vec![0u8; 256 * 1024];
    let mut t_first_byte = 0;
    let mut t_first_delta = 0;
    let mut t_completed = 0;
    let mut header_end = None;
    let mut chunked = false;
    let mut content_length = None;
    let mut status = 0;
    let mut scanned = 0usize;
    loop {
        let n = conn.read(&mut buf).await.unwrap();
        assert!(n > 0, "connection closed mid-response");
        if t_first_byte == 0 {
            t_first_byte = now_ns();
        }
        let before = data.len();
        data.extend_from_slice(&buf[..n]);
        if header_end.is_none() {
            if let Some(end) = find(&data, 0, b"\r\n\r\n") {
                header_end = Some(end + 4);
                let head = String::from_utf8_lossy(&data[..end]).to_ascii_lowercase();
                status = head
                    .split_whitespace()
                    .nth(1)
                    .and_then(|s| s.parse().ok())
                    .unwrap_or(0);
                chunked = head.contains("transfer-encoding: chunked");
                content_length = head
                    .lines()
                    .find_map(|l| l.strip_prefix("content-length: "))
                    .and_then(|v| v.trim().parse::<usize>().ok());
            } else {
                continue;
            }
        }
        let start = header_end.unwrap();
        if t_first_delta == 0 {
            let from = scanned.max(start).min(before.max(start));
            if find(&data, from, b"response.reasoning_text.delta").is_some()
                || find(&data, from, b"response.output_text.delta").is_some()
                || find(&data, from, b"response.function_call_arguments.delta").is_some()
            {
                t_first_delta = now_ns();
            }
        }
        if t_created == 0 && find(&data, scanned.max(start), b"response.created").is_some() {
            t_created = now_ns();
        }
        if t_completed == 0
            && (find(&data, scanned.max(start), b"response.completed").is_some()
                || find(&data, scanned.max(start), b"response.incomplete").is_some()
                || find(&data, scanned.max(start), b"response.failed").is_some())
        {
            t_completed = now_ns();
        }
        scanned = data.len();
        let finished = if chunked {
            data.ends_with(b"0\r\n\r\n")
        } else if let Some(length) = content_length {
            data.len() - start >= length
        } else {
            false
        };
        if finished {
            let now = now_ns();
            if t_completed == 0 {
                t_completed = now;
            }
            if t_first_delta == 0 {
                t_first_delta = t_completed;
            }
            let text = &data[start..];
            let terminal = [
                "response.completed",
                "response.incomplete",
                "response.failed",
            ]
            .into_iter()
            .find(|name| find(text, 0, name.as_bytes()).is_some())
            .unwrap_or("")
            .to_owned();
            let tail = &text[text.len().saturating_sub(4096)..];
            return Reply {
                status,
                body_len: text.len(),
                t_sent,
                t_first_byte,
                t_created,
                t_first_delta,
                t_completed,
                saw_function_call: find(text, 0, b"\"type\":\"function_call\"").is_some(),
                saw_completed: terminal == "response.completed"
                    || find(text, 0, b"\"status\":\"completed\"").is_some(),
                sent_unix_ms,
                done_unix_ms: unix_ms(),
                usage: (
                    number_after(tail, b"\"input_tokens\":"),
                    number_after(tail, b"\"cached_tokens\":"),
                ),
                terminal,
            };
        }
    }
}

pub(super) fn percentile(values: &[f64], q: f64) -> f64 {
    if values.is_empty() {
        return f64::NAN;
    }
    let mut sorted = values.to_vec();
    sorted.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let rank = (q * (sorted.len() - 1) as f64).round() as usize;
    sorted[rank]
}

pub(super) struct Session {
    pub(super) instructions: String,
    pub(super) tools: Vec<Value>,
    pub(super) items: Vec<Value>,
    pub(super) rounds: Vec<usize>,
    pub(super) capture_items: usize,
    pub(super) capture_ids: Vec<u32>,
}

pub(super) fn load_session(path: &str) -> Session {
    let doc: Value = serde_json::from_slice(&std::fs::read(path).expect("session file")).unwrap();
    Session {
        instructions: doc["instructions"].as_str().unwrap().to_owned(),
        tools: doc["tools"].as_array().unwrap().clone(),
        items: doc["items"].as_array().unwrap().clone(),
        rounds: doc["rounds"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_u64().unwrap() as usize)
            .collect(),
        capture_items: doc["capture_items"].as_u64().unwrap_or(0) as usize,
        capture_ids: doc["capture_prompt_ids"]
            .as_array()
            .map(|ids| ids.iter().map(|v| v.as_u64().unwrap() as u32).collect())
            .unwrap_or_default(),
    }
}

/// The request Codex would send at round `round` (history = the items before it).
pub(super) fn body_at(session: &Session, round: usize, stream: bool) -> Vec<u8> {
    let end = session.rounds[round];
    let mut body = json!({
        "model": MODEL.get().map_or("fixture", String::as_str),
        "instructions": session.instructions,
        "input": &session.items[..end],
        "tools": session.tools,
        "tool_choice": "auto",
        "parallel_tool_calls": true,
        "reasoning": {"effort": "medium", "summary": "auto"},
        "store": STORE.load(Ordering::Relaxed),
        "stream": stream,
        "include": ["reasoning.encrypted_content"],
        "prompt_cache_key": "019a0000-0000-7000-8000-00000000e2e0",
        "text": {"verbosity": "low"},
    });
    let limit = MAX_OUTPUT.load(Ordering::Relaxed);
    if limit > 0 {
        body["max_output_tokens"] = json!(limit);
    }
    serde_json::to_vec(&body).unwrap()
}

pub(super) async fn token_count(conn: &mut TcpStream, session: &Session, round: usize) -> usize {
    let mut body: Value = serde_json::from_slice(&body_at(session, round, false)).unwrap();
    for key in ["stream", "store", "prompt_cache_key", "include"] {
        body.as_object_mut().unwrap().remove(key);
    }
    let bytes = serde_json::to_vec(&body).unwrap();
    // reuse the sender, response is small JSON
    let reply = request_raw(conn, "/v1/responses/input_tokens", &bytes).await;
    let value: Value =
        serde_json::from_str(&reply).unwrap_or_else(|_| panic!("input_tokens reply: {reply}"));
    value["input_tokens"].as_u64().unwrap() as usize
}

pub(super) async fn request_raw(conn: &mut TcpStream, path: &str, body: &[u8]) -> String {
    let auth = AUTH
        .get()
        .map(|value| format!("Authorization: Bearer {value}\r\n"))
        .unwrap_or_default();
    let head = format!(
        "POST {path} HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\n{auth}\r\n",
        body.len()
    );
    conn.write_all(head.as_bytes()).await.unwrap();
    conn.write_all(body).await.unwrap();
    let mut data = Vec::new();
    let mut buf = vec![0u8; 64 * 1024];
    loop {
        let n = conn.read(&mut buf).await.unwrap();
        assert!(n > 0);
        data.extend_from_slice(&buf[..n]);
        if let Some(end) = find(&data, 0, b"\r\n\r\n") {
            let head = String::from_utf8_lossy(&data[..end]).to_ascii_lowercase();
            let length = head
                .lines()
                .find_map(|l| l.strip_prefix("content-length: "))
                .and_then(|v| v.trim().parse::<usize>().ok())
                .unwrap_or(0);
            if data.len() >= end + 4 + length {
                return String::from_utf8_lossy(&data[end + 4..end + 4 + length]).into_owned();
            }
        }
    }
}
