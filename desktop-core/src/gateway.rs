//! Experimental loopback gateway. Endpoints must already be managed and ready.
use crate::pool::{AdmissionError, Lease, Pool, ResourceGroup, Worker};
use axum::{
    Json, Router,
    body::{Body, Bytes},
    extract::{DefaultBodyLimit, State},
    http::{HeaderMap, StatusCode},
    response::{IntoResponse, Response},
    routing::{get, post},
};
use futures_util::StreamExt;
use serde::Deserialize;
use serde_json::{Value, json};
use std::{
    collections::{BTreeMap, HashSet, VecDeque},
    net::{IpAddr, SocketAddr},
    sync::{Arc, Mutex},
    time::Duration,
};
use subtle::ConstantTimeEq;

#[derive(Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Config {
    pub schema_version: u32,
    pub listen: SocketAddr,
    pub token_env: String,
    pub queue_limit: usize,
    pub queue_timeout_ms: u64,
    pub request_timeout_ms: u64,
    pub groups: Vec<Group>,
    pub deployments: Vec<Deployment>,
    /// Explicitly permitted members; distinct models never share an implicit alias.
    pub aliases: BTreeMap<String, Vec<String>>,
}
#[derive(Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Group {
    pub id: String,
    pub slots: usize,
    pub available_bytes: u64,
}
#[derive(Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Deployment {
    pub id: String,
    pub model: String,
    pub endpoint: String,
    pub token_env: Option<String>,
    pub group: String,
    pub slots: usize,
    pub request_bytes: u64,
    pub capabilities: Vec<String>,
}
#[derive(Clone)]
pub struct Gateway(Arc<Inner>);
struct Inner {
    config: Config,
    pool: Pool,
    token: String,
    upstream_tokens: Vec<Option<String>>,
    client: reqwest::Client,
    // Bounded process-local ownership, never response text or prompts.
    owners: Mutex<VecDeque<(String, usize)>>,
}
fn secret(name: &str) -> Result<String, String> {
    if name.is_empty() || !name.bytes().all(|c| c.is_ascii_alphanumeric() || c == b'_') {
        return Err("invalid credential environment name".into());
    }
    let value = std::env::var(name).map_err(|_| "credential environment variable is missing")?;
    if value.len() < 16 || value.len() > 4096 || value.bytes().any(|c| c.is_ascii_control()) {
        return Err("credential must contain 16..4096 non-control bytes".into());
    }
    Ok(value)
}
impl Gateway {
    pub(crate) async fn dispatch(&self, headers: HeaderMap, body: Bytes) -> Response {
        responses(State(self.clone()), headers, body).await
    }
    pub(crate) fn ready_catalog(&self) -> Vec<Value> {
        let ready: HashSet<_> = self
            .0
            .pool
            .snapshot()
            .workers
            .into_iter()
            .filter(|w| w.ready)
            .map(|w| w.id)
            .collect();
        self.0
            .config
            .deployments
            .iter()
            .filter(|d| ready.contains(&d.id))
            .map(|d| json!({"id":d.id,"object":"model","owned_by":"configured-pool"}))
            .chain(
                self.0
                    .config
                    .aliases
                    .iter()
                    .filter(|(_, members)| members.iter().any(|m| ready.contains(m)))
                    .map(|(id, _)| json!({"id":id,"object":"model","owned_by":"configured-pool"})),
            )
            .collect()
    }
    pub fn new(config: Config) -> Result<Self, String> {
        let token = secret(&config.token_env)?;
        Self::with_token(config, token)
    }
    /// Explicit token injection is useful for an embedding host and isolated tests.
    pub fn with_token(config: Config, token: String) -> Result<Self, String> {
        if config.schema_version != 1
            || !config.listen.ip().is_loopback()
            || token.len() < 16
            || config.queue_timeout_ms == 0
            || config.queue_timeout_ms > 3_600_000
            || config.request_timeout_ms == 0
            || config.request_timeout_ms > 86_400_000
            || config.queue_limit > 64
            || config.aliases.len() > 256
        {
            return Err("invalid gateway limits or non-loopback bind".into());
        }
        let mut endpoints = HashSet::new();
        for d in &config.deployments {
            let u = reqwest::Url::parse(&d.endpoint).map_err(|_| "invalid endpoint")?;
            let ip = u
                .host_str()
                .unwrap_or("")
                .trim_matches(['[', ']'])
                .parse::<IpAddr>()
                .map_err(|_| "endpoint must use a loopback IP")?;
            if !ip.is_loopback()
                || u.scheme() != "http"
                || u.path() != "/"
                || u.query().is_some()
                || u.fragment().is_some()
                || !u.username().is_empty()
                || u.password().is_some()
                || !endpoints.insert(u.to_string())
                || d.model.is_empty()
                || d.id.len() > 128
            {
                return Err("invalid, duplicate or non-loopback endpoint".into());
            }
        }
        let ids: HashSet<_> = config.deployments.iter().map(|d| d.id.as_str()).collect();
        for (alias, members) in &config.aliases {
            if alias.is_empty()
                || ids.contains(alias.as_str())
                || members.is_empty()
                || members.len() > 256
                || members.iter().any(|m| !ids.contains(m.as_str()))
            {
                return Err("invalid pool alias".into());
            }
        }
        let pool = Pool::new(
            config
                .deployments
                .iter()
                .map(|d| Worker {
                    id: d.id.clone(),
                    group: d.group.clone(),
                    slots: d.slots,
                    request_bytes: d.request_bytes,
                })
                .collect(),
            config
                .groups
                .iter()
                .map(|g| ResourceGroup {
                    id: g.id.clone(),
                    slots: g.slots,
                    available_bytes: g.available_bytes,
                })
                .collect(),
            config.queue_limit,
        )
        .map_err(|_| "invalid resource capacity")?;
        let upstream_tokens = config
            .deployments
            .iter()
            .map(|d| d.token_env.as_deref().map(secret).transpose())
            .collect::<Result<_, _>>()?;
        let client = reqwest::Client::builder()
            .no_proxy()
            .redirect(reqwest::redirect::Policy::none())
            .connect_timeout(Duration::from_secs(5))
            .build()
            .map_err(|_| "HTTP client initialization failed")?;
        Ok(Self(Arc::new(Inner {
            config,
            pool,
            token,
            upstream_tokens,
            client,
            owners: Mutex::new(VecDeque::new()),
        })))
    }
    pub(crate) fn matches_credential(&self, token: &str) -> bool {
        bool::from(token.as_bytes().ct_eq(self.0.token.as_bytes()))
    }
    pub(crate) fn clear_response_owners(&self) {
        self.0.owners.lock().unwrap().clear();
    }
    pub(crate) fn set_managed_ready(&self, ready: bool) {
        for i in 0..self.0.config.deployments.len() {
            let _ = self.0.pool.set_ready(i, ready);
        }
    }
    pub(crate) fn idle(&self) -> bool {
        let s = self.0.pool.snapshot();
        s.active == 0 && s.queued == 0
    }
    pub fn router(&self) -> Router {
        Router::new()
            .route("/v1/models", get(models))
            .route("/v1/responses", post(responses))
            .route("/pool/status", get(status))
            .layer(DefaultBodyLimit::max(2 * 1024 * 1024))
            .with_state(self.clone())
    }
    fn authorized(&self, h: &HeaderMap) -> bool {
        h.get("authorization")
            .and_then(|v| v.to_str().ok())
            .and_then(|s| s.strip_prefix("Bearer "))
            .is_some_and(|s| bool::from(s.as_bytes().ct_eq(self.0.token.as_bytes())))
    }
    fn remember(&self, id: String, worker: usize) {
        if id.is_empty() || id.len() > 256 {
            return;
        }
        let mut owners = self.0.owners.lock().unwrap();
        // A collision is ambiguous; sentinel ownership rejects further continuations.
        let owner = owners
            .iter()
            .find(|(key, _)| key == &id)
            .map(|(_, w)| if *w == worker { worker } else { usize::MAX })
            .unwrap_or(worker);
        owners.retain(|(key, _)| key != &id);
        owners.push_back((id, owner));
        if owners.len() > 4096 {
            owners.pop_front();
        }
    }
}
fn error(code: StatusCode, kind: &str) -> Response {
    let mut response = (code, Json(json!({"error":{"type":kind,"message":kind}}))).into_response();
    if code == StatusCode::TOO_MANY_REQUESTS {
        response
            .headers_mut()
            .insert("retry-after", "1".parse().unwrap());
    }
    response
}
async fn models(State(g): State<Gateway>, h: HeaderMap) -> Response {
    if !g.authorized(&h) {
        return error(StatusCode::UNAUTHORIZED, "unauthorized");
    }
    let ids =
        g.0.config
            .deployments
            .iter()
            .map(|d| d.id.clone())
            .chain(g.0.config.aliases.keys().cloned());
    Json(json!({"object":"list","data":ids.map(|id|json!({"id":id,"object":"model","owned_by":"configured-pool"})).collect::<Vec<_>>()})).into_response()
}
async fn status(State(g): State<Gateway>, h: HeaderMap) -> Response {
    if !g.authorized(&h) {
        return error(StatusCode::UNAUTHORIZED, "unauthorized");
    }
    Json(json!({"schema_version":1,"pool":g.0.pool.snapshot()})).into_response()
}
fn required_caps(v: &Value, out: &mut HashSet<&'static str>) {
    match v {
        Value::Array(a) => {
            for v in a {
                required_caps(v, out)
            }
        }
        Value::Object(m) => {
            match m.get("type").and_then(Value::as_str) {
                Some("input_image") => {
                    out.insert("image");
                }
                Some("input_audio") => {
                    out.insert("audio");
                }
                Some("input_file") => {
                    out.insert("file");
                }
                _ => {}
            }
            for v in m.values() {
                required_caps(v, out);
            }
        }
        _ => {}
    }
}
struct InFlight {
    g: Gateway,
    worker: usize,
    lease: Option<Lease>,
    complete: bool,
}
impl Drop for InFlight {
    fn drop(&mut self) {
        // Client disconnect does not prove upstream stopped computing. Quarantine before releasing.
        if !self.complete {
            let _ = self.g.0.pool.set_ready(self.worker, false);
        }
        self.lease.take();
    }
}
#[derive(Default)]
struct Terminal {
    line: Vec<u8>,
    data: Vec<u8>,
    overflow: bool,
    complete: bool,
    response_id: Option<String>,
}
impl Terminal {
    fn feed(&mut self, bytes: &[u8]) {
        for b in bytes {
            if *b == b'\n' {
                let line = self.line.strip_suffix(b"\r").unwrap_or(&self.line);
                if line.is_empty() {
                    if !self.overflow
                        && let Ok(v) = serde_json::from_slice::<Value>(&self.data)
                        && matches!(
                            v.get("type").and_then(Value::as_str),
                            Some("response.completed" | "response.failed" | "response.incomplete")
                        )
                    {
                        self.complete = true;
                        self.response_id = v
                            .pointer("/response/id")
                            .and_then(Value::as_str)
                            .map(str::to_owned);
                    }
                    self.data.clear();
                    self.overflow = false;
                } else if !self.overflow
                    && let Some(data) = line.strip_prefix(b"data:")
                {
                    if self.data.len() + data.len() + 1 > 1024 * 1024 {
                        self.overflow = true;
                    } else {
                        self.data.extend_from_slice(data);
                        self.data.push(b'\n');
                    }
                }
                self.line.clear();
            } else if self.line.len() < 1024 * 1024 {
                self.line.push(*b);
            } else {
                self.overflow = true;
            }
        }
    }
}
async fn responses(State(g): State<Gateway>, h: HeaderMap, body: Bytes) -> Response {
    if !g.authorized(&h) {
        return error(StatusCode::UNAUTHORIZED, "unauthorized");
    }
    let mut v: Value = match serde_json::from_slice(&body) {
        Ok(Value::Object(v)) => Value::Object(v),
        _ => return error(StatusCode::BAD_REQUEST, "invalid_json"),
    };
    if v.get("conversation").is_some_and(|v| !v.is_null())
        || v.get("background") == Some(&Value::Bool(true))
    {
        return error(StatusCode::BAD_REQUEST, "unsupported_stateful_mode");
    }
    let Some(model) = v.get("model").and_then(Value::as_str) else {
        return error(StatusCode::BAD_REQUEST, "model_required");
    };
    let mut eligible: Vec<_> =
        g.0.config
            .deployments
            .iter()
            .enumerate()
            .filter(|(_, d)| {
                d.id == model
                    || g.0
                        .config
                        .aliases
                        .get(model)
                        .is_some_and(|m| m.contains(&d.id))
            })
            .map(|(i, _)| i)
            .collect();
    if eligible.is_empty() {
        return error(StatusCode::NOT_FOUND, "unknown_model");
    }
    let mut caps = HashSet::from(["responses"]);
    required_caps(v.get("input").unwrap_or(&Value::Null), &mut caps);
    if v.get("tools")
        .is_some_and(|v| v.as_array().is_none_or(|a| !a.is_empty()))
    {
        caps.insert("tools");
    }
    if v.get("reasoning").is_some_and(|v| !v.is_null()) {
        caps.insert("reasoning");
    }
    if v.pointer("/text/format/type")
        .and_then(Value::as_str)
        .is_some_and(|s| s != "text")
    {
        caps.insert("structured_output");
    }
    eligible.retain(|i| {
        caps.iter().all(|c| {
            g.0.config.deployments[*i]
                .capabilities
                .iter()
                .any(|x| x == c)
        })
    });
    if let Some(previous) = v.get("previous_response_id").filter(|v| !v.is_null()) {
        let owner = previous.as_str().and_then(|id| {
            g.0.owners
                .lock()
                .unwrap()
                .iter()
                .find(|(key, _)| key == id)
                .map(|(_, w)| *w)
        });
        let Some(owner) = owner else {
            return error(StatusCode::CONFLICT, "unknown_response_owner");
        };
        eligible.retain(|i| *i == owner);
    }
    if eligible.is_empty() {
        return error(StatusCode::CONFLICT, "no_compatible_deployment");
    }
    let lease = match g
        .0
        .pool
        .acquire(eligible, Duration::from_millis(g.0.config.queue_timeout_ms))
        .await
    {
        Ok(l) => l,
        Err(AdmissionError::Full) => return error(StatusCode::TOO_MANY_REQUESTS, "queue_full"),
        Err(AdmissionError::Expired) => return error(StatusCode::GATEWAY_TIMEOUT, "queue_timeout"),
        Err(_) => return error(StatusCode::SERVICE_UNAVAILABLE, "admission_failed"),
    };
    let worker = lease.worker();
    let mut guard = InFlight {
        g: g.clone(),
        worker,
        lease: Some(lease),
        complete: false,
    };
    let d = &g.0.config.deployments[worker];
    v["model"] = Value::String(d.model.clone());
    let streaming = v.get("stream") == Some(&Value::Bool(true));
    let deadline =
        tokio::time::Instant::now() + Duration::from_millis(g.0.config.request_timeout_ms);
    let mut request =
        g.0.client
            .post(format!("{}/v1/responses", d.endpoint.trim_end_matches('/')))
            .header("content-type", "application/json")
            .body(serde_json::to_vec(&v).unwrap());
    if let Some(token) = &g.0.upstream_tokens[worker] {
        request = request.bearer_auth(token);
    }
    let response = match tokio::time::timeout_at(deadline, request.send()).await {
        Ok(Ok(r)) => r,
        _ => return error(StatusCode::BAD_GATEWAY, "upstream_unavailable"),
    };
    let code = response.status();
    let is_sse = response
        .headers()
        .get("content-type")
        .and_then(|v| v.to_str().ok())
        .is_some_and(|s| s.starts_with("text/event-stream"));
    if code.is_success() && streaming && !is_sse {
        return error(StatusCode::BAD_GATEWAY, "upstream_stream_type");
    }
    let content_type = if is_sse {
        "text/event-stream"
    } else {
        "application/json"
    };
    let mut result = if streaming && code.is_success() {
        let stream = response.bytes_stream();
        let stream = futures_util::stream::unfold(
            (Box::pin(stream), guard, Terminal::default(), false),
            move |(mut source, mut guard, mut terminal, done)| async move {
                if done {
                    return None;
                }
                match tokio::time::timeout_at(deadline, source.next()).await {
                    Ok(Some(Ok(bytes))) => {
                        terminal.feed(&bytes);
                        if let Some(id) = terminal.response_id.take() {
                            guard.g.remember(id, guard.worker);
                        }
                        Some((
                            Ok::<_, std::io::Error>(bytes),
                            (source, guard, terminal, false),
                        ))
                    }
                    Ok(None) => {
                        guard.complete = terminal.complete;
                        if terminal.complete {
                            if let Some(id) = terminal.response_id.take() {
                                guard.g.remember(id, guard.worker);
                            }
                            None
                        } else {
                            Some((
                                Err(std::io::Error::other("upstream missing terminal event")),
                                (source, guard, terminal, true),
                            ))
                        }
                    }
                    _ => Some((
                        Err(std::io::Error::other("upstream stream interrupted")),
                        (source, guard, terminal, true),
                    )),
                }
            },
        );
        (code, Body::from_stream(stream)).into_response()
    } else {
        let mut data = Vec::new();
        let mut stream = response.bytes_stream();
        loop {
            match tokio::time::timeout_at(deadline, stream.next()).await {
                Ok(Some(Ok(bytes))) if data.len() + bytes.len() <= 8 * 1024 * 1024 => {
                    data.extend_from_slice(&bytes)
                }
                Ok(None) => break,
                _ => return error(StatusCode::BAD_GATEWAY, "upstream_body_failed"),
            }
        }
        if code.is_success() {
            let parsed = serde_json::from_slice::<Value>(&data).ok();
            if !matches!(
                parsed
                    .as_ref()
                    .and_then(|v| v.get("status"))
                    .and_then(Value::as_str),
                Some("completed" | "failed" | "incomplete")
            ) {
                return error(StatusCode::BAD_GATEWAY, "upstream_missing_terminal_status");
            }
            if let Some(id) = parsed
                .as_ref()
                .and_then(|v| v.get("id"))
                .and_then(Value::as_str)
            {
                g.remember(id.into(), worker);
            }
        }
        guard.complete = true;
        (code, Body::from(data)).into_response()
    };
    result
        .headers_mut()
        .insert("content-type", content_type.parse().unwrap());
    result
        .headers_mut()
        .insert("cache-control", "no-store".parse().unwrap());
    // IDs are validated as HTTP values instead of panicking on administrator input.
    if let Ok(id) = d.id.parse() {
        result.headers_mut().insert("x-strata-deployment", id);
    }
    result
}

pub async fn serve(config: Config) -> Result<(), Box<dyn std::error::Error>> {
    let address = config.listen;
    let g = Gateway::new(config)?;
    let listener = tokio::net::TcpListener::bind(address).await?;
    leleka_obs::emit_always(
        leleka_obs::Level::Info,
        "gateway",
        "listening",
        &[
            ("addr", listener.local_addr()?.to_string().as_str().into()),
            ("msg", "Strata pool listening".into()),
        ],
    );
    axum::serve(listener, g.router())
        .with_graceful_shutdown(async {
            let _ = tokio::signal::ctrl_c().await;
        })
        .await?;
    Ok(())
}
