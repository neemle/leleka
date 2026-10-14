//! Explicit runtime catalog and OpenAI text adapter; compute stays behind gRPC.
use crate::{
    gateway,
    runtime_client::{RuntimeClient, RuntimeGeneration},
    runtime_prompt::{self, Effort, Message, Role},
    runtime_rpc::proto,
};
use axum::{
    Json, Router,
    body::{Body, Bytes},
    extract::{DefaultBodyLimit, State},
    http::{HeaderMap, StatusCode},
    response::{IntoResponse, Response},
    routing::{get, post},
};
use leleka_sampler_ref::params::FixedPoint;
use serde::Deserialize;
use serde_json::{Value, json};
use std::{collections::HashSet, net::SocketAddr, sync::Arc, time::Duration};
use subtle::ConstantTimeEq;
use tokio::sync::Mutex;

#[derive(Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Member {
    pub id: String,
    pub address: SocketAddr,
    pub token_env: String,
    pub artifact_digest: String,
}
#[derive(Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Config {
    pub schema_version: u32,
    pub listen: SocketAddr,
    pub token_env: String,
    pub runtimes: Vec<Member>,
    pub http_pool: Option<gateway::Config>,
    #[serde(default)]
    pub experimental_native_tools: bool,
}
struct MemberState {
    client: Option<RuntimeClient>,
    snapshot: Option<proto::Snapshot>,
    blocked: bool,
}
struct Peer {
    config: Member,
    token: String,
    state: Mutex<MemberState>,
}
struct Inner {
    token: String,
    peers: Vec<Peer>,
    fallback: Option<gateway::Gateway>,
    experimental_native_tools: bool,
}
#[derive(Clone)]
pub struct Registry(Arc<Inner>);

fn credential(name: &str) -> Result<String, String> {
    if name.is_empty() || !name.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_') {
        return Err("invalid_credential_name".into());
    }
    let token = std::env::var(name).map_err(|_| "missing_credential")?;
    if token.len() < 32 || token.len() > 4096 || !token.bytes().all(|b| (0x21..=0x7e).contains(&b))
    {
        return Err("invalid_credential".into());
    }
    Ok(token)
}
impl Config {
    pub fn read(path: &std::path::Path) -> Result<Self, String> {
        use std::io::Read;
        let file = std::fs::File::open(path).map_err(|_| "configuration_read_failed")?;
        let mut bytes = Vec::new();
        file.take(1024 * 1024 + 1)
            .read_to_end(&mut bytes)
            .map_err(|_| "configuration_read_failed")?;
        if bytes.len() > 1024 * 1024 {
            return Err("configuration_limit".into());
        }
        let config: Self = serde_json::from_slice(&bytes).map_err(|_| "invalid_configuration")?;
        config.validate()?;
        Ok(config)
    }
    pub fn credential(&self) -> Result<String, String> {
        credential(&self.token_env)
    }
    pub fn validate(&self) -> Result<(), String> {
        if self.schema_version != 1
            || !self.listen.ip().is_loopback()
            || self.listen.port() == 0
            || self.runtimes.is_empty()
            || self.runtimes.len() > 64
        {
            return Err("invalid_daemon_configuration".into());
        }
        let mut ids = HashSet::new();
        for m in &self.runtimes {
            let digest = m
                .artifact_digest
                .strip_prefix("sha256:")
                .ok_or("invalid_model_digest")?;
            if m.id.is_empty()
                || m.id.len() > 128
                || !m
                    .id
                    .bytes()
                    .all(|b| b.is_ascii_alphanumeric() || b"-_.".contains(&b))
                || !ids.insert(&m.id)
                || !m.address.ip().is_loopback()
                || m.address.port() == 0
                || digest.len() != 64
                || !digest.bytes().all(|b| b.is_ascii_hexdigit())
            {
                return Err("invalid_runtime_member".into());
            }
        }
        if let Some(pool) = &self.http_pool
            && (pool.listen != self.listen
                || pool.deployments.iter().any(|d| ids.contains(&d.id))
                || pool.aliases.keys().any(|id| ids.contains(id)))
        {
            return Err("conflicting_pool_configuration".into());
        }
        Ok(())
    }
}
impl Registry {
    pub fn new(config: Config) -> Result<Self, String> {
        config.validate()?;
        let experimental_native_tools = config.experimental_native_tools;
        let token = credential(&config.token_env)?;
        let peers = config
            .runtimes
            .into_iter()
            .map(|m| {
                Ok(Peer {
                    token: credential(&m.token_env)?,
                    config: m,
                    state: Mutex::new(MemberState {
                        client: None,
                        snapshot: None,
                        blocked: false,
                    }),
                })
            })
            .collect::<Result<Vec<_>, String>>()?;
        let fallback = config
            .http_pool
            .map(|p| gateway::Gateway::with_token(p, token.clone()))
            .transpose()?;
        Ok(Self(Arc::new(Inner {
            token,
            peers,
            fallback,
            experimental_native_tools,
        })))
    }
    fn authorized(&self, h: &HeaderMap) -> bool {
        h.get("authorization")
            .and_then(|v| v.to_str().ok())
            .and_then(|v| v.strip_prefix("Bearer "))
            .is_some_and(|v| bool::from(v.as_bytes().ct_eq(self.0.token.as_bytes())))
    }
    async fn observe(&self, index: usize) -> Option<(RuntimeClient, proto::Snapshot)> {
        let peer = &self.0.peers[index];
        let mut state = peer.state.lock().await;
        if state.blocked {
            return None;
        }
        let result = async {
            let mut client = match &state.client {
                Some(c) => c.clone(),
                None => RuntimeClient::connect(peer.config.address, peer.token.clone()).await?,
            };
            let snap = client.snapshot().await?;
            if let Some(prior) = &state.snapshot
                && prior.epoch == snap.epoch
                && prior.sequence > snap.sequence
            {
                return Err(tonic::Status::data_loss("snapshot_regression"));
            }
            if let Some(loaded) = &snap.loaded
                && loaded
                    .descriptor
                    .as_ref()
                    .is_none_or(|d| d.artifact_digest != peer.config.artifact_digest)
            {
                return Err(tonic::Status::data_loss("runtime_model_identity_mismatch"));
            }
            Ok((client, snap))
        }
        .await;
        match result {
            Ok((client, snap)) => {
                state.client = Some(client.clone());
                state.snapshot = Some(snap.clone());
                Some((client, snap))
            }
            Err(e) => {
                state.client = None;
                state.snapshot = None;
                state.blocked = matches!(
                    e.code(),
                    tonic::Code::Unauthenticated
                        | tonic::Code::PermissionDenied
                        | tonic::Code::DataLoss
                        | tonic::Code::FailedPrecondition
                        | tonic::Code::InvalidArgument
                );
                None
            }
        }
    }
    pub async fn refresh(&self) {
        futures_util::future::join_all((0..self.0.peers.len()).map(|i| self.observe(i))).await;
    }
    pub fn router(&self) -> Router {
        Router::new()
            .route("/v1/models", get(models))
            .route("/v1/responses", post(responses))
            .route("/runtime/status", get(status))
            .route("/runtime/load", post(load))
            .route("/runtime/unload", post(unload))
            .route("/runtime/operation", post(operation))
            .layer(DefaultBodyLimit::max(1024 * 1024))
            .with_state(self.clone())
    }
}
/// Commands can address only members already admitted by operator configuration.
/// UUID and epoch identify uncertain outcomes; lifecycle calls are never replayed.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Control {
    model: String,
    operation_id: String,
    epoch: String,
    mode: Option<String>,
    profile_id: Option<String>,
    handle: Option<String>,
}
fn control(body: &Bytes) -> Result<Control, &'static str> {
    let c: Control = serde_json::from_slice(body).map_err(|_| "invalid_control_command")?;
    if uuid::Uuid::parse_str(&c.operation_id).is_err() || uuid::Uuid::parse_str(&c.epoch).is_err() {
        return Err("invalid_control_identity");
    }
    Ok(c)
}
async fn control_peer(
    r: &Registry,
    c: &Control,
) -> Result<(RuntimeClient, proto::Snapshot), (StatusCode, &'static str)> {
    let i =
        r.0.peers
            .iter()
            .position(|p| p.config.id == c.model)
            .ok_or((StatusCode::NOT_FOUND, "unknown_model"))?;
    let pair = r
        .observe(i)
        .await
        .ok_or((StatusCode::SERVICE_UNAVAILABLE, "runtime_unavailable"))?;
    if pair.1.epoch != c.epoch {
        return Err((StatusCode::CONFLICT, "runtime_epoch_changed"));
    }
    Ok(pair)
}
fn operation_value(c: &Control, result: Result<proto::OperationResult, tonic::Status>) -> Response {
    match result {
        Ok(v)=>Json(json!({"operation_id":c.operation_id,"epoch":c.epoch,"state":v.state,"reason":v.reason,"loaded_handle":v.loaded.map(|v|v.handle)})).into_response(),
        Err(_)=>(StatusCode::BAD_GATEWAY,Json(json!({"operation_id":c.operation_id,"epoch":c.epoch,"state":"outcome_unknown","error":{"type":"runtime_command_failed"}}))).into_response()
    }
}
async fn load(State(r): State<Registry>, h: HeaderMap, body: Bytes) -> Response {
    if !r.authorized(&h) {
        return error(StatusCode::UNAUTHORIZED, "unauthorized");
    }
    let c = match control(&body) {
        Ok(c) => c,
        Err(e) => return error(StatusCode::BAD_REQUEST, e),
    };
    if c.handle.is_some() {
        return error(StatusCode::BAD_REQUEST, "unexpected_handle");
    }
    let mode = match (c.mode.as_deref(), c.profile_id.as_deref()) {
        (Some("native"), None) => proto::inference_mode::Selection::Native(proto::NativeMode {}),
        (Some("kar-ple"), Some(id)) if !id.is_empty() && id.len() <= 128 => {
            proto::inference_mode::Selection::KarPle(proto::KarPleMode {
                profile_id: id.to_owned(),
            })
        }
        (Some("mtp"), Some(id @ ("qwen4exp-native-mtp-v1" | "qwen4exp-kar-ple-mtp-v1"))) => {
            proto::inference_mode::Selection::Mtp(proto::MtpMode {
                profile_id: id.to_owned(),
            })
        }
        _ => return error(StatusCode::BAD_REQUEST, "invalid_explicit_mode"),
    };
    let (mut client, _) = match control_peer(&r, &c).await {
        Ok(p) => p,
        Err((code, e)) => return error(code, e),
    };
    let d = leleka_runtime::backend::pinned_model_descriptor();
    if r.0
        .peers
        .iter()
        .find(|p| p.config.id == c.model)
        .is_none_or(|p| p.config.artifact_digest != d.artifact_digest)
    {
        return error(StatusCode::BAD_REQUEST, "unsupported_model_identity");
    }
    let result = client
        .load(proto::LoadRequest {
            operation_id: c.operation_id.clone(),
            expected_epoch: c.epoch.clone(),
            model: Some(proto::ModelDescriptor {
                family: d.family,
                architecture: d.architecture,
                artifact_digest: d.artifact_digest,
                weight_format: d.weight_format,
            }),
            config: Some(proto::LoadConfig {
                version: 1,
                mode: Some(proto::InferenceMode {
                    selection: Some(mode),
                }),
                gpu_memory_limit_bytes: None,
                allow_experimental: matches!(c.mode.as_deref(), Some("kar-ple" | "mtp")),
            }),
        })
        .await;
    operation_value(&c, result)
}
async fn unload(State(r): State<Registry>, h: HeaderMap, body: Bytes) -> Response {
    if !r.authorized(&h) {
        return error(StatusCode::UNAUTHORIZED, "unauthorized");
    }
    let c = match control(&body) {
        Ok(c) => c,
        Err(e) => return error(StatusCode::BAD_REQUEST, e),
    };
    if c.mode.is_some() || c.profile_id.is_some() {
        return error(StatusCode::BAD_REQUEST, "unexpected_mode");
    }
    let Some(handle) = c.handle.as_ref().filter(|s| {
        !s.is_empty() && s.len() <= 128 && s.bytes().all(|b| (0x21..=0x7e).contains(&b))
    }) else {
        return error(StatusCode::BAD_REQUEST, "expected_handle_required");
    };
    let (mut client, _) = match control_peer(&r, &c).await {
        Ok(p) => p,
        Err((code, e)) => return error(code, e),
    };
    let result = client
        .unload(proto::UnloadRequest {
            operation_id: c.operation_id.clone(),
            expected_epoch: c.epoch.clone(),
            handle: handle.clone(),
        })
        .await;
    operation_value(&c, result)
}
async fn operation(State(r): State<Registry>, h: HeaderMap, body: Bytes) -> Response {
    if !r.authorized(&h) {
        return error(StatusCode::UNAUTHORIZED, "unauthorized");
    }
    let c = match control(&body) {
        Ok(c) => c,
        Err(e) => return error(StatusCode::BAD_REQUEST, e),
    };
    if c.mode.is_some() || c.profile_id.is_some() || c.handle.is_some() {
        return error(StatusCode::BAD_REQUEST, "unexpected_mode");
    }
    let (mut client, _) = match control_peer(&r, &c).await {
        Ok(p) => p,
        Err((code, e)) => return error(code, e),
    };
    let result = client
        .operation(proto::OperationQuery {
            operation_id: c.operation_id.clone(),
            expected_epoch: c.epoch.clone(),
        })
        .await;
    operation_value(&c, result)
}
fn error(code: StatusCode, kind: &str) -> Response {
    (code, Json(json!({"error":{"type":kind,"message":kind}}))).into_response()
}
async fn models(State(r): State<Registry>, h: HeaderMap) -> Response {
    if !r.authorized(&h) {
        return error(StatusCode::UNAUTHORIZED, "unauthorized");
    }
    let observed = futures_util::future::join_all((0..r.0.peers.len()).map(|i| r.observe(i))).await;
    let mut data =
        r.0.fallback
            .as_ref()
            .map(gateway::Gateway::ready_catalog)
            .unwrap_or_default();
    for (i, entry) in observed.into_iter().enumerate() {
        if let Some((_, snap)) = entry
            && snap.model_ready
            && let Some(loaded) = snap.loaded
        {
            data.push(json!({"id":r.0.peers[i].config.id,"object":"model","owned_by":"leleka-runtime","artifact_digest":r.0.peers[i].config.artifact_digest,"mode_identity_digest":loaded.mode_identity_digest}));
        }
    }
    Json(json!({"object":"list","data":data})).into_response()
}
async fn status(State(r): State<Registry>, h: HeaderMap) -> Response {
    if !r.authorized(&h) {
        return error(StatusCode::UNAUTHORIZED, "unauthorized");
    }
    let mut states = Vec::new();
    r.refresh().await;
    for p in &r.0.peers {
        let s = p.state.lock().await;
        states.push(json!({"id":p.config.id,"connected":s.snapshot.is_some(),"epoch":s.snapshot.as_ref().map(|v|&v.epoch),"loaded_handle":s.snapshot.as_ref().and_then(|v|v.loaded.as_ref()).map(|v|&v.handle),"model_ready":s.snapshot.as_ref().is_some_and(|v|v.model_ready),"configuration_action_required":s.blocked}));
    }
    Json(json!({"schema_version":1,"runtimes":states})).into_response()
}
fn render(v: &Value) -> Result<(String, u32, FixedPoint), &'static str> {
    let o = v.as_object().ok_or("invalid_json")?;
    for (key, value) in o {
        match key.as_str() {
            "model" | "input" | "instructions" | "stream" | "max_output_tokens" => {}
            key if leleka_serving_policy::fixed::SAMPLING_KEYS.contains(&key) => {}
            "store" if value == &Value::Bool(false) => {}
            "tools" if value.as_array().is_some_and(Vec::is_empty) => {}
            "text" if value == &json!({"format":{"type":"text"}}) => {}
            _ => return Err("unsupported_request_field"),
        }
    }
    if o.get("stream").is_some_and(|v| !v.is_boolean()) {
        return Err("invalid_stream");
    }
    let sampling = crate::runtime_sampling::from_json(o)?;
    let cap = o
        .get("max_output_tokens")
        .map(|v| v.as_u64().ok_or("invalid_output_limit"))
        .transpose()?
        .unwrap_or(256);
    if !(1..=4096).contains(&cap) {
        return Err("invalid_output_limit");
    }
    let mut owned = Vec::new();
    if let Some(s) = o.get("instructions") {
        owned.push((
            Role::System,
            s.as_str().ok_or("invalid_instructions")?.to_owned(),
        ));
    }
    match o.get("input").ok_or("input_required")? {
        Value::String(s) => owned.push((Role::User, s.clone())),
        Value::Array(items) if !items.is_empty() && items.len() <= 1024 => {
            for item in items {
                let fields = item.as_object().ok_or("invalid_message")?;
                if fields
                    .keys()
                    .any(|k| !matches!(k.as_str(), "type" | "role" | "content"))
                    || fields.get("type").is_some_and(|t| t != "message")
                {
                    return Err("unsupported_input_item");
                }
                let role = match item.get("role").and_then(Value::as_str) {
                    Some("system") => Role::System,
                    Some("developer") => Role::Developer,
                    Some("user") => Role::User,
                    Some("assistant") => Role::Assistant,
                    _ => return Err("invalid_role"),
                };
                let content = match item.get("content").ok_or("content_required")? {
                    Value::String(s) => s.clone(),
                    Value::Array(parts) => {
                        let mut s = String::new();
                        for part in parts {
                            if !matches!(
                                part.get("type").and_then(Value::as_str),
                                Some("input_text" | "output_text")
                            ) || part.as_object().is_none_or(|m| {
                                m.keys().any(|k| !matches!(k.as_str(), "type" | "text"))
                            }) {
                                return Err("unsupported_content");
                            }
                            s.push_str(
                                part.get("text")
                                    .and_then(Value::as_str)
                                    .ok_or("invalid_text")?,
                            );
                        }
                        s
                    }
                    _ => return Err("invalid_content"),
                };
                owned.push((role, content));
            }
        }
        _ => return Err("invalid_input"),
    }
    let messages = owned
        .iter()
        .map(|(role, content)| Message {
            role: *role,
            content,
            reasoning: None,
            parts: None,
        })
        .collect::<Vec<_>>();
    let prompt = runtime_prompt::render(&messages, Effort::None)
        .map_err(|_| "prompt template rendering failed")?;
    if prompt.len() > 1024 * 1024 {
        return Err("prompt_limit");
    }
    Ok((prompt, cap as u32, sampling))
}
fn response_value(id: &str, model: &str, text: &str, status: &str, usage: &proto::Usage) -> Value {
    json!({"id":id,"object":"response","created_at":std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0,|v|v.as_secs()),"model":model,"status":status,"output":[{"id":format!("msg_{id}"),"type":"message","role":"assistant","status":status,"content":[{"type":"output_text","text":text,"annotations":[]}]}],"usage":{"input_tokens":usage.input_tokens,"output_tokens":usage.output_tokens,"total_tokens":usage.input_tokens.saturating_add(usage.output_tokens),"input_tokens_details":{"cached_tokens":usage.reused_input_tokens}},"error":null,"incomplete_details":if status=="incomplete"{json!({"reason":"max_output_tokens"})}else{Value::Null}})
}
struct Trace {
    id: String,
    model: String,
    text: String,
    usage: proto::Usage,
    sequence: u64,
}
impl Trace {
    fn beginning(&mut self) -> Vec<Bytes> {
        let mut initial = response_value(&self.id, &self.model, "", "in_progress", &self.usage);
        initial["output"] = json!([]);
        initial["usage"] = Value::Null;
        let item = json!({"id":format!("msg_{}",self.id),"type":"message","role":"assistant","status":"in_progress","content":[]});
        vec![self.event("response.created",json!({"response":initial})),self.event("response.in_progress",json!({"response":initial})),self.event("response.output_item.added",json!({"output_index":0,"item":item})),self.event("response.content_part.added",json!({"item_id":format!("msg_{}",self.id),"output_index":0,"content_index":0,"part":{"type":"output_text","text":"","annotations":[]}}))]
    }
    fn interrupted(&mut self) -> Bytes {
        let mut failed = response_value(&self.id, &self.model, &self.text, "failed", &self.usage);
        failed["error"] = json!({"code":"runtime_interrupted","message":"runtime_interrupted"});
        self.event("response.failed", json!({"response":failed}))
    }
    fn event(&mut self, kind: &str, mut value: Value) -> Bytes {
        value["type"] = json!(kind);
        value["sequence_number"] = json!(self.sequence);
        self.sequence += 1;
        Bytes::from(format!("event: {kind}\ndata: {value}\n\n"))
    }
    fn frame(&mut self, frame: proto::GenerationFrame) -> Result<Vec<Bytes>, &'static str> {
        match frame.payload.ok_or("missing_payload")? {
            proto::generation_frame::Payload::Accepted(_) => Ok(Vec::new()),
            proto::generation_frame::Payload::Text(delta) => {
                if self.text.len() + delta.text.len() > 8 * 1024 * 1024 {
                    return Err("response_limit");
                }
                self.text.push_str(&delta.text);
                Ok(vec![self.event("response.output_text.delta",json!({"item_id":format!("msg_{}",self.id),"output_index":0,"content_index":0,"delta":delta.text}))])
            }
            proto::generation_frame::Payload::Usage(usage) => {
                self.usage = usage;
                Ok(Vec::new())
            }
            proto::generation_frame::Payload::Tool(_) => Err("unadvertised_tool_output"),
            proto::generation_frame::Payload::Terminal(terminal) => {
                if terminal.state == 1 && !matches!(terminal.reason.as_str(), "stop" | "length") {
                    return Err("unadvertised_finish_reason");
                }
                if let Some(usage) = terminal.usage {
                    self.usage = usage;
                }
                let status = match terminal.state {
                    1 if terminal.reason == "length" => "incomplete",
                    1 => "completed",
                    _ => "failed",
                };
                let mut value =
                    response_value(&self.id, &self.model, &self.text, status, &self.usage);
                if status == "failed" {
                    value["error"] =
                        json!({"code":"runtime_interrupted","message":"runtime_interrupted"});
                }
                let part = json!({"type":"output_text","text":self.text,"annotations":[]});
                let item = value["output"][0].clone();
                let mut events = Vec::new();
                if status != "failed" {
                    events.push(self.event("response.output_text.done",json!({"item_id":format!("msg_{}",self.id),"output_index":0,"content_index":0,"text":self.text})));
                    events.push(self.event("response.content_part.done",json!({"item_id":format!("msg_{}",self.id),"output_index":0,"content_index":0,"part":part})));
                    events.push(self.event(
                        "response.output_item.done",
                        json!({"output_index":0,"item":item}),
                    ));
                }
                events.push(self.event(&format!("response.{status}"), json!({"response":value})));
                Ok(events)
            }
        }
    }
}
async fn accepted(
    client: &mut RuntimeClient,
    request: proto::GenerateRequest,
) -> Result<RuntimeGeneration, tonic::Status> {
    let deadline = tokio::time::Instant::now() + Duration::from_secs(2);
    for attempt in 0..3 {
        let result = tokio::time::timeout_at(deadline, client.generate(request.clone()))
            .await
            .map_err(|_| tonic::Status::deadline_exceeded("dispatch_outcome_unknown"))?;
        match result {
            Ok(stream) => return Ok(stream),
            Err(e) => {
                let safe = e
                    .metadata()
                    .get("x-leleka-accepted")
                    .and_then(|v| v.to_str().ok())
                    == Some("false")
                    && matches!(
                        e.code(),
                        tonic::Code::ResourceExhausted | tonic::Code::Unavailable
                    );
                if !safe || attempt == 2 {
                    return Err(e);
                }
                tokio::time::sleep(Duration::from_millis(50)).await;
            }
        }
    }
    Err(tonic::Status::unavailable("dispatch_refused"))
}
async fn responses(State(r): State<Registry>, h: HeaderMap, body: Bytes) -> Response {
    if !r.authorized(&h) {
        return error(StatusCode::UNAUTHORIZED, "unauthorized");
    }
    let v: Value = match serde_json::from_slice(&body) {
        Ok(v) => v,
        Err(_) => return error(StatusCode::BAD_REQUEST, "invalid_json"),
    };
    let Some(model) = v.get("model").and_then(Value::as_str) else {
        return error(StatusCode::BAD_REQUEST, "model_required");
    };
    let Some(index) = r.0.peers.iter().position(|p| p.config.id == model) else {
        return match &r.0.fallback {
            Some(g) => g.dispatch(h, body).await,
            None => error(StatusCode::NOT_FOUND, "unknown_model"),
        };
    };
    if r.0.experimental_native_tools && needs_tool_adapter(&v) {
        return tool_responses(r, index, v).await;
    }
    let (prompt, cap, sampling) = match render(&v) {
        Ok(v) => v,
        Err(e) => return error(StatusCode::BAD_REQUEST, e),
    };
    let Some((mut client, snapshot)) = r.observe(index).await else {
        return error(StatusCode::SERVICE_UNAVAILABLE, "runtime_unavailable");
    };
    let Some(loaded) = snapshot.loaded.filter(|_| snapshot.model_ready) else {
        return error(StatusCode::SERVICE_UNAVAILABLE, "model_not_ready");
    };
    let request_id = uuid::Uuid::new_v4().to_string();
    let mut generate = proto::GenerateRequest {
        request_id: request_id.clone(),
        expected_epoch: snapshot.epoch,
        handle: loaded.handle,
        prompt,
        max_output_tokens: cap,
        ..Default::default()
    };
    crate::runtime_sampling::apply(&mut generate, &sampling);
    let stream = match accepted(&mut client, generate).await {
        Ok(s) => s,
        Err(_) => return error(StatusCode::BAD_GATEWAY, "runtime_dispatch_failed"),
    };
    let mut trace = Trace {
        id: format!("resp_{}", request_id.replace('-', "")),
        model: model.to_owned(),
        text: String::new(),
        usage: proto::Usage::default(),
        sequence: 0,
    };
    if v.get("stream") == Some(&Value::Bool(true)) {
        let output = async_stream::stream! {
            for event in trace.beginning(){yield Ok::<Bytes,std::io::Error>(event);}
            let mut stream=stream;
            loop {match tokio::time::timeout(Duration::from_secs(3600),stream.message()).await {
                Ok(Ok(Some(frame)))=>{let terminal=matches!(frame.payload,Some(proto::generation_frame::Payload::Terminal(_)));match trace.frame(frame){Ok(events)=>for event in events{yield Ok(event);},Err(_)=>{yield Ok(trace.interrupted());break;}}if terminal{break;}},
                _=>{yield Ok(trace.interrupted());break;}
            }}
        };
        let mut response = Body::from_stream(output).into_response();
        response
            .headers_mut()
            .insert("content-type", "text/event-stream".parse().unwrap());
        response
            .headers_mut()
            .insert("cache-control", "no-store".parse().unwrap());
        response
    } else {
        let mut stream = stream;
        let mut terminal = None;
        loop {
            match tokio::time::timeout(Duration::from_secs(3600), stream.message()).await {
                Ok(Ok(Some(frame))) => {
                    if let Some(proto::generation_frame::Payload::Terminal(t)) = &frame.payload {
                        terminal = Some(t.clone());
                    }
                    if trace.frame(frame).is_err() {
                        return error(StatusCode::BAD_GATEWAY, "runtime_protocol_failed");
                    }
                }
                Ok(Ok(None)) => break,
                _ => return error(StatusCode::BAD_GATEWAY, "runtime_interrupted"),
            }
        }
        let Some(t) = terminal else {
            return error(StatusCode::BAD_GATEWAY, "runtime_missing_terminal");
        };
        if t.state != 1 {
            return error(StatusCode::BAD_GATEWAY, "runtime_generation_failed");
        }
        Json(response_value(
            &trace.id,
            &trace.model,
            &trace.text,
            if t.reason == "length" {
                "incomplete"
            } else {
                "completed"
            },
            &trace.usage,
        ))
        .into_response()
    }
}

fn needs_tool_adapter(value: &Value) -> bool {
    value
        .get("tools")
        .is_some_and(|tools| !tools.as_array().is_some_and(Vec::is_empty))
        || value.get("tool_choice").is_some()
        || value.get("parallel_tool_calls").is_some()
        || value
            .get("input")
            .and_then(Value::as_array)
            .is_some_and(|items| {
                items.iter().any(|item| {
                    matches!(
                        item.get("type").and_then(Value::as_str),
                        Some(
                            "function_call"
                                | "function_call_output"
                                | "custom_tool_call"
                                | "custom_tool_call_output"
                        )
                    )
                })
            })
}

async fn buffered_tool_generation(
    mut stream: RuntimeGeneration,
) -> Result<(String, proto::Usage, String), &'static str> {
    let mut text = String::new();
    loop {
        let frame = tokio::time::timeout(Duration::from_secs(3600), stream.message())
            .await
            .map_err(|_| "runtime_interrupted")?
            .map_err(|_| "runtime_protocol_failed")?
            .ok_or("runtime_missing_terminal")?;
        match frame.payload.ok_or("runtime_protocol_failed")? {
            proto::generation_frame::Payload::Accepted(_) => {}
            proto::generation_frame::Payload::Text(delta) => {
                if delta.text.len() > (8 * 1024 * 1024_usize).saturating_sub(text.len()) {
                    return Err("tool_output_limit");
                }
                text.push_str(&delta.text);
            }
            proto::generation_frame::Payload::Usage(_) => {}
            proto::generation_frame::Payload::Tool(_) => return Err("runtime_protocol_failed"),
            proto::generation_frame::Payload::Terminal(terminal) => {
                // RuntimeGeneration verifies actual HTTP2 EOF before returning
                // this terminal. Unknown accepted transport is never retried.
                if terminal.state != 1 {
                    return Err("runtime_generation_failed");
                }
                if !matches!(terminal.reason.as_str(), "stop" | "length") {
                    return Err("runtime_protocol_failed");
                }
                return Ok((
                    text,
                    terminal.usage.ok_or("runtime_protocol_failed")?,
                    terminal.reason,
                ));
            }
        }
    }
}

async fn validated_tool_generation(
    registry: Registry,
    index: usize,
    plan: crate::runtime_tools::ToolPlan,
    initial_request: proto::GenerateRequest,
    initial_stream: RuntimeGeneration,
    mode_identity_digest: String,
) -> Result<
    (
        Vec<crate::runtime_tools::ValidatedSegment>,
        proto::Usage,
        String,
    ),
    &'static str,
> {
    let mut stream = initial_stream;
    let mut actual_usage = proto::Usage::default();
    for attempt in 0..2 {
        let (raw, usage, reason) = buffered_tool_generation(stream).await?;
        if usage.reused_input_tokens > usage.input_tokens {
            return Err("runtime_protocol_failed");
        }
        actual_usage.input_tokens = actual_usage
            .input_tokens
            .checked_add(usage.input_tokens)
            .ok_or("runtime_protocol_failed")?;
        actual_usage.output_tokens = actual_usage
            .output_tokens
            .checked_add(usage.output_tokens)
            .ok_or("runtime_protocol_failed")?;
        actual_usage.reused_input_tokens = actual_usage
            .reused_input_tokens
            .checked_add(usage.reused_input_tokens)
            .ok_or("runtime_protocol_failed")?;
        actual_usage
            .input_tokens
            .checked_add(actual_usage.output_tokens)
            .ok_or("runtime_protocol_failed")?;
        if let Ok(segments) = plan.policy.parse_output(&raw) {
            return Ok((segments, actual_usage, reason));
        }
        if attempt != 0 {
            return Err("tool_retry_exhausted");
        }
        // The previous operation completed and EOF was verified; none of its
        // text/calls was published. This is a new model attempt, not a replay
        // of an uncertain accepted request or any external tool action.
        let (mut client, snapshot) = registry.observe(index).await.ok_or("runtime_interrupted")?;
        let loaded = snapshot
            .loaded
            .filter(|_| snapshot.model_ready)
            .ok_or("runtime_interrupted")?;
        if snapshot.epoch != initial_request.expected_epoch
            || loaded.handle != initial_request.handle
            || loaded.mode_identity_digest != mode_identity_digest
        {
            return Err("runtime_interrupted");
        }
        let mut request = initial_request.clone();
        request.request_id = uuid::Uuid::new_v4().to_string();
        stream = accepted(&mut client, request)
            .await
            .map_err(|_| "runtime_interrupted")?;
    }
    Err("tool_retry_exhausted")
}

async fn tool_responses(registry: Registry, index: usize, value: Value) -> Response {
    let plan = match crate::runtime_tools::prepare(&value) {
        Ok(plan) => plan,
        Err(code) => return error(StatusCode::BAD_REQUEST, code),
    };
    let Some((mut client, snapshot)) = registry.observe(index).await else {
        return error(StatusCode::SERVICE_UNAVAILABLE, "runtime_unavailable");
    };
    let Some(loaded) = snapshot.loaded.filter(|_| snapshot.model_ready) else {
        return error(StatusCode::SERVICE_UNAVAILABLE, "model_not_ready");
    };
    let request_id = uuid::Uuid::new_v4().to_string();
    let mut request = proto::GenerateRequest {
        request_id: request_id.clone(),
        expected_epoch: snapshot.epoch,
        handle: loaded.handle,
        prompt: plan.prompt.clone(),
        max_output_tokens: plan.max_output_tokens,
        ..Default::default()
    };
    crate::runtime_sampling::apply(&mut request, &plan.sampling);
    let stream = match accepted(&mut client, request.clone()).await {
        Ok(stream) => stream,
        Err(_) => return error(StatusCode::BAD_GATEWAY, "runtime_dispatch_failed"),
    };
    let mut publisher = crate::runtime_tool_response::ToolResponse::new(
        format!("resp_{}", request_id.replace('-', "")),
        registry.0.peers[index].config.id.clone(),
    );
    let completion = validated_tool_generation(
        registry,
        index,
        plan,
        request,
        stream,
        loaded.mode_identity_digest,
    );
    if value.get("stream") == Some(&Value::Bool(true)) {
        let output = async_stream::stream! {
            for event in publisher.beginning() { yield Ok::<Bytes, std::io::Error>(event); }
            tokio::pin!(completion);
            let mut keepalive = tokio::time::interval(Duration::from_secs(15));
            keepalive.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
            loop {
                tokio::select! {
                    result = &mut completion => {
                        let events = match result {
                            Ok((segments, usage, reason)) => match publisher.complete(segments, &usage, &reason) {
                                Ok((events, _)) => events,
                                Err(_) => publisher.failed("runtime_tool_output_invalid").0,
                            },
                            Err(code) => publisher.failed(code).0,
                        };
                        for event in events { yield Ok(event); }
                        break;
                    }
                    _ = keepalive.tick() => yield Ok(Bytes::from_static(b": keepalive\n\n")),
                }
            }
        };
        let mut response = Body::from_stream(output).into_response();
        response
            .headers_mut()
            .insert("content-type", "text/event-stream".parse().unwrap());
        response
            .headers_mut()
            .insert("cache-control", "no-store".parse().unwrap());
        response
    } else {
        match completion.await {
            Ok((segments, usage, reason)) => match publisher.complete(segments, &usage, &reason) {
                Ok((_, body)) => Json(body).into_response(),
                Err(_) => (
                    StatusCode::BAD_GATEWAY,
                    Json(publisher.failed("runtime_tool_output_invalid").1),
                )
                    .into_response(),
            },
            Err(code) => (StatusCode::BAD_GATEWAY, Json(publisher.failed(code).1)).into_response(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn runtime_gateway_refuses_tools_state_and_out_of_contract_sampling() {
        for extra in [
            json!({"temperature":2.5}),
            json!({"temperature":0.1234}),
            json!({"top_p":1.5}),
            json!({"top_k":1.5}),
            json!({"seed":-1}),
            json!({"repetition_penalty":0}),
            json!({"stop":["x"]}),
            json!({"tools":[{"type":"function","name":"run"}]}),
            json!({"previous_response_id":"resp_x"}),
            json!({"store":true}),
            json!({"max_output_tokens":0}),
        ] {
            let mut value = json!({"model":"native","input":"hello"});
            value
                .as_object_mut()
                .unwrap()
                .extend(extra.as_object().unwrap().clone());
            assert!(render(&value).is_err());
        }
        let (prompt, limit, greedy) =
            render(&json!({"model":"native","input":"hello","max_output_tokens":2,"store":false}))
                .unwrap();
        assert_eq!(limit, 2);
        assert_eq!(greedy, FixedPoint::default());
        assert!(prompt.ends_with("<|im_start|>assistant\n<think>\n\n</think>\n\n"));
    }
    #[test]
    fn runtime_gateway_forwards_the_full_sampling_contract_to_the_runtime_request() {
        let (_, _, fixed) = render(&json!({
            "model":"native","input":"hello","temperature":0.7,"top_p":0.9,"top_k":40,"min_p":0.05,
            "repetition_penalty":1.1,"frequency_penalty":0.25,"presence_penalty":-0.5,
            "penalty_last_n":128,"seed":42
        }))
        .unwrap();
        let mut request = proto::GenerateRequest::default();
        crate::runtime_sampling::apply(&mut request, &fixed);
        assert_eq!(request.temperature_milli, 700);
        assert_eq!(request.top_p_micro, Some(900_000));
        assert_eq!(request.top_k, Some(40));
        assert_eq!(request.min_p_micro, Some(50_000));
        assert_eq!(request.repetition_penalty_micro, Some(1_100_000));
        assert_eq!(request.frequency_penalty_micro, Some(250_000));
        assert_eq!(request.presence_penalty_micro, Some(-500_000));
        assert_eq!(request.penalty_last_n, Some(128));
        assert_eq!(request.seed, Some(42));
        let backend = crate::runtime_sampling::to_backend(&request).unwrap();
        assert_eq!(backend.top_p_micro, Some(900_000));
        assert_eq!(backend.seed, Some(42));
        request.top_p_micro = Some(1_000_001);
        assert!(crate::runtime_sampling::to_backend(&request).is_err());
    }
    fn trace() -> Trace {
        Trace {
            id: "resp_test".into(),
            model: "native".into(),
            text: String::new(),
            usage: proto::Usage::default(),
            sequence: 0,
        }
    }
    #[test]
    fn runtime_gateway_sse_lifecycle_has_one_terminal_and_ordered_parts() {
        let mut trace = trace();
        let mut events = trace.beginning();
        events.extend(
            trace
                .frame(proto::GenerationFrame {
                    payload: Some(proto::generation_frame::Payload::Text(proto::TextDelta {
                        text: "ok".into(),
                    })),
                    ..Default::default()
                })
                .unwrap(),
        );
        events.extend(
            trace
                .frame(proto::GenerationFrame {
                    payload: Some(proto::generation_frame::Payload::Terminal(
                        proto::Terminal {
                            state: 1,
                            reason: "length".into(),
                            usage: Some(proto::Usage {
                                input_tokens: 3,
                                output_tokens: 2,
                                reused_input_tokens: 0,
                            }),
                            ..Default::default()
                        },
                    )),
                    ..Default::default()
                })
                .unwrap(),
        );
        let parsed = events
            .iter()
            .map(|b| {
                serde_json::from_str::<Value>(
                    std::str::from_utf8(b)
                        .unwrap()
                        .lines()
                        .find_map(|l| l.strip_prefix("data: "))
                        .unwrap(),
                )
                .unwrap()
            })
            .collect::<Vec<_>>();
        let kinds = parsed
            .iter()
            .map(|v| v["type"].as_str().unwrap())
            .collect::<Vec<_>>();
        assert_eq!(
            kinds,
            [
                "response.created",
                "response.in_progress",
                "response.output_item.added",
                "response.content_part.added",
                "response.output_text.delta",
                "response.output_text.done",
                "response.content_part.done",
                "response.output_item.done",
                "response.incomplete"
            ]
        );
        for (i, event) in parsed.iter().enumerate() {
            assert_eq!(event["sequence_number"], i);
        }
        assert_eq!(
            parsed.last().unwrap()["response"]["output"][0]["content"][0]["text"],
            "ok"
        );
        assert_eq!(
            parsed.last().unwrap()["response"]["usage"]["total_tokens"],
            5
        );
    }
    #[test]
    fn runtime_gateway_unadvertised_tool_is_terminal_failure_not_success() {
        let mut trace = trace();
        assert!(
            trace
                .frame(proto::GenerationFrame {
                    payload: Some(proto::generation_frame::Payload::Tool(
                        proto::ToolCallDelta::default()
                    )),
                    ..Default::default()
                })
                .is_err()
        );
        let failure = trace.interrupted();
        assert!(
            std::str::from_utf8(&failure)
                .unwrap()
                .starts_with("event: response.failed\n")
        );
        assert!(
            !std::str::from_utf8(&failure)
                .unwrap()
                .contains("response.completed")
        );
    }
    #[test]
    fn runtime_gateway_terminal_without_advertised_text_finish_is_refused() {
        for reason in ["tool_calls", "unknown", ""] {
            assert!(
                trace()
                    .frame(proto::GenerationFrame {
                        payload: Some(proto::generation_frame::Payload::Terminal(
                            proto::Terminal {
                                state: 1,
                                reason: reason.into(),
                                ..Default::default()
                            }
                        )),
                        ..Default::default()
                    })
                    .is_err()
            );
        }
    }
}
