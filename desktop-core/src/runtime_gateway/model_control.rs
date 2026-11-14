//! The model control endpoints of the runtime gateway (load, unload, operation lookup, model catalog, status) and the
//! rendering of a Responses request body into a prompt, output cap and sampling for the runtime. Separate from
//! the response flow because these requests change or report the loaded model rather than generate text.

use super::{
    Bytes, Control, Effort, FixedPoint, HeaderMap, IntoResponse, Json, Message, Registry, Response, Role, State,
    StatusCode, Value, control, control_peer, gateway, json, operation_value, proto, runtime_prompt,
};

pub(super) async fn load(State(r): State<Registry>, h: HeaderMap, body: Bytes) -> Response {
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
    let Some(mode) = explicit_mode(&c) else {
        return error(StatusCode::BAD_REQUEST, "invalid_explicit_mode");
    };
    let (mut client, _) = match control_peer(&r, &c).await {
        Ok(p) => p,
        Err((code, e)) => return error(code, e),
    };
    let model = pinned_descriptor();
    if r.0
        .peers
        .iter()
        .find(|p| p.config.id == c.model)
        .is_none_or(|p| p.config.artifact_digest != model.artifact_digest)
    {
        return error(StatusCode::BAD_REQUEST, "unsupported_model_identity");
    }
    let result = client.load(load_request(&c, model, mode)).await;
    operation_value(&c, result)
}
/// The inference mode a load command names explicitly; `None` for any combination that is not allowed.
fn explicit_mode(c: &Control) -> Option<proto::inference_mode::Selection> {
    Some(match (c.mode.as_deref(), c.profile_id.as_deref()) {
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
        _ => return None,
    })
}
fn pinned_descriptor() -> proto::ModelDescriptor {
    let d = leleka_runtime::backend::pinned_model_descriptor();
    proto::ModelDescriptor {
        family: d.family,
        architecture: d.architecture,
        artifact_digest: d.artifact_digest,
        weight_format: d.weight_format,
    }
}
fn load_request(
    c: &Control,
    model: proto::ModelDescriptor,
    mode: proto::inference_mode::Selection,
) -> proto::LoadRequest {
    proto::LoadRequest {
        operation_id: c.operation_id.clone(),
        expected_epoch: c.epoch.clone(),
        model: Some(model),
        config: Some(proto::LoadConfig {
            version: 1,
            mode: Some(proto::InferenceMode {
                selection: Some(mode),
            }),
            gpu_memory_limit_bytes: None,
            allow_experimental: matches!(c.mode.as_deref(), Some("kar-ple" | "mtp")),
        }),
    }
}
pub(super) async fn unload(State(r): State<Registry>, h: HeaderMap, body: Bytes) -> Response {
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
pub(super) async fn operation(State(r): State<Registry>, h: HeaderMap, body: Bytes) -> Response {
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
pub(super) fn error(code: StatusCode, kind: &str) -> Response {
    (code, Json(json!({"error":{"type":kind,"message":kind}}))).into_response()
}
pub(super) async fn models(State(r): State<Registry>, h: HeaderMap) -> Response {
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
            data.push(json!({
                "id":r.0.peers[i].config.id,
                "object":"model",
                "owned_by":"leleka-runtime",
                "artifact_digest":r.0.peers[i].config.artifact_digest,
                "mode_identity_digest":loaded.mode_identity_digest
            }));
        }
    }
    Json(json!({"object":"list","data":data})).into_response()
}
pub(super) async fn status(State(r): State<Registry>, h: HeaderMap) -> Response {
    if !r.authorized(&h) {
        return error(StatusCode::UNAUTHORIZED, "unauthorized");
    }
    let mut states = Vec::new();
    r.refresh().await;
    for p in &r.0.peers {
        let s = p.state.lock().await;
        states.push(json!({
            "id":p.config.id,
            "connected":s.snapshot.is_some(),
            "epoch":s.snapshot.as_ref().map(|v|&v.epoch),
            "loaded_handle":s.snapshot.as_ref().and_then(|v|v.loaded.as_ref()).map(|v|&v.handle),
            "model_ready":s.snapshot.as_ref().is_some_and(|v|v.model_ready),
            "configuration_action_required":s.blocked
        }));
    }
    Json(json!({"schema_version":1,"runtimes":states})).into_response()
}
type Owned = Vec<(Role, String)>;

pub(super) fn render(v: &Value) -> Result<(String, u32, FixedPoint), &'static str> {
    let o = v.as_object().ok_or("invalid_json")?;
    check_request_fields(o)?;
    if o.get("stream").is_some_and(|v| !v.is_boolean()) {
        return Err("invalid_stream");
    }
    let sampling = crate::runtime_sampling::from_json(o)?;
    let cap = output_cap(o)?;
    let prompt = render_prompt(&collect_messages(o)?)?;
    Ok((prompt, cap as u32, sampling))
}
fn collect_messages(o: &serde_json::Map<String, Value>) -> Result<Owned, &'static str> {
    let mut owned = Vec::new();
    if let Some(s) = o.get("instructions") {
        owned.push((
            Role::System,
            s.as_str().ok_or("invalid_instructions")?.to_owned(),
        ));
    }
    push_input(o.get("input").ok_or("input_required")?, &mut owned)?;
    Ok(owned)
}
fn check_request_fields(o: &serde_json::Map<String, Value>) -> Result<(), &'static str> {
    for (key, value) in o {
        if !field_allowed(key, value) {
            return Err("unsupported_request_field");
        }
    }
    Ok(())
}
fn field_allowed(key: &str, value: &Value) -> bool {
    match key {
        "model" | "input" | "instructions" | "stream" | "max_output_tokens" => true,
        key if leleka_serving_policy::fixed::SAMPLING_KEYS.contains(&key) => true,
        "store" => value == &Value::Bool(false),
        "tools" => value.as_array().is_some_and(Vec::is_empty),
        "text" => value == &json!({"format":{"type":"text"}}),
        _ => false,
    }
}
fn output_cap(o: &serde_json::Map<String, Value>) -> Result<u64, &'static str> {
    let cap = o
        .get("max_output_tokens")
        .map(|v| v.as_u64().ok_or("invalid_output_limit"))
        .transpose()?
        .unwrap_or(256);
    if !(1..=4096).contains(&cap) {
        return Err("invalid_output_limit");
    }
    Ok(cap)
}
fn push_input(input: &Value, owned: &mut Owned) -> Result<(), &'static str> {
    match input {
        Value::String(s) => owned.push((Role::User, s.clone())),
        Value::Array(items) if !items.is_empty() && items.len() <= 1024 => {
            for item in items {
                owned.push(input_item(item)?);
            }
        }
        _ => return Err("invalid_input"),
    }
    Ok(())
}
fn input_item(item: &Value) -> Result<(Role, String), &'static str> {
    let fields = item.as_object().ok_or("invalid_message")?;
    if fields
        .keys()
        .any(|k| !matches!(k.as_str(), "type" | "role" | "content"))
        || fields.get("type").is_some_and(|t| t != "message")
    {
        return Err("unsupported_input_item");
    }
    let role = item_role(item)?;
    let content = match item.get("content").ok_or("content_required")? {
        Value::String(s) => s.clone(),
        Value::Array(parts) => join_parts(parts)?,
        _ => return Err("invalid_content"),
    };
    Ok((role, content))
}
fn item_role(item: &Value) -> Result<Role, &'static str> {
    Ok(match item.get("role").and_then(Value::as_str) {
        Some("system") => Role::System,
        Some("developer") => Role::Developer,
        Some("user") => Role::User,
        Some("assistant") => Role::Assistant,
        _ => return Err("invalid_role"),
    })
}
fn join_parts(parts: &[Value]) -> Result<String, &'static str> {
    let mut s = String::new();
    for part in parts {
        if !matches!(
            part.get("type").and_then(Value::as_str),
            Some("input_text" | "output_text")
        ) || part
            .as_object()
            .is_none_or(|m| m.keys().any(|k| !matches!(k.as_str(), "type" | "text")))
        {
            return Err("unsupported_content");
        }
        s.push_str(
            part.get("text")
                .and_then(Value::as_str)
                .ok_or("invalid_text")?,
        );
    }
    Ok(s)
}
fn render_prompt(owned: &Owned) -> Result<String, &'static str> {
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
    Ok(prompt)
}
