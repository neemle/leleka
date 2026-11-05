//! Moved out of the parent module by STRA-338: fn load, fn unload, fn operation, fn error, fn models, fn status ....

#[allow(unused_imports)]
use super::*;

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
            data.push(json!({"id":r.0.peers[i].config.id,"object":"model","owned_by":"leleka-runtime","artifact_digest":r.0.peers[i].config.artifact_digest,"mode_identity_digest":loaded.mode_identity_digest}));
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
        states.push(json!({"id":p.config.id,"connected":s.snapshot.is_some(),"epoch":s.snapshot.as_ref().map(|v|&v.epoch),"loaded_handle":s.snapshot.as_ref().and_then(|v|v.loaded.as_ref()).map(|v|&v.handle),"model_ready":s.snapshot.as_ref().is_some_and(|v|v.model_ready),"configuration_action_required":s.blocked}));
    }
    Json(json!({"schema_version":1,"runtimes":states})).into_response()
}
pub(super) fn render(v: &Value) -> Result<(String, u32, FixedPoint), &'static str> {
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
