//! Moved out of the parent module by STRA-338: fn response_value, impl Trace, fn accepted, fn responses, fn needs_tool_adapter.

#[allow(unused_imports)]
use super::*;

pub(super) fn response_value(
    id: &str,
    model: &str,
    text: &str,
    status: &str,
    usage: &proto::Usage,
) -> Value {
    json!({"id":id,"object":"response","created_at":std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0,|v|v.as_secs()),"model":model,"status":status,"output":[{"id":format!("msg_{id}"),"type":"message","role":"assistant","status":status,"content":[{"type":"output_text","text":text,"annotations":[]}]}],"usage":{"input_tokens":usage.input_tokens,"output_tokens":usage.output_tokens,"total_tokens":usage.input_tokens.saturating_add(usage.output_tokens),"input_tokens_details":{"cached_tokens":usage.reused_input_tokens}},"error":null,"incomplete_details":if status=="incomplete"{json!({"reason":"max_output_tokens"})}else{Value::Null}})
}
impl Trace {
    pub(super) fn beginning(&mut self) -> Vec<Bytes> {
        let mut initial = response_value(&self.id, &self.model, "", "in_progress", &self.usage);
        initial["output"] = json!([]);
        initial["usage"] = Value::Null;
        let item = json!({"id":format!("msg_{}",self.id),"type":"message","role":"assistant","status":"in_progress","content":[]});
        vec![self.event("response.created",json!({"response":initial})),self.event("response.in_progress",json!({"response":initial})),self.event("response.output_item.added",json!({"output_index":0,"item":item})),self.event("response.content_part.added",json!({"item_id":format!("msg_{}",self.id),"output_index":0,"content_index":0,"part":{"type":"output_text","text":"","annotations":[]}}))]
    }
    pub(super) fn interrupted(&mut self) -> Bytes {
        let mut failed = response_value(&self.id, &self.model, &self.text, "failed", &self.usage);
        failed["error"] = json!({"code":"runtime_interrupted","message":"runtime_interrupted"});
        self.event("response.failed", json!({"response":failed}))
    }
    pub(super) fn event(&mut self, kind: &str, mut value: Value) -> Bytes {
        value["type"] = json!(kind);
        value["sequence_number"] = json!(self.sequence);
        self.sequence += 1;
        Bytes::from(format!("event: {kind}\ndata: {value}\n\n"))
    }
    pub(super) fn frame(
        &mut self,
        frame: proto::GenerationFrame,
    ) -> Result<Vec<Bytes>, &'static str> {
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
pub(super) async fn accepted(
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
pub(super) async fn responses(State(r): State<Registry>, h: HeaderMap, body: Bytes) -> Response {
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

pub(super) fn needs_tool_adapter(value: &Value) -> bool {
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
