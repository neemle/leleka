//! Moved out of the parent module by STRA-338: fn buffered_tool_generation, fn validated_tool_generation, fn tool_responses.

#[allow(unused_imports)]
use super::*;

pub(super) async fn buffered_tool_generation(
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

pub(super) async fn validated_tool_generation(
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

pub(super) async fn tool_responses(registry: Registry, index: usize, value: Value) -> Response {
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
