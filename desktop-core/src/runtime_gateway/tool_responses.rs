//! The tool-call path of the runtime gateway: a generation is read to its end (text, usage, terminal), validated as
//! tool calls, retried once when nothing of it was published, and answered as one JSON body or one event stream.
//! Separate from the text path because tool output must be complete and valid before any of it is shown to the client.
// The error value is the finished HTTP response: it is returned as it is, so it is large by design.
#![allow(clippy::result_large_err)]

use super::{
    Body, Bytes, Duration, IntoResponse, Json, Registry, Response, RuntimeGeneration, StatusCode, Value, accepted,
    error, event_stream_response, proto, ready_member,
};

/// What a buffered tool generation yields: the validated segments, the summed usage and the finish reason.
pub(super) type ToolOutcome = Result<
    (
        Vec<crate::runtime_tools::ValidatedSegment>,
        proto::Usage,
        String,
    ),
    &'static str,
>;

pub(super) async fn buffered_tool_generation(
    mut stream: RuntimeGeneration,
) -> Result<(String, proto::Usage, String), &'static str> {
    let mut text = String::new();
    loop {
        match next_tool_payload(&mut stream).await? {
            proto::generation_frame::Payload::Accepted(_) => {}
            proto::generation_frame::Payload::Text(delta) => {
                append_tool_text(&mut text, &delta.text)?
            }
            proto::generation_frame::Payload::Usage(_) => {}
            proto::generation_frame::Payload::Tool(_) => return Err("runtime_protocol_failed"),
            proto::generation_frame::Payload::Terminal(terminal) => {
                return finish_tool_terminal(text, terminal);
            }
        }
    }
}

async fn next_tool_payload(
    stream: &mut RuntimeGeneration,
) -> Result<proto::generation_frame::Payload, &'static str> {
    let frame = tokio::time::timeout(Duration::from_secs(3600), stream.message())
        .await
        .map_err(|_| "runtime_interrupted")?
        .map_err(|_| "runtime_protocol_failed")?
        .ok_or("runtime_missing_terminal")?;
    frame.payload.ok_or("runtime_protocol_failed")
}

fn append_tool_text(text: &mut String, delta: &str) -> Result<(), &'static str> {
    if delta.len() > (8 * 1024 * 1024_usize).saturating_sub(text.len()) {
        return Err("tool_output_limit");
    }
    text.push_str(delta);
    Ok(())
}

fn finish_tool_terminal(
    text: String,
    terminal: proto::Terminal,
) -> Result<(String, proto::Usage, String), &'static str> {
    // RuntimeGeneration verifies actual HTTP2 EOF before returning
    // this terminal. Unknown accepted transport is never retried.
    if terminal.state != 1 {
        return Err("runtime_generation_failed");
    }
    if !matches!(terminal.reason.as_str(), "stop" | "length") {
        return Err("runtime_protocol_failed");
    }
    Ok((
        text,
        terminal.usage.ok_or("runtime_protocol_failed")?,
        terminal.reason,
    ))
}

/// Adds one attempt's usage to the running total; any inconsistency or overflow is a protocol failure.
fn add_usage(total: &mut proto::Usage, usage: &proto::Usage) -> Result<(), &'static str> {
    if usage.reused_input_tokens > usage.input_tokens {
        return Err("runtime_protocol_failed");
    }
    total.input_tokens = total
        .input_tokens
        .checked_add(usage.input_tokens)
        .ok_or("runtime_protocol_failed")?;
    total.output_tokens = total
        .output_tokens
        .checked_add(usage.output_tokens)
        .ok_or("runtime_protocol_failed")?;
    total.reused_input_tokens = total
        .reused_input_tokens
        .checked_add(usage.reused_input_tokens)
        .ok_or("runtime_protocol_failed")?;
    total
        .input_tokens
        .checked_add(total.output_tokens)
        .ok_or("runtime_protocol_failed")?;
    Ok(())
}

pub(super) async fn validated_tool_generation(
    registry: Registry,
    index: usize,
    plan: crate::runtime_tools::ToolPlan,
    dispatch: ToolDispatch,
) -> ToolOutcome {
    let ToolDispatch {
        request: initial_request,
        stream: initial_stream,
        mode_identity_digest,
    } = dispatch;
    let mut stream = initial_stream;
    let mut actual_usage = proto::Usage::default();
    for attempt in 0..2 {
        let (raw, usage, reason) = buffered_tool_generation(stream).await?;
        add_usage(&mut actual_usage, &usage)?;
        if let Ok(segments) = plan.policy.parse_output(&raw) {
            return Ok((segments, actual_usage, reason));
        }
        if attempt != 0 {
            return Err("tool_retry_exhausted");
        }
        stream = retry_stream(&registry, index, &initial_request, &mode_identity_digest).await?;
    }
    Err("tool_retry_exhausted")
}

/// The previous operation completed and EOF was verified; none of its text/calls was published. This is a new
/// model attempt, not a replay of an uncertain accepted request or any external tool action.
async fn retry_stream(
    registry: &Registry,
    index: usize,
    initial_request: &proto::GenerateRequest,
    mode_identity_digest: &str,
) -> Result<RuntimeGeneration, &'static str> {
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
    accepted(&mut client, request)
        .await
        .map_err(|_| "runtime_interrupted")
}

/// A tool request that the runtime accepted: the request as sent, its stream and the mode the model was loaded in.
pub(super) struct ToolDispatch {
    request: proto::GenerateRequest,
    stream: RuntimeGeneration,
    mode_identity_digest: String,
}

async fn dispatch_tool_request(
    registry: &Registry,
    index: usize,
    plan: &crate::runtime_tools::ToolPlan,
) -> Result<ToolDispatch, Response> {
    let (mut client, epoch, loaded) = ready_member(registry, index).await?;
    let mut request = proto::GenerateRequest {
        request_id: uuid::Uuid::new_v4().to_string(),
        expected_epoch: epoch,
        handle: loaded.handle,
        prompt: plan.prompt.clone(),
        max_output_tokens: plan.max_output_tokens,
        ..Default::default()
    };
    crate::runtime_sampling::apply(&mut request, &plan.sampling);
    match accepted(&mut client, request.clone()).await {
        Ok(stream) => Ok(ToolDispatch {
            request,
            stream,
            mode_identity_digest: loaded.mode_identity_digest,
        }),
        Err(_) => Err(error(StatusCode::BAD_GATEWAY, "runtime_dispatch_failed")),
    }
}

pub(super) async fn tool_responses(registry: Registry, index: usize, value: Value) -> Response {
    let plan = match crate::runtime_tools::prepare(&value) {
        Ok(plan) => plan,
        Err(code) => return error(StatusCode::BAD_REQUEST, code),
    };
    let dispatch = match dispatch_tool_request(&registry, index, &plan).await {
        Ok(dispatch) => dispatch,
        Err(response) => return response,
    };
    let publisher = crate::runtime_tool_response::ToolResponse::new(
        format!("resp_{}", dispatch.request.request_id.replace('-', "")),
        registry.0.peers[index].config.id.clone(),
    );
    let completion = validated_tool_generation(registry, index, plan, dispatch);
    if value.get("stream") == Some(&Value::Bool(true)) {
        tool_event_stream(publisher, completion)
    } else {
        tool_json(publisher, completion).await
    }
}

/// The events that close a tool response: the completed one, or the failure the publisher reports.
fn tool_events(
    publisher: &mut crate::runtime_tool_response::ToolResponse,
    result: ToolOutcome,
) -> Vec<Bytes> {
    match result {
        Ok((segments, usage, reason)) => match publisher.complete(segments, &usage, &reason) {
            Ok((events, _)) => events,
            Err(_) => publisher.failed("runtime_tool_output_invalid").0,
        },
        Err(code) => publisher.failed(code).0,
    }
}

fn tool_event_stream<F>(
    mut publisher: crate::runtime_tool_response::ToolResponse,
    completion: F,
) -> Response
where
    F: std::future::Future<Output = ToolOutcome> + Send + 'static,
{
    let output = async_stream::stream! {
        for event in publisher.beginning() { yield Ok::<Bytes, std::io::Error>(event); }
        tokio::pin!(completion);
        let mut keepalive = tokio::time::interval(Duration::from_secs(15));
        keepalive.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
        loop {
            tokio::select! {
                result = &mut completion => {
                    for event in tool_events(&mut publisher, result) { yield Ok(event); }
                    break;
                }
                _ = keepalive.tick() => yield Ok(Bytes::from_static(b": keepalive\n\n")),
            }
        }
    };
    event_stream_response(Body::from_stream(output))
}

async fn tool_json<F>(
    mut publisher: crate::runtime_tool_response::ToolResponse,
    completion: F,
) -> Response
where
    F: std::future::Future<Output = ToolOutcome>,
{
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
