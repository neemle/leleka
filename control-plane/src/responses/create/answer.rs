//! The engine command and the answer: submit the generation, then stream it or collect, decode, store and return it.
// The error value is the finished HTTP response: the handler returns it as it is, so it is large by design.
#![allow(clippy::result_large_err)]


use super::*;
use crate::{ports::engine::SharedEngine, wire::Done};

/// Hand the request to the engine and answer with the server-sent events of its tokens.
pub(super) async fn submit_streaming(
    state: &AppState,
    engine: &SharedEngine,
    request: CreateRequest,
    tokenizer: &SharedCodec,
    generate: Generate,
) -> Response {
    let (events, received) = mpsc::channel(16);
    let command = GenerationCommand {
        queue: None,
        activity: Some(state.lifecycle.generation()),
        request: generate,
        result: GenerationResult::Streaming(events),
    };
    let enqueue_span = crate::stage_trace::span("enqueue");
    let enqueued = engine.submit(command, state.engine.queue_timeout).await;
    drop(enqueue_span);
    if let Err(error) = enqueued {
        return queue_error(error);
    }
    stream_live_text(
        request,
        tokenizer.clone(),
        received,
        StreamEnv {
            store: Some(state.services.responses.clone()),
            clock: state.services.clock.clone(),
        },
    )
}

/// The worker failed the request: a memory refusal keeps its Retry-After, anything else is a 502.
fn generation_failed(message: &str) -> Response {
    if let Some(retry_after) = crate::memory_view::parse_refusal(message) {
        return crate::memory_view::refusal_response(retry_after, message);
    }
    log_generation_failure(message);
    api_error(
        StatusCode::BAD_GATEWAY,
        "server_error",
        "generation_failed",
        None,
        message,
    )
}

/// Hand the request to the engine and wait for all of its events.
pub(super) async fn generate_buffered(
    state: &AppState,
    engine: &SharedEngine,
    generate: Generate,
) -> Result<Vec<Event>, Response> {
    let (result, received) = oneshot::channel();
    let command = GenerationCommand {
        queue: None,
        activity: Some(state.lifecycle.generation()),
        request: generate,
        result: GenerationResult::Buffered(result),
    };
    engine
        .submit(command, state.engine.queue_timeout)
        .await
        .map_err(queue_error)?;
    match received.await {
        Ok(Ok(events)) => Ok(events),
        Ok(Err(message)) => Err(generation_failed(&message)),
        Err(_) => Err(api_error(
            StatusCode::SERVICE_UNAVAILABLE,
            "server_error",
            "worker_not_ready",
            None,
            "the Strata worker stopped before completing the request",
        )),
    }
}

/// The `DONE` event the stream ends with, and it is not a cancel.
fn terminal_done(events: &[Event]) -> Result<&Done, Response> {
    let Some(Event::Done(done)) = events.last() else {
        return Err(api_error(
            StatusCode::BAD_GATEWAY,
            "server_error",
            "missing_terminal_event",
            None,
            "the Strata worker did not report DONE",
        ));
    };
    if done.finish == Finish::Cancel {
        return Err(api_error(
            StatusCode::BAD_GATEWAY,
            "server_error",
            "unsupported_finish",
            None,
            "the text inference preview requires a stop finish",
        ));
    }
    Ok(done)
}

/// The generated token ids up to the first terminal id.
fn generated_ids(events: &[Event], tokenizer: &SharedCodec) -> Vec<u32> {
    let output_ids = events
        .iter()
        .filter_map(|event| match event {
            Event::Token(id) => Some(*id),
            _ => None,
        })
        .collect::<Vec<_>>();
    let terminal = tokenizer.terminal_ids();
    output_ids
        .split(|id| terminal.contains(id))
        .next()
        .unwrap_or(&[])
        .to_vec()
}

fn detokenization_failed(status: StatusCode, message: &str) -> Response {
    api_error(
        status,
        "server_error",
        "detokenization_failed",
        None,
        message,
    )
}

/// The ids as reasoning, answer and tool calls, decoded off the async threads.
async fn decode_output(
    request: &CreateRequest,
    tokenizer: &SharedCodec,
    output_ids: Vec<u32>,
    finish: Finish,
) -> Result<DecodedGeneration, Response> {
    let tokenizer_for_decode = tokenizer.clone();
    let thinking = reasoning_enabled(request, tokenizer.family());
    let flat_tools = flat_tools(request);
    let decoded = tokio::task::spawn_blocking(move || {
        decode_generation_with(
            tokenizer_for_decode.as_ref(),
            &output_ids,
            thinking,
            finish,
            &flat_tools,
        )
    })
    .await;
    match decoded {
        Ok(Ok(text)) => Ok(text),
        Ok(Err(message)) => Err(detokenization_failed(StatusCode::BAD_GATEWAY, &message)),
        Err(error) => Err(detokenization_failed(
            StatusCode::INTERNAL_SERVER_ERROR,
            &error.to_string(),
        )),
    }
}

/// The output items of the decoded generation; a parse failure is a 502 with the debug copy logged on request.
fn output_items(
    request: &CreateRequest,
    output: DecodedGeneration,
    id: &str,
    finish: Finish,
) -> Result<(Vec<OutputItem>, u64), Response> {
    let debug_copy = debug_failed_output().then(|| {
        format!(
            "reasoning={:?} answer={:?}",
            output.reasoning.as_ref().map(|(text, _)| text),
            output.answer
        )
    });
    decoded_items(request, output, id, finish != Finish::Length).map_err(|message| {
        log_generation_failure(&message);
        if let Some(text) = &debug_copy {
            crate::elog!("failed output (STRATA_DEBUG_FAILED_OUTPUT): {text:?}");
        }
        api_error(
            StatusCode::BAD_GATEWAY,
            "server_error",
            "tool_call_parse_failed",
            None,
            &message,
        )
    })
}

/// Remember the response unless the request asked not to.
async fn store_response(
    state: &AppState,
    request: &CreateRequest,
    id: &str,
    response: &Value,
) -> Result<(), Response> {
    if request.store != Some(false)
        && let Err(message) = state
            .services
            .responses
            .insert(id, &request.model, &request.input, response)
            .await
    {
        return Err(api_error(
            StatusCode::INSUFFICIENT_STORAGE,
            "server_error",
            "response_storage_failed",
            None,
            message,
        ));
    }
    Ok(())
}

fn response_usage(done: &Done, reasoning_tokens: u64) -> Usage {
    Usage {
        input_tokens: done.prompt_tokens,
        output_tokens: done.generated,
        // Counted from the ids that were decoded; a text-level engine reports its own total, which
        // this count must never exceed (equal on the stdio wire, where each id is one T line).
        reasoning_tokens: reasoning_tokens.min(done.generated),
        cached_tokens: done.reused.unwrap_or(0),
    }
}

/// The response trace; `when` is the created/completed second and whether the output was cut by the length limit.
fn assemble_trace(
    request: &CreateRequest,
    items: &[OutputItem],
    usage: Usage,
    id: &str,
    when: (u64, bool),
) -> Result<ResponseTrace, Response> {
    let (secs, length) = when;
    ResponseTrace::build_with_terminal(request, items, usage, id, secs, secs, length).map_err(
        |message| {
            api_error(
                StatusCode::BAD_GATEWAY,
                "server_error",
                "response_assembly_failed",
                None,
                &message,
            )
        },
    )
}

/// Decode the events of a finished generation, store the response and answer with it.
pub(super) async fn finish_buffered(
    state: &AppState,
    request: &CreateRequest,
    tokenizer: &SharedCodec,
    events: &[Event],
) -> Result<Response, Response> {
    let done = terminal_done(events)?;
    let output_ids = generated_ids(events, tokenizer);
    let finish = done.finish;
    let output = decode_output(request, tokenizer, output_ids, finish).await?;
    let now = state.services.clock.unix_time();
    let id = format!(
        "resp_{:x}_{:x}",
        now.as_nanos(),
        NEXT_RESPONSE_ID.fetch_add(1, Ordering::Relaxed)
    );
    let (items, reasoning_tokens) = output_items(request, output, &id, finish)?;
    let usage = response_usage(done, reasoning_tokens);
    let secs = now.as_secs();
    let trace = assemble_trace(
        request,
        &items,
        usage,
        &id,
        (secs, done.finish == Finish::Length),
    )?;
    store_response(state, request, &id, &trace.response).await?;
    Ok(Json(trace.response).into_response())
}
