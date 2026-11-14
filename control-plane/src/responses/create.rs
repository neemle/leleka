//! `POST /v1/responses` handler: admission, intake, history lookup, prompt, the engine command and the answer.
// The error value is the finished HTTP response: the handler returns it as it is, so it is large by design.
#![allow(clippy::result_large_err)]

use super::{
    AppState, CONTEXT_MARGIN_TOKENS, CreateRequest, Event, Finish, Generate, GenerationCommand, GenerationResult,
    IntoResponse, Json, JsonRejection, NEXT_RESPONSE_ID, Ordering, OutputItem, Prepared, Response, ResponseIdentity,
    ResponseTrace, SharedCodec, State, StatusCode, StreamEnv, Usage, Value, WorkerState, api_error, at_end_plan,
    drop_unsupported_samplers, finish_generation, log_generation_failure, mpsc, oneshot, parse_request,
    prepare_input_tokens, queue_error, reasoning_plan, stream_live_text, unsupported_sampler, validate_live_subset,
};
#[cfg(test)]
use super::{Effort, Map, Message, Role};

mod admit;
mod answer;

use admit::{
    WorkerLimits, apply_sampling_defaults, build_generate, check_context_budget,
    check_live_features, check_text_level_engine, ensure_ready, inference_adapters,
    remaining_tokens,
};
use answer::{finish_buffered, generate_buffered, submit_streaming};

pub async fn create(
    State(state): State<AppState>,
    body: Result<Json<Value>, JsonRejection>,
) -> Response {
    match create_response(&state, body).await {
        Ok(response) | Err(response) => response,
    }
}

/// The stages in order; the first one that refuses ends the request with its answer.
async fn create_response(
    state: &AppState,
    body: Result<Json<Value>, JsonRejection>,
) -> Result<Response, Response> {
    let mut request = parse_request(state, body).map_err(|error| *error)?;
    ensure_ready(state).await?;
    let (tokenizer, engine) = inference_adapters(state)?;
    check_live_features(&request, tokenizer)?;
    apply_sampling_defaults(state, &mut request, tokenizer);
    let prepared = prepare_input_tokens(state, &mut request, tokenizer.clone(), true)
        .await
        .map_err(|error| *error)?;
    let limits = WorkerLimits::read(state).await;
    check_context_budget(&request, prepared.token_ids.len(), &limits)?;
    let remaining = remaining_tokens(limits.max_context, prepared.token_ids.len());
    let generate = build_generate(state, &request, tokenizer, prepared, (&limits, remaining));
    check_text_level_engine(&generate, &limits)?;
    if request.stream {
        return Ok(submit_streaming(state, engine, request, tokenizer, generate).await);
    }
    let events = generate_buffered(state, engine, generate).await?;
    finish_buffered(state, &request, tokenizer, &events).await
}
