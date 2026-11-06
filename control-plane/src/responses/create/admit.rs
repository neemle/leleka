//! The checks and the preparation in front of the engine command: readiness, the adapters, the features and sampling a
//! family can serve, the context budget and the `Generate` itself.
// The error value is the finished HTTP response: the handler returns it as it is, so it is large by design.
#![allow(clippy::result_large_err)]


use super::*;

pub(super) fn server_refusal(code: &'static str, message: &str, status: StatusCode) -> Response {
    api_error(status, "server_error", code, None, message)
}

/// The worker is loaded and ready, and the memory governor does not say the host is at its hard floor.
pub(super) async fn ensure_ready(state: &AppState) -> Result<(), Response> {
    crate::server_api::ensure_loaded(state)
        .await
        .map_err(|response| *response)?;
    if state.engine.worker.read().await.state != WorkerState::Ready {
        return Err(server_refusal(
            "worker_not_ready",
            "the Strata worker is not ready",
            StatusCode::SERVICE_UNAVAILABLE,
        ));
    }
    // The engine's memory governor says the host is at its hard floor: refuse now, with Retry-After, instead of
    // queueing work that would push it into swap or the OOM killer (`docs/memory-safety.md`).
    if let Some(closed) = state.model.memory.closed() {
        return Err(crate::memory_view::refusal_response(
            closed.retry_after_secs,
            &closed.reason,
        ));
    }
    Ok(())
}

/// The tokenizer and the engine port, both configured.
pub(super) fn inference_adapters(
    state: &AppState,
) -> Result<(&SharedCodec, &crate::ports::engine::SharedEngine), Response> {
    let (Some(tokenizer), Some(engine)) = (&state.model.tokenizer, &state.engine.client) else {
        return Err(server_refusal(
            "inference_adapter_missing",
            "configure tokenizer_dir to enable the text inference preview",
            StatusCode::NOT_IMPLEMENTED,
        ));
    };
    Ok((tokenizer, engine))
}

/// What the live path and the family can serve.
pub(super) fn check_live_features(
    request: &CreateRequest,
    tokenizer: &SharedCodec,
) -> Result<(), Response> {
    if let Err((param, message)) = validate_live_subset(request) {
        return Err(api_error(
            StatusCode::NOT_IMPLEMENTED,
            "invalid_request_error",
            "unsupported_live_feature",
            Some(param),
            message,
        ));
    }
    if tokenizer.family() == Family::GptOss {
        // The gpt-oss CPU worker's `GEN` line takes temperature, top_p and seed only. An explicit request for a
        // sampler it does not have is a client error; defaults from the config or the shared settings are dropped.
        if let Some(param) = unsupported_gptoss_sampling(&request.sampling()) {
            return Err(api_error(
                StatusCode::BAD_REQUEST,
                "invalid_request_error",
                "unsupported_parameter",
                Some(param),
                "the gpt-oss family supports temperature, top_p and seed only",
            ));
        }
    }
    Ok(())
}

/// The server's sampling defaults, minus the samplers the gpt-oss worker does not have.
pub(super) fn apply_sampling_defaults(
    state: &AppState,
    request: &mut CreateRequest,
    tokenizer: &SharedCodec,
) {
    request.apply_defaults(
        &state.services.settings.merged(),
        &state.services.settings.shared(),
    );
    if tokenizer.family() == Family::GptOss {
        request.top_k = None;
        request.min_p = None;
        request.repetition_penalty = None;
        request.frequency_penalty = None;
        request.presence_penalty = None;
        request.penalty_last_n = None;
    }
}

/// What the worker reports about its context and output limits.
pub(super) struct WorkerLimits {
    pub(super) max_context: Option<usize>,
    pub(super) output_cap: u32,
    pub(super) text_level_engine: bool,
}

impl WorkerLimits {
    pub(super) async fn read(state: &AppState) -> Self {
        let worker = state.engine.worker.read().await;
        Self {
            max_context: worker.max_context,
            output_cap: worker.output_cap.unwrap_or(u32::MAX),
            text_level_engine: worker.text_level_engine,
        }
    }
}

/// The tokens left for the answer in the context, or 32768 without a known context.
fn remaining_tokens(max_context: Option<usize>, prompt_tokens: usize) -> u32 {
    max_context
        .map(|context| {
            context
                .saturating_sub(prompt_tokens)
                .saturating_sub(CONTEXT_MARGIN_TOKENS)
                .min(u32::MAX as usize) as u32
        })
        .unwrap_or(32768)
}

fn context_exceeded(request: &CreateRequest, prompt_tokens: usize, context: usize) -> Response {
    let budget = request
        .max_output_tokens
        .map_or_else(|| "unset".to_owned(), |n| n.to_string());
    api_error(
        StatusCode::BAD_REQUEST,
        "invalid_request_error",
        "context_length_exceeded",
        Some("input"),
        &format!(
            concat!(
                "the prompt has {} tokens and the output budget is {}; the model's context is {} tokens",
                "                  (prompt + output budget + {} tokens of margin must fit)"
            ),
            prompt_tokens, budget, context, CONTEXT_MARGIN_TOKENS,
        ),
    )
}

/// The worker refuses `prompt + max_new + 8 > context` and an output budget above the runtime's cap, but only after the
/// request was queued, as a 502. These are client errors: answer them here, as 400, before anything is queued.
/// Returns the tokens that remain for the answer.
pub(super) fn check_context_budget(
    request: &CreateRequest,
    prompt_tokens: usize,
    limits: &WorkerLimits,
) -> Result<u32, Response> {
    let remaining = remaining_tokens(limits.max_context, prompt_tokens);
    if let Some(context) = limits.max_context
        && (remaining == 0
            || request
                .max_output_tokens
                .is_some_and(|new| u64::from(new) > u64::from(remaining)))
    {
        return Err(context_exceeded(request, prompt_tokens, context));
    }
    check_output_cap(request, limits.output_cap)?;
    Ok(remaining)
}

/// An output budget above the runtime's cap is a client error.
fn check_output_cap(request: &CreateRequest, output_cap: u32) -> Result<(), Response> {
    if request
        .max_output_tokens
        .is_some_and(|new| new > output_cap)
    {
        return Err(api_error(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            "invalid_output_limit",
            Some("max_output_tokens"),
            &format!(
                "max_output_tokens {} exceeds the runtime's limit of {output_cap}",
                request.max_output_tokens.unwrap_or_default()
            ),
        ));
    }
    Ok(())
}

/// The engine command's request. `budget` is the worker's limits and the tokens that remain for the answer.
pub(super) fn build_generate(
    state: &AppState,
    request: &CreateRequest,
    tokenizer: &SharedCodec,
    prepared: Prepared,
    budget: (&WorkerLimits, u32),
) -> Generate {
    let (limits, remaining) = budget;
    let Prepared {
        token_ids,
        prompt_text,
        embeddings,
        keep,
    } = prepared;
    Generate {
        token_ids,
        max_new: request
            .max_output_tokens
            .unwrap_or(32768.min(remaining).min(limits.output_cap).max(1)),
        sampling: request.sampling(),
        tune: request.strata_tune.map(Into::into),
        cvec: request.experimental_speed_projection,
        embeddings,
        keep,
        reasoning: reasoning_plan(request, state, tokenizer),
        prompt_text,
        obs: observe_request(request),
    }
}

/// The request-log handle of the current request, told whether the answer is streamed.
fn observe_request(request: &CreateRequest) -> crate::request_log::ObsHandle {
    let obs = crate::request_log::ObsHandle::current();
    obs.set_stream(request.stream);
    obs
}

/// The request field the text-level engine contract cannot carry, with the client's message.
fn unsupported_text_field(generate: &Generate) -> Option<(&'static str, &'static str)> {
    if generate.reasoning.is_some() {
        Some((
            "reasoning_budget_tokens",
            concat!(
                "reasoning_budget_tokens needs token-level continuation, ",
                "which the text-level engine contract does not provide"
            ),
        ))
    } else if generate.tune.is_some() {
        Some((
            "strata_tune",
            "strata_tune is an engine-process setting and is not part of the engine contract",
        ))
    } else if generate.cvec.is_some() {
        Some((
            "experimental_speed_projection",
            "experimental_speed_projection (control vectors) is not part of the engine contract",
        ))
    } else {
        None
    }
}

/// What the text-level engine contract cannot carry is the client's error to hear about now, not a 502 after queueing.
pub(super) fn check_text_level_engine(
    generate: &Generate,
    limits: &WorkerLimits,
) -> Result<(), Response> {
    if !limits.text_level_engine {
        return Ok(());
    }
    if let Some((param, message)) = unsupported_text_field(generate) {
        return Err(api_error(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            "unsupported_request_field",
            Some(param),
            message,
        ));
    }
    // The text contract carries sampling as thousandths / millionths; anything finer cannot be served as asked.
    if let Err(error) = leleka_serving_policy::fixed::to_fixed_point(&generate.sampling) {
        return Err(api_error(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            "invalid_sampling_precision",
            None,
            &format!("sampling: {error}"),
        ));
    }
    Ok(())
}
