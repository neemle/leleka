//! `POST /v1/responses` handler: admission, intake, history lookup, prompt, the engine command and the answer.

#[allow(unused_imports)]
use super::*;

pub async fn create(
    State(state): State<AppState>,
    body: Result<Json<Value>, JsonRejection>,
) -> Response {
    let mut request = match parse_request(&state, body) {
        Ok(request) => request,
        Err(error) => return *error,
    };
    if let Err(response) = crate::server_api::ensure_loaded(&state).await {
        return *response;
    }
    if state.engine.worker.read().await.state != WorkerState::Ready {
        return api_error(
            StatusCode::SERVICE_UNAVAILABLE,
            "server_error",
            "worker_not_ready",
            None,
            "the Strata worker is not ready",
        );
    }
    // The engine's memory governor says the host is at its hard floor: refuse now, with Retry-After, instead of queueing
    // work that would push it into swap or the OOM killer (`docs/memory-safety.md`).
    if let Some(closed) = state.model.memory.closed() {
        return crate::memory_view::refusal_response(closed.retry_after_secs, &closed.reason);
    }
    let (Some(tokenizer), Some(engine)) = (&state.model.tokenizer, &state.engine.client) else {
        return api_error(
            StatusCode::NOT_IMPLEMENTED,
            "server_error",
            "inference_adapter_missing",
            None,
            "configure tokenizer_dir to enable the text inference preview",
        );
    };
    if let Err((param, message)) = validate_live_subset(&request) {
        return api_error(
            StatusCode::NOT_IMPLEMENTED,
            "invalid_request_error",
            "unsupported_live_feature",
            Some(param),
            message,
        );
    }
    if tokenizer.family() == Family::GptOss {
        // The gpt-oss CPU worker's `GEN` line takes temperature, top_p and seed only. An explicit request for a
        // sampler it does not have is a client error; defaults from the config or the shared settings are dropped.
        if let Some(param) = unsupported_gptoss_sampling(&request.sampling()) {
            return api_error(
                StatusCode::BAD_REQUEST,
                "invalid_request_error",
                "unsupported_parameter",
                Some(param),
                "the gpt-oss family supports temperature, top_p and seed only",
            );
        }
    }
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
    let Prepared {
        token_ids,
        prompt_text,
        embeddings,
        keep,
    } = match prepare_input_tokens(&state, &mut request, tokenizer.clone(), true).await {
        Ok(prepared) => prepared,
        Err(error) => return *error,
    };
    let (max_context, output_cap, text_level_engine) = {
        let worker = state.engine.worker.read().await;
        (
            worker.max_context,
            worker.output_cap.unwrap_or(u32::MAX),
            worker.text_level_engine,
        )
    };
    // The worker refuses `prompt + max_new + 8 > context` and an output budget above the runtime's cap, but only after the
    // request was queued, as a 502. These are client errors: answer them here, as 400, before anything is queued.
    let prompt_tokens = token_ids.len();
    let remaining = max_context
        .map(|context| {
            context
                .saturating_sub(prompt_tokens)
                .saturating_sub(CONTEXT_MARGIN_TOKENS)
                .min(u32::MAX as usize) as u32
        })
        .unwrap_or(32768);
    if let Some(context) = max_context
        && (remaining == 0
            || request
                .max_output_tokens
                .is_some_and(|new| u64::from(new) > u64::from(remaining)))
    {
        return api_error(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            "context_length_exceeded",
            Some("input"),
            &format!(
                "the prompt has {prompt_tokens} tokens and the output budget is {}; the model's context is {context} tokens                  (prompt + output budget + {CONTEXT_MARGIN_TOKENS} tokens of margin must fit)",
                request
                    .max_output_tokens
                    .map_or_else(|| "unset".to_owned(), |n| n.to_string()),
            ),
        );
    }
    if request
        .max_output_tokens
        .is_some_and(|new| new > output_cap)
    {
        return api_error(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            "invalid_output_limit",
            Some("max_output_tokens"),
            &format!(
                "max_output_tokens {} exceeds the runtime's limit of {output_cap}",
                request.max_output_tokens.unwrap_or_default()
            ),
        );
    }
    let generate = Generate {
        token_ids,
        max_new: request
            .max_output_tokens
            .unwrap_or(32768.min(remaining).min(output_cap).max(1)),
        sampling: request.sampling(),
        tune: request.strata_tune.map(Into::into),
        cvec: request.experimental_speed_projection,
        embeddings,
        keep,
        reasoning: reasoning_plan(&request, &state, tokenizer),
        prompt_text,
        obs: {
            let obs = crate::request_log::ObsHandle::current();
            obs.set_stream(request.stream);
            obs
        },
    };
    if text_level_engine {
        // What the text-level engine contract cannot carry is the client's error to hear about now, not a 502 after queueing.
        let unsupported = if generate.reasoning.is_some() {
            Some((
                "reasoning_budget_tokens",
                "reasoning_budget_tokens needs token-level continuation, which the text-level engine contract does not provide",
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
        };
        if let Some((param, message)) = unsupported {
            return api_error(
                StatusCode::BAD_REQUEST,
                "invalid_request_error",
                "unsupported_request_field",
                Some(param),
                message,
            );
        }
        // The text contract carries sampling as thousandths / millionths; anything finer cannot be served as asked.
        if let Err(error) = leleka_serving_policy::fixed::to_fixed_point(&generate.sampling) {
            return api_error(
                StatusCode::BAD_REQUEST,
                "invalid_request_error",
                "invalid_sampling_precision",
                None,
                &format!("sampling: {error}"),
            );
        }
    }
    if request.stream {
        let (events, received) = mpsc::channel(16);
        let enqueue_span = crate::stage_trace::span("enqueue");
        let enqueued = engine
            .submit(
                GenerationCommand {
                    queue: None,
                    activity: Some(state.lifecycle.generation()),
                    request: generate,
                    result: GenerationResult::Streaming(events),
                },
                state.engine.queue_timeout,
            )
            .await;
        drop(enqueue_span);
        if let Err(error) = enqueued {
            return queue_error(error);
        }
        return stream_live_text(
            request,
            tokenizer.clone(),
            received,
            StreamEnv {
                store: Some(state.services.responses.clone()),
                clock: state.services.clock.clone(),
            },
        );
    }
    let (result, received) = oneshot::channel();
    let command = GenerationCommand {
        queue: None,
        activity: Some(state.lifecycle.generation()),
        request: generate,
        result: GenerationResult::Buffered(result),
    };
    if let Err(error) = engine.submit(command, state.engine.queue_timeout).await {
        return queue_error(error);
    }
    let events = match received.await {
        Ok(Ok(events)) => events,
        Ok(Err(message)) => {
            if let Some(retry_after) = crate::memory_view::parse_refusal(&message) {
                return crate::memory_view::refusal_response(retry_after, &message);
            }
            log_generation_failure(&message);
            return api_error(
                StatusCode::BAD_GATEWAY,
                "server_error",
                "generation_failed",
                None,
                &message,
            );
        }
        Err(_) => {
            return api_error(
                StatusCode::SERVICE_UNAVAILABLE,
                "server_error",
                "worker_not_ready",
                None,
                "the Strata worker stopped before completing the request",
            );
        }
    };
    let Some(Event::Done(done)) = events.last() else {
        return api_error(
            StatusCode::BAD_GATEWAY,
            "server_error",
            "missing_terminal_event",
            None,
            "the Strata worker did not report DONE",
        );
    };
    if done.finish == Finish::Cancel {
        return api_error(
            StatusCode::BAD_GATEWAY,
            "server_error",
            "unsupported_finish",
            None,
            "the text inference preview requires a stop finish",
        );
    }
    let output_ids = events
        .iter()
        .filter_map(|event| match event {
            Event::Token(id) => Some(*id),
            _ => None,
        })
        .collect::<Vec<_>>();
    let terminal = tokenizer.terminal_ids();
    let output_ids = output_ids
        .split(|id| terminal.contains(id))
        .next()
        .unwrap_or(&[])
        .to_vec();
    let tokenizer_for_decode = tokenizer.clone();
    let thinking = reasoning_enabled(&request, tokenizer.family());
    let finish = done.finish;
    let flat_tools = flat_tools(&request);
    let output = match tokio::task::spawn_blocking(move || {
        decode_generation_with(
            tokenizer_for_decode.as_ref(),
            &output_ids,
            thinking,
            finish,
            &flat_tools,
        )
    })
    .await
    {
        Ok(Ok(text)) => text,
        Ok(Err(message)) => {
            return api_error(
                StatusCode::BAD_GATEWAY,
                "server_error",
                "detokenization_failed",
                None,
                &message,
            );
        }
        Err(error) => {
            return api_error(
                StatusCode::INTERNAL_SERVER_ERROR,
                "server_error",
                "detokenization_failed",
                None,
                &error.to_string(),
            );
        }
    };
    let now = state.services.clock.unix_time();
    let id = format!(
        "resp_{:x}_{:x}",
        now.as_nanos(),
        NEXT_RESPONSE_ID.fetch_add(1, Ordering::Relaxed)
    );
    let debug_copy = debug_failed_output().then(|| {
        format!(
            "reasoning={:?} answer={:?}",
            output.reasoning.as_ref().map(|(text, _)| text),
            output.answer
        )
    });
    let (items, reasoning_tokens) =
        match decoded_items(&request, output, &id, finish != Finish::Length) {
            Ok(items) => items,
            Err(message) => {
                log_generation_failure(&message);
                if let Some(text) = &debug_copy {
                    crate::elog!("failed output (STRATA_DEBUG_FAILED_OUTPUT): {text:?}");
                }
                return api_error(
                    StatusCode::BAD_GATEWAY,
                    "server_error",
                    "tool_call_parse_failed",
                    None,
                    &message,
                );
            }
        };
    let usage = Usage {
        input_tokens: done.prompt_tokens,
        output_tokens: done.generated,
        // Counted from the ids that were decoded; a text-level engine reports its own total, which
        // this count must never exceed (equal on the stdio wire, where each id is one T line).
        reasoning_tokens: reasoning_tokens.min(done.generated),
        cached_tokens: done.reused.unwrap_or(0),
    };
    match ResponseTrace::build_with_terminal(
        &request,
        &items,
        usage,
        &id,
        now.as_secs(),
        now.as_secs(),
        done.finish == Finish::Length,
    ) {
        Ok(trace) => {
            if request.store != Some(false)
                && let Err(message) = state
                    .services
                    .responses
                    .insert(&id, &request.model, &request.input, &trace.response)
                    .await
            {
                return api_error(
                    StatusCode::INSUFFICIENT_STORAGE,
                    "server_error",
                    "response_storage_failed",
                    None,
                    message,
                );
            }
            Json(trace.response).into_response()
        }
        Err(message) => api_error(
            StatusCode::BAD_GATEWAY,
            "server_error",
            "response_assembly_failed",
            None,
            &message,
        ),
    }
}
