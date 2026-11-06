//! Moved out of the parent module by STRA-338: fn conclude.

#[allow(unused_imports)]
use super::*;

/// The terminal event of the engine, turned into the single terminal event the HTTP layer needs.
pub(super) async fn conclude(
    command: &mut GenerationCommand,
    status: &RwLock<WorkerStatus>,
    mut buffered: Vec<Event>,
    terminal: api::GenerationTerminal,
    mut state: Conclusion<'_>,
) -> Served {
    let ended = command.request.obs.now();
    let prompt_ms = state
        .first_delta
        .unwrap_or(ended)
        .duration_since(state.started)
        .as_secs_f64()
        * 1000.0;
    let decode_ms = state
        .first_delta
        .map_or(0.0, |at| ended.duration_since(at).as_secs_f64() * 1000.0);
    let make_done = |reported: Option<&api::Usage>, finish: Finish, delivered: u64| {
        let fallback = state.usage.as_ref();
        let generated = reported
            .or(fallback)
            .map_or(delivered, |usage| usage.output_tokens);
        Done {
            generated,
            prompt_tokens: reported
                .or(fallback)
                .map_or(state.counted_input, |usage| usage.input_tokens),
            prompt_ms,
            decode_ms,
            finish,
            drafts_accepted: None,
            drafts_offered: None,
            reused: reported
                .or(fallback)
                .map(|usage| usage.reused_input_tokens.min(usage.input_tokens)),
            expert_hits: None,
            expert_lookups: None,
        }
    };
    let disconnected = matches!(state.cancel, Some(Cancel::Client)) || command.result.is_closed();
    match terminal {
        api::GenerationTerminal::Completed { reason, usage } => {
            match state.cancel.take() {
                Some(Cancel::Failure(message)) => {
                    status.write().await.metrics.fail();
                    fail_command(command, message).await;
                    return Served::Done;
                }
                Some(Cancel::Client) => {
                    let done = make_done(Some(&usage), Finish::Cancel, state.delivered);
                    let _ = finish(command, buffered, done, true, status).await;
                    return Served::Done;
                }
                Some(Cancel::Marker) => {
                    let done = make_done(Some(&usage), Finish::Stop, state.delivered);
                    let _ = finish(command, buffered, done, disconnected, status).await;
                    return Served::Done;
                }
                None => {}
            }
            // The text ended without a marker: whatever was held back was ordinary text.
            let tail = state.stops.finish();
            if !tail.is_empty() {
                match text_tokens(state.tokenizer, &tail) {
                    Ok(ids) => {
                        for id in ids {
                            state.delivered += 1;
                            deliver(command, &mut buffered, Event::Token(id)).await;
                        }
                    }
                    Err(message) => {
                        status.write().await.metrics.fail();
                        fail_command(command, message).await;
                        return Served::Done;
                    }
                }
            }
            if usage.input_tokens != state.counted_input {
                crate::elog!(
                    "the engine counted {} input tokens, the control plane {}",
                    usage.input_tokens,
                    state.counted_input
                );
            }
            let finish_reason = match reason {
                api::FinishReason::Length => Finish::Length,
                // Tool calls are parsed from the text by this server, never taken from the engine.
                api::FinishReason::Stop | api::FinishReason::ToolCalls => Finish::Stop,
            };
            let done = make_done(Some(&usage), finish_reason, state.delivered);
            let _ = finish(command, buffered, done, disconnected, status).await;
            Served::Done
        }
        api::GenerationTerminal::Cancelled => {
            match state.cancel.take() {
                Some(Cancel::Marker) => {
                    let done = make_done(None, Finish::Stop, state.delivered);
                    let _ = finish(command, buffered, done, disconnected, status).await;
                }
                Some(Cancel::Client) => {
                    let done = make_done(None, Finish::Cancel, state.delivered);
                    let _ = finish(command, buffered, done, true, status).await;
                }
                Some(Cancel::Failure(message)) => {
                    status.write().await.metrics.fail();
                    fail_command(command, message).await;
                }
                None => {
                    status.write().await.metrics.fail();
                    fail_command(
                        command,
                        "the engine cancelled the generation without a request".to_owned(),
                    )
                    .await;
                }
            }
            Served::Done
        }
        api::GenerationTerminal::Failed { message, code, .. } => {
            status.write().await.metrics.fail();
            let message = if message.is_empty() {
                format!("engine generation failed ({code:?})")
            } else {
                message
            };
            fail_command(command, message).await;
            Served::Done
        }
    }
}
