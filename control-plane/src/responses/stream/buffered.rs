//! Buffered streaming for structured output and reasoning (moved from responses.rs, STRA-338 S6).

use super::*;

pub(in crate::responses) fn stream_live_buffered(
    request: CreateRequest,
    tokenizer: Arc<dyn TextCodec>,
    mut source: mpsc::Receiver<Result<Event, String>>,
    history: Option<Arc<RwLock<ResponseHistory>>>,
) -> Response {
    let now = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default();
    let id = format!(
        "resp_{:x}_{:x}",
        now.as_nanos(),
        NEXT_RESPONSE_ID.fetch_add(1, Ordering::Relaxed)
    );
    let created_at = now.as_secs();
    let thinking = reasoning_enabled(&request, tokenizer.family());
    let initial_item = if thinking {
        OutputItem::Reasoning {
            deltas: vec![],
            complete: false,
        }
    } else {
        OutputItem::Text { deltas: vec![] }
    };
    let reasoning_id = format!("rs_{}_0", &id[5..]);
    // An incomplete trace permits empty text; only its in-progress envelope
    // is sent here. Completed output is validated separately below.
    let initial = ResponseTrace::build_with_terminal(
        &request,
        &[initial_item],
        Usage {
            input_tokens: 0,
            output_tokens: 0,
            reasoning_tokens: 0,
            cached_tokens: 0,
        },
        &id,
        created_at,
        created_at,
        true,
    )
    .expect("validated structured request has a valid initial envelope");
    let pending = initial.events[0]["response"].clone();
    let (sender, receiver) = mpsc::channel(16);
    tokio::spawn(async move {
        let mut sequence = 0;
        for event in initial
            .events
            .into_iter()
            .take(if thinking { 4 } else { 2 })
        {
            if sender.send(event).await.is_err() {
                return;
            }
            sequence += 1;
        }
        let terminal = tokenizer.terminal_ids();
        let mut decoder = tokenizer.decoder();
        let mut reasoning_stream = ReasoningStream::default();
        let mut tokens = Vec::new();
        let mut ended = false;
        let mut done = None;
        let mut failure = None;
        while let Some(event) = tokio::select! {
            biased;
            _ = sender.closed() => return,
            event = source.recv() => event,
        } {
            match event {
                Ok(Event::Token(token)) if !ended => {
                    if terminal.contains(&token) {
                        ended = true;
                    } else {
                        if thinking {
                            let bytes = match decoder.push(token) {
                                Ok(bytes) => bytes,
                                Err(error) => {
                                    failure = Some(error);
                                    break;
                                }
                            };
                            let delta = reasoning_stream.push(&bytes);
                            if !delta.is_empty() && !send_stream_event(&sender, &mut sequence, "response.reasoning_text.delta", json!({"response_id":id,"item_id":reasoning_id,"output_index":0,"content_index":0,"delta":delta})).await { return; }
                        }
                        tokens.push(token);
                    }
                }
                Ok(Event::Done(value)) => {
                    done = Some(value);
                    break;
                }
                Ok(Event::Error(message)) | Err(message) => {
                    failure = Some(message);
                    break;
                }
                _ => {}
            }
        }
        if let Some(done) = done.filter(|done| done.finish != Finish::Cancel) {
            if thinking && done.finish == Finish::Length {
                let delta = reasoning_stream.finish();
                if !delta.is_empty() && !send_stream_event(&sender, &mut sequence, "response.reasoning_text.delta", json!({"response_id":id,"item_id":reasoning_id,"output_index":0,"content_index":0,"delta":delta})).await { return; }
            }
            let post_decode = crate::stage_trace::span("post_decode");
            let flat_tools = flat_tools(&request);
            let decoded = tokio::task::spawn_blocking(move || {
                decode_generation_with(
                    tokenizer.as_ref(),
                    &tokens,
                    thinking,
                    done.finish,
                    &flat_tools,
                )
            })
            .await
            .map_err(|e| e.to_string())
            .and_then(|result| result);
            drop(post_decode);
            let post_assemble = crate::stage_trace::span("post_assemble");
            let assembled = decoded
                .and_then(|output| {
                    decoded_items(&request, output, &id, done.finish != Finish::Length)
                })
                .and_then(|(items, reasoning_tokens)| {
                    ResponseTrace::build_with_terminal(
                        &request,
                        &items,
                        Usage {
                            input_tokens: done.prompt_tokens,
                            output_tokens: done.generated,
                            reasoning_tokens: reasoning_tokens.min(done.generated),
                            cached_tokens: done.reused.unwrap_or(0),
                        },
                        &id,
                        created_at,
                        SystemTime::now()
                            .duration_since(UNIX_EPOCH)
                            .unwrap_or_default()
                            .as_secs(),
                        done.finish == Finish::Length,
                    )
                });
            drop(post_assemble);
            match assembled {
                Ok(trace) => {
                    let _post_store = crate::stage_trace::span("post_store");
                    if request.store != Some(false)
                        && let Some(history) = &history
                        && let Err(error) = store_response(
                            history,
                            &id,
                            &request.model,
                            &request.input,
                            &trace.response,
                        )
                        .await
                    {
                        failure = Some(error.to_owned());
                    }
                    if failure.is_none() {
                        for mut event in trace.events.into_iter().skip(if thinking { 4 } else { 2 })
                        {
                            if thinking && event["type"] == "response.reasoning_text.delta" {
                                continue;
                            }
                            event["sequence_number"] = json!(sequence);
                            if sender.send(event).await.is_err() {
                                return;
                            }
                            sequence += 1;
                        }
                        return;
                    }
                }
                Err(error) => failure = Some(error),
            }
        }
        let failure = failure
            .unwrap_or_else(|| "the worker stopped without a supported DONE event".to_owned());
        log_generation_failure(&failure);
        let mut failed = pending;
        failed["status"] = json!("failed");
        failed["error"] = json!({"code":"generation_failed", "message":failure});
        let _ = send_stream_event(
            &sender,
            &mut sequence,
            "response.failed",
            json!({"response":failed}),
        )
        .await;
    });
    Sse::new(ResponseEventStream { receiver })
        .keep_alive(crate::native_events::keep_alive())
        .into_response()
}
