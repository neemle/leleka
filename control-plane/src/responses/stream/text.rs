//! Plain-text streaming of a Responses API generation (moved from responses.rs, STRA-338 S6).

use super::*;

pub(in crate::responses) fn stream_live_text(
    request: CreateRequest,
    tokenizer: Arc<dyn TextCodec>,
    mut source: mpsc::Receiver<Result<Event, String>>,
    history: Option<Arc<RwLock<ResponseHistory>>>,
) -> Response {
    if is_structured(&request) || reasoning_enabled(&request, tokenizer.family()) {
        return stream_live_buffered(request, tokenizer, source, history);
    }
    if !request.tools.is_empty() {
        return stream_live_tools(request, tokenizer, source, history);
    }
    let now = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default();
    let id = format!(
        "resp_{:x}_{:x}",
        now.as_nanos(),
        NEXT_RESPONSE_ID.fetch_add(1, Ordering::Relaxed)
    );
    let created_at = now.as_secs();
    let initial = ResponseTrace::build(
        &request,
        &[OutputItem::Text { deltas: vec![] }],
        Usage {
            input_tokens: 0,
            output_tokens: 0,
            reasoning_tokens: 0,
            cached_tokens: 0,
        },
        &id,
        created_at,
        created_at,
    )
    .expect("validated text request has a valid initial trace");
    let pending_response = initial.events[0]["response"].clone();
    let item_id = initial.events[2]["item"]["id"].as_str().unwrap().to_owned();
    let (sender, receiver) = mpsc::channel::<Value>(16);
    tokio::spawn(async move {
        let mut sequence = 0usize;
        for event in initial.events.into_iter().take(4) {
            if sender.send(event).await.is_err() {
                return;
            }
            sequence += 1;
        }
        let terminal = tokenizer.terminal_ids();
        let mut decoder = tokenizer.decoder();
        let mut output = String::new();
        let mut pending_bytes = Vec::new();
        let mut text_ended = false;
        let mut done = None;
        let mut failure = None;
        while let Some(result) = tokio::select! {
            biased;
            _ = sender.closed() => return,
            result = source.recv() => result,
        } {
            match result {
                Ok(Event::Token(id_token)) if !text_ended => {
                    if terminal.contains(&id_token) {
                        text_ended = true;
                        continue;
                    }
                    let decoded = decoder.push(id_token);
                    match decoded {
                        Ok(bytes) => {
                            pending_bytes.extend_from_slice(&bytes);
                            let delta = drain_utf8(&mut pending_bytes, false);
                            if !delta.is_empty() {
                                output.push_str(&delta);
                                if !send_stream_event(&sender, &mut sequence, "response.output_text.delta", json!({"response_id": id, "item_id": item_id, "output_index": 0, "content_index": 0, "delta": delta, "logprobs": []})).await { return; }
                            }
                        }
                        Err(error) => {
                            failure = Some(error);
                            break;
                        }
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
        if let Some(value) = done.filter(|value| value.finish != Finish::Cancel) {
            let delta = drain_utf8(&mut pending_bytes, true);
            if !delta.is_empty() {
                output.push_str(&delta);
                if !send_stream_event(&sender, &mut sequence, "response.output_text.delta", json!({"response_id": id, "item_id": item_id, "output_index": 0, "content_index": 0, "delta": delta, "logprobs": []})).await { return; }
            }
            let completed_at = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap_or_default()
                .as_secs();
            let usage = Usage {
                input_tokens: value.prompt_tokens,
                output_tokens: value.generated,
                reasoning_tokens: 0,
                cached_tokens: value.reused.unwrap_or(0),
            };
            match ResponseTrace::build_with_terminal(
                &request,
                &[OutputItem::Text {
                    deltas: vec![output],
                }],
                usage,
                &id,
                created_at,
                completed_at,
                value.finish == Finish::Length,
            ) {
                Ok(trace) => {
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
                        for mut event in trace.events.into_iter().skip(5) {
                            event["sequence_number"] = json!(sequence);
                            if sender.send(event).await.is_err() {
                                return;
                            }
                            sequence += 1;
                        }
                        return;
                    }
                }
                Err(message) => failure = Some(message),
            }
        }
        let message = failure
            .unwrap_or_else(|| "the worker stopped without a supported DONE event".to_owned());
        log_generation_failure(&message);
        let mut failed = pending_response;
        failed["status"] = json!("failed");
        failed["error"] =
            json!({"code": crate::memory_view::failure_code(&message), "message": message});
        let _ = send_stream_event(
            &sender,
            &mut sequence,
            "response.failed",
            json!({"response": failed}),
        )
        .await;
    });
    Sse::new(ResponseEventStream { receiver })
        .keep_alive(crate::native_events::keep_alive())
        .into_response()
}

// Structured output is withheld until DONE so schema-invalid text cannot be
// mistaken for a successful result by a streaming client. Disconnect still
// drops the live engine receiver immediately.
