//! Server-sent-event streaming of a Responses API generation: plain text, buffered (structured / reasoning) and tool-call streams.
//! Moved out of responses.rs (STRA-338 S6); everything here is private to the `responses` module tree.

use super::*;

pub(super) fn stream_live_text(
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
pub(super) fn stream_live_buffered(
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

pub(super) struct ToolStream {
    sender: mpsc::Sender<Value>,
    sequence: usize,
    response_id: String,
    items: Vec<OutputItem>,
}

impl ToolStream {
    async fn event(&mut self, kind: &'static str, fields: Value) -> Result<(), String> {
        if send_stream_event(&self.sender, &mut self.sequence, kind, fields).await {
            Ok(())
        } else {
            Err("stream client disconnected".into())
        }
    }

    async fn text(&mut self, delta: String) -> Result<(), String> {
        if !matches!(self.items.last(), Some(OutputItem::Text { .. })) {
            let index = self.items.len();
            let item_id = format!("msg_{}_{}", &self.response_id[5..], index);
            self.event("response.output_item.added", json!({"response_id":self.response_id,"output_index":index,"item":{"id":item_id,"type":"message","status":"in_progress","role":"assistant","content":[]}})).await?;
            self.event("response.content_part.added", json!({"response_id":self.response_id,"item_id":item_id,"output_index":index,"content_index":0,"part":text_part("")})).await?;
            self.items.push(OutputItem::Text { deltas: Vec::new() });
        }
        let index = self.items.len() - 1;
        let item_id = format!("msg_{}_{}", &self.response_id[5..], index);
        if !delta.is_empty() {
            self.event("response.output_text.delta", json!({"response_id":self.response_id,"item_id":item_id,"output_index":index,"content_index":0,"delta":delta,"logprobs":[]})).await?;
            if let Some(OutputItem::Text { deltas }) = self.items.last_mut() {
                deltas.push(delta);
            }
        }
        Ok(())
    }

    async fn finish_text(&mut self, incomplete: bool) -> Result<(), String> {
        let Some(OutputItem::Text { deltas }) = self.items.last() else {
            return Ok(());
        };
        let text = deltas.concat();
        let index = self.items.len() - 1;
        let item_id = format!("msg_{}_{}", &self.response_id[5..], index);
        self.event("response.output_text.done", json!({"response_id":self.response_id,"item_id":item_id,"output_index":index,"content_index":0,"text":text,"logprobs":[]})).await?;
        self.event("response.content_part.done", json!({"response_id":self.response_id,"item_id":item_id,"output_index":index,"content_index":0,"part":text_part(&text)})).await?;
        self.event("response.output_item.done", json!({"response_id":self.response_id,"output_index":index,"item":{"id":item_id,"type":"message","status":if incomplete { "incomplete" } else { "completed" },"role":"assistant","content":[text_part(&text)]}})).await
    }

    async fn segment(
        &mut self,
        request: &CreateRequest,
        segment: Segment,
        created_at: u64,
    ) -> Result<(), String> {
        match segment {
            Segment::Text(text) => self.text(text).await,
            Segment::Call { name, arguments } => {
                request.validate_tool_count(
                    self.items
                        .iter()
                        .filter(|item| matches!(item, OutputItem::FunctionCall { .. }))
                        .count()
                        + 1,
                )?;
                let index = self.items.len();
                let call_id = format!("call_{}_{}", &self.response_id[5..], index);
                let arguments = arguments.to_string();
                let item = OutputItem::FunctionCall {
                    name: name.clone(),
                    call_id: call_id.clone(),
                    argument_deltas: vec![arguments.clone()],
                };
                // Validate the complete arguments before exposing a callable item to clients.
                ResponseTrace::build(
                    request,
                    &[item],
                    Usage {
                        input_tokens: 0,
                        output_tokens: 0,
                        reasoning_tokens: 0,
                        cached_tokens: 0,
                    },
                    &self.response_id,
                    created_at,
                    created_at,
                )?;
                self.finish_text(false).await?;
                let index = self.items.len();
                let catalog = Catalog::new(&request.tools)?;
                let custom = catalog.is_custom(&name);
                let prefix = if custom { "ctc" } else { "fc" };
                let item_id = format!("{prefix}_{}_{}", &self.response_id[5..], index);
                let mut completed = json!({"id":item_id,"type":"function_call","status":"completed","call_id":call_id,"name":name,"arguments":arguments});
                catalog.restore(&mut completed)?;
                let mut pending = json!({"id":item_id,"type":"function_call","status":"in_progress","call_id":call_id,"name":name,"arguments":""});
                catalog.restore(&mut pending)?;
                self.event(
                    "response.output_item.added",
                    json!({"response_id":self.response_id,"output_index":index,"item":pending}),
                )
                .await?;
                let field = if custom { "input" } else { "arguments" };
                let (delta_event, done_event) = crate::response_tools::input_events(custom);
                self.event(delta_event, json!({"response_id":self.response_id,"item_id":item_id,"output_index":index,"delta":completed[field]})).await?;
                self.event(done_event, json!({"response_id":self.response_id,"item_id":item_id,"output_index":index,field:completed[field]})).await?;
                self.event(
                    "response.output_item.done",
                    json!({"response_id":self.response_id,"output_index":index,"item":completed}),
                )
                .await?;
                self.items.push(OutputItem::FunctionCall {
                    name,
                    call_id,
                    argument_deltas: vec![arguments],
                });
                Ok(())
            }
        }
    }
}

pub(super) fn stream_live_tools(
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
    let initial = ResponseTrace::build_with_terminal(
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
        true,
    )
    .expect("validated request has a valid initial trace");
    let pending_response = initial.events[0]["response"].clone();
    let (sender, receiver) = mpsc::channel::<Value>(16);
    tokio::spawn(async move {
        let mut stream = ToolStream {
            sender,
            sequence: 0,
            response_id: id.clone(),
            items: Vec::new(),
        };
        for event in initial.events.into_iter().take(2) {
            if stream.sender.send(event).await.is_err() {
                return;
            }
            stream.sequence += 1;
        }
        let terminal = tokenizer.terminal_ids();
        let mut decoder = tokenizer.decoder();
        let catalog = Catalog::new(&request.tools).expect("validated tools");
        let mut parser = Incremental::with_options(&catalog.flat, tool_options(false));
        let mut debug_text = debug_failed_output().then(String::new);
        let mut pending_bytes = Vec::new();
        let mut text_ended = false;
        let mut done = None;
        let mut failure = None;
        while let Some(result) = tokio::select! {
            biased;
            _ = stream.sender.closed() => return,
            result = source.recv() => result,
        } {
            match result {
                Ok(Event::Token(token)) if !text_ended => {
                    if terminal.contains(&token) {
                        text_ended = true;
                        continue;
                    }
                    match decoder.push(token) {
                        Ok(bytes) => {
                            pending_bytes.extend_from_slice(&bytes);
                            let delta = drain_utf8(&mut pending_bytes, false);
                            if !delta.is_empty() {
                                if let Some(text) = debug_text.as_mut() {
                                    text.push_str(&delta);
                                }
                                match parser.feed(&delta) {
                                    Ok(segments) => {
                                        for segment in segments {
                                            if let Err(error) =
                                                stream.segment(&request, segment, created_at).await
                                            {
                                                failure = Some(error);
                                                break;
                                            }
                                        }
                                    }
                                    Err(error) => failure = Some(error),
                                }
                            }
                            if failure.is_some() {
                                break;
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
            let remaining = drain_utf8(&mut pending_bytes, true);
            let parsed = parser.feed(&remaining).and_then(|mut segments| {
                segments.extend(parser.finish_after(value.finish != Finish::Length)?);
                Ok(segments)
            });
            log_tool_notes(parser.notes());
            match parsed {
                Ok(segments) => {
                    for segment in segments {
                        if let Err(error) = stream.segment(&request, segment, created_at).await {
                            failure = Some(error);
                            break;
                        }
                    }
                    if failure.is_none() {
                        if stream.items.is_empty()
                            && let Err(error) = stream.text(String::new()).await
                        {
                            failure = Some(error);
                        }
                        if failure.is_none()
                            && let Err(error) =
                                stream.finish_text(value.finish == Finish::Length).await
                        {
                            failure = Some(error);
                        }
                    }
                    if failure.is_none() {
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
                            &stream.items,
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
                                    let mut terminal =
                                        trace.events.last().expect("trace has terminal").clone();
                                    terminal["sequence_number"] = json!(stream.sequence);
                                    let _ = stream.sender.send(terminal).await;
                                    return;
                                }
                            }
                            Err(error) => failure = Some(error),
                        }
                    }
                }
                Err(error) => failure = Some(error),
            }
        }
        let message = failure
            .unwrap_or_else(|| "the worker stopped without a supported DONE event".to_owned());
        log_generation_failure(&message);
        if let Some(text) = &debug_text {
            crate::elog!("failed output (STRATA_DEBUG_FAILED_OUTPUT): {text:?}");
        }
        let mut failed = pending_response;
        failed["status"] = json!("failed");
        failed["error"] =
            json!({"code":crate::memory_view::failure_code(&message),"message":message});
        let _ = stream
            .event("response.failed", json!({"response":failed}))
            .await;
    });
    Sse::new(ResponseEventStream { receiver })
        .keep_alive(crate::native_events::keep_alive())
        .into_response()
}

pub(super) struct ResponseEventStream {
    receiver: mpsc::Receiver<Value>,
}

impl Stream for ResponseEventStream {
    type Item = Result<SseEvent, Infallible>;

    fn poll_next(mut self: Pin<&mut Self>, context: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        Pin::new(&mut self.receiver).poll_recv(context).map(|item| {
            item.map(|value| {
                let kind = value["type"].as_str().unwrap_or("error").to_owned();
                Ok(SseEvent::default().event(kind).data(value.to_string()))
            })
        })
    }
}

pub(super) fn drain_utf8(pending: &mut Vec<u8>, finish: bool) -> String {
    let mut output = String::new();
    while !pending.is_empty() {
        match std::str::from_utf8(pending) {
            Ok(text) => {
                output.push_str(text);
                pending.clear();
            }
            Err(error) => {
                let valid = error.valid_up_to();
                if valid > 0 {
                    output.push_str(std::str::from_utf8(&pending[..valid]).expect("UTF-8 prefix"));
                    pending.drain(..valid);
                }
                if let Some(invalid) = error.error_len() {
                    output.push('\u{fffd}');
                    pending.drain(..invalid);
                } else if finish {
                    output.push('\u{fffd}');
                    pending.clear();
                } else {
                    break;
                }
            }
        }
    }
    output
}

pub(super) async fn send_stream_event(
    sender: &mpsc::Sender<Value>,
    sequence: &mut usize,
    kind: &'static str,
    fields: Value,
) -> bool {
    let mut value = fields
        .as_object()
        .cloned()
        .expect("event fields are an object");
    value.insert("type".to_owned(), json!(kind));
    value.insert("sequence_number".to_owned(), json!(*sequence));
    *sequence += 1;
    sender.send(Value::Object(value)).await.is_ok()
}
