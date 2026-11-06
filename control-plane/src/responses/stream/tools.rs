//! Streaming of tool calls (moved from responses.rs, STRA-338 S6).

use super::*;

struct ToolStream {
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

    /// Announce a new assistant message item (and its empty text part) and start collecting its deltas.
    async fn open_text_item(&mut self) -> Result<(), String> {
        let index = self.items.len();
        let item_id = format!("msg_{}_{}", &self.response_id[5..], index);
        self.event(
            "response.output_item.added",
            json!({"response_id":self.response_id,"output_index":index,"item":{
                "id":item_id,"type":"message","status":"in_progress","role":"assistant","content":[]}}),
        )
        .await?;
        self.event(
            "response.content_part.added",
            json!({"response_id":self.response_id,"item_id":item_id,"output_index":index,
                "content_index":0,"part":text_part("")}),
        )
        .await?;
        self.items.push(OutputItem::Text { deltas: Vec::new() });
        Ok(())
    }

    async fn text(&mut self, delta: String) -> Result<(), String> {
        if !matches!(self.items.last(), Some(OutputItem::Text { .. })) {
            self.open_text_item().await?;
        }
        let index = self.items.len() - 1;
        let item_id = format!("msg_{}_{}", &self.response_id[5..], index);
        if !delta.is_empty() {
            self.event(
                "response.output_text.delta",
                json!({"response_id":self.response_id,"item_id":item_id,"output_index":index,
                    "content_index":0,"delta":delta,"logprobs":[]}),
            )
            .await?;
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
        self.event(
            "response.output_text.done",
            json!({"response_id":self.response_id,"item_id":item_id,"output_index":index,
                "content_index":0,"text":text,"logprobs":[]}),
        )
        .await?;
        self.event(
            "response.content_part.done",
            json!({"response_id":self.response_id,"item_id":item_id,"output_index":index,
                "content_index":0,"part":text_part(&text)}),
        )
        .await?;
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

pub(in crate::responses) fn stream_live_tools(
    request: CreateRequest,
    tokenizer: Arc<dyn TextCodec>,
    mut source: mpsc::Receiver<Result<Event, String>>,
    env: StreamEnv,
) -> Response {
    let now = env.now();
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
                        let completed_at = env.now().as_secs();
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
                                    && let Some(history) = &env.store
                                    && let Err(error) = history
                                        .insert(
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
