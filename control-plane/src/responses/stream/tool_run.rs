//! Streaming of a response whose request declares tools: text and calls are published as the worker produces them.

use super::tools::ToolStream;
use super::*;
use crate::codec::TokenDecoder;
use crate::wire::Done;

/// What the stream is doing between the worker's events: the published items, the pending bytes and the debug copy.
struct ToolsRun {
    request: CreateRequest,
    tokenizer: Arc<dyn TextCodec>,
    source: mpsc::Receiver<Result<Event, String>>,
    env: StreamEnv,
    stream: ToolStream,
    created_at: u64,
    pending_response: Value,
    debug_text: Option<String>,
    pending_bytes: Vec<u8>,
}

pub(in crate::responses) fn stream_live_tools(
    request: CreateRequest,
    tokenizer: Arc<dyn TextCodec>,
    source: mpsc::Receiver<Result<Event, String>>,
    env: StreamEnv,
) -> Response {
    let now = env.now();
    let id = response_id(now);
    let created_at = now.as_secs();
    let initial = initial_trace(&request, &id, created_at);
    let (sender, receiver) = mpsc::channel::<Value>(16);
    let run = ToolsRun {
        pending_response: initial.events[0]["response"].clone(),
        request,
        tokenizer,
        source,
        env,
        stream: ToolStream {
            sender,
            sequence: 0,
            response_id: id,
            items: Vec::new(),
        },
        created_at,
        debug_text: debug_failed_output().then(String::new),
        pending_bytes: Vec::new(),
    };
    tokio::spawn(run.run(initial.events));
    sse_response(receiver)
}

fn initial_trace(request: &CreateRequest, id: &str, created_at: u64) -> ResponseTrace {
    ResponseTrace::build_with_terminal(
        request,
        &[OutputItem::Text { deltas: vec![] }],
        zero_usage(),
        id,
        created_at,
        created_at,
        true,
    )
    .expect("validated request has a valid initial trace")
}

impl ToolsRun {
    async fn run(mut self, initial_events: Vec<Value>) {
        let Some(sent) = send_prelude(&self.stream.sender, initial_events, 2).await else {
            return;
        };
        self.stream.sequence = sent;
        let catalog = Catalog::new(&self.request.tools).expect("validated tools");
        let mut parser = Incremental::with_options(&catalog.flat, tool_options(false));
        let Some(collected) = self.collect(&mut parser).await else {
            return;
        };
        let mut failure = collected.failure;
        if let Some(done) = collected.done.filter(|done| done.finish != Finish::Cancel) {
            match self.complete(&mut parser, &done).await {
                Flow::Finished => return,
                Flow::Failed(message) => failure = Some(message),
            }
        }
        self.fail(failure).await;
    }

    /// Read the worker's events until DONE or a failure, publishing the text and calls the tokens complete.
    /// `None`: the client is gone.
    async fn collect(&mut self, parser: &mut Incremental<'_>) -> Option<Collected> {
        let terminal = self.tokenizer.terminal_ids();
        let mut decoder = self.tokenizer.decoder();
        let mut text_ended = false;
        while let Some(result) = tokio::select! {
            biased;
            _ = self.stream.sender.closed() => return None,
            result = self.source.recv() => result,
        } {
            match classify(result, text_ended) {
                Next::Token(token) if terminal.contains(&token) => text_ended = true,
                Next::Token(token) => {
                    if let Err(error) = self.push_token(decoder.as_mut(), parser, token).await {
                        return Some(Collected::failed(error));
                    }
                }
                Next::Ended(collected) => return Some(collected),
                Next::Skip => {}
            }
        }
        Some(Collected::default())
    }

    /// Decode one token and publish the segments the text it completes makes whole.
    async fn push_token(
        &mut self,
        decoder: &mut dyn TokenDecoder,
        parser: &mut Incremental<'_>,
        token: u32,
    ) -> Result<(), String> {
        let bytes = decoder.push(token)?;
        self.pending_bytes.extend_from_slice(&bytes);
        let delta = drain_utf8(&mut self.pending_bytes, false);
        if delta.is_empty() {
            return Ok(());
        }
        if let Some(text) = self.debug_text.as_mut() {
            text.push_str(&delta);
        }
        let segments = parser.feed(&delta)?;
        self.send_segments(segments).await
    }

    async fn send_segments(&mut self, segments: Vec<Segment>) -> Result<(), String> {
        for segment in segments {
            self.stream
                .segment(&self.request, segment, self.created_at)
                .await?;
        }
        Ok(())
    }

    /// The worker is done: publish what is left, close the items, store the response and send the terminal event.
    async fn complete(&mut self, parser: &mut Incremental<'_>, done: &Done) -> Flow {
        let remaining = drain_utf8(&mut self.pending_bytes, true);
        let parsed = parser.feed(&remaining).and_then(|mut segments| {
            segments.extend(parser.finish_after(done.finish != Finish::Length)?);
            Ok(segments)
        });
        log_tool_notes(parser.notes());
        let closed = match parsed {
            Ok(segments) => {
                self.close_items(segments, done.finish == Finish::Length)
                    .await
            }
            Err(error) => Err(error),
        };
        match closed {
            Ok(()) => self.publish(done).await,
            Err(error) => Flow::Failed(error),
        }
    }

    async fn close_items(
        &mut self,
        segments: Vec<Segment>,
        incomplete: bool,
    ) -> Result<(), String> {
        self.send_segments(segments).await?;
        if self.stream.items.is_empty() {
            self.stream.text(String::new()).await?;
        }
        self.stream.finish_text(incomplete).await
    }

    async fn publish(&mut self, done: &Done) -> Flow {
        let completed_at = self.env.now().as_secs();
        let trace = ResponseTrace::build_with_terminal(
            &self.request,
            &self.stream.items,
            done_usage(done),
            &self.stream.response_id,
            self.created_at,
            completed_at,
            done.finish == Finish::Length,
        );
        let trace = match trace {
            Ok(trace) => trace,
            Err(error) => return Flow::Failed(error),
        };
        let id = &self.stream.response_id;
        if let Some(error) = store_response(&self.request, &self.env, id, &trace.response).await {
            return Flow::Failed(error);
        }
        let mut terminal = trace.events.last().expect("trace has terminal").clone();
        terminal["sequence_number"] = json!(self.stream.sequence);
        let _ = self.stream.sender.send(terminal).await;
        Flow::Finished
    }

    async fn fail(mut self, failure: Option<String>) {
        let message = failure_message(failure);
        log_generation_failure(&message);
        if let Some(text) = &self.debug_text {
            crate::elog!("failed output (STRATA_DEBUG_FAILED_OUTPUT): {text:?}");
        }
        let error = json!({"code": crate::memory_view::failure_code(&message), "message": message});
        let failed = failed_response(self.pending_response, error);
        let _ = self
            .stream
            .event("response.failed", json!({"response": failed}))
            .await;
    }
}
