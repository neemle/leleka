//! Buffered streaming for structured output and reasoning (moved from responses.rs, STRA-338 S6).

use super::*;
use crate::codec::TokenDecoder;
use crate::wire::Done;

/// What the stream is doing between the worker's events: the client connection, the numbering and the tokens so far.
struct BufferedRun {
    request: CreateRequest,
    tokenizer: Arc<dyn TextCodec>,
    source: mpsc::Receiver<Result<Event, String>>,
    env: StreamEnv,
    sender: mpsc::Sender<Value>,
    sequence: usize,
    id: String,
    reasoning_id: String,
    created_at: u64,
    thinking: bool,
    pending: Value,
    reasoning_stream: ReasoningStream,
    tokens: Vec<u32>,
}

pub(in crate::responses) fn stream_live_buffered(
    request: CreateRequest,
    tokenizer: Arc<dyn TextCodec>,
    source: mpsc::Receiver<Result<Event, String>>,
    env: StreamEnv,
) -> Response {
    let now = env.now();
    let id = response_id(now);
    let created_at = now.as_secs();
    let thinking = reasoning_enabled(&request, tokenizer.family());
    let initial = initial_trace(&request, &id, created_at, thinking);
    let (sender, receiver) = mpsc::channel(16);
    let run = BufferedRun {
        reasoning_id: format!("rs_{}_0", &id[5..]),
        pending: initial.events[0]["response"].clone(),
        request,
        tokenizer,
        source,
        env,
        sender,
        sequence: 0,
        id,
        created_at,
        thinking,
        reasoning_stream: ReasoningStream::default(),
        tokens: Vec::new(),
    };
    tokio::spawn(run.run(initial.events));
    sse_response(receiver)
}

fn initial_trace(
    request: &CreateRequest,
    id: &str,
    created_at: u64,
    thinking: bool,
) -> ResponseTrace {
    let initial_item = if thinking {
        OutputItem::Reasoning {
            deltas: vec![],
            complete: false,
        }
    } else {
        OutputItem::Text { deltas: vec![] }
    };
    // An incomplete trace permits empty text; only its in-progress envelope
    // is sent here. Completed output is validated separately below.
    ResponseTrace::build_with_terminal(
        request,
        &[initial_item],
        zero_usage(),
        id,
        created_at,
        created_at,
        true,
    )
    .expect("validated structured request has a valid initial envelope")
}

/// The usage of a finished generation; the reasoning tokens counted from the output never exceed what was generated.
fn usage_with_reasoning(done: &Done, reasoning_tokens: u64) -> Usage {
    Usage {
        reasoning_tokens: reasoning_tokens.min(done.generated),
        ..done_usage(done)
    }
}

impl BufferedRun {
    /// The number of events of the initial trace that are sent at once and not again at the end.
    fn prelude_len(&self) -> usize {
        if self.thinking { 4 } else { 2 }
    }

    async fn run(mut self, initial_events: Vec<Value>) {
        let Some(sent) = send_prelude(&self.sender, initial_events, self.prelude_len()).await
        else {
            return;
        };
        self.sequence = sent;
        let Some(collected) = self.collect().await else {
            return;
        };
        let mut failure = collected.failure;
        if let Some(done) = collected.done.filter(|done| done.finish != Finish::Cancel) {
            match self.complete(done).await {
                Flow::Finished => return,
                Flow::Failed(message) => failure = Some(message),
            }
        }
        self.fail(failure).await;
    }

    /// Read the worker's events until DONE or a failure, streaming the reasoning deltas. `None`: the client is gone.
    async fn collect(&mut self) -> Option<Collected> {
        let terminal = self.tokenizer.terminal_ids();
        let mut decoder = self.tokenizer.decoder();
        let mut ended = false;
        while let Some(event) = tokio::select! {
            biased;
            _ = self.sender.closed() => return None,
            event = self.source.recv() => event,
        } {
            match classify(event, ended) {
                Next::Token(token) if terminal.contains(&token) => ended = true,
                Next::Token(token) => match self.push_token(decoder.as_mut(), token).await {
                    Ok(true) => {}
                    Ok(false) => return None,
                    Err(error) => return Some(Collected::failed(error)),
                },
                Next::Ended(collected) => return Some(collected),
                Next::Skip => {}
            }
        }
        Some(Collected::default())
    }

    /// Keep one token; while thinking also decode it and stream the reasoning it completes. `Ok(false)`: client gone.
    async fn push_token(
        &mut self,
        decoder: &mut dyn TokenDecoder,
        token: u32,
    ) -> Result<bool, String> {
        if self.thinking {
            let bytes = decoder.push(token)?;
            let delta = self.reasoning_stream.push(&bytes);
            if !self.send_reasoning_delta(delta).await {
                return Ok(false);
            }
        }
        self.tokens.push(token);
        Ok(true)
    }

    /// Stream one reasoning delta (nothing for an empty one); `false`: the client is gone.
    async fn send_reasoning_delta(&mut self, delta: String) -> bool {
        if delta.is_empty() {
            return true;
        }
        let fields = json!({
            "response_id": self.id, "item_id": self.reasoning_id, "output_index": 0,
            "content_index": 0, "delta": delta,
        });
        send_stream_event(
            &self.sender,
            &mut self.sequence,
            "response.reasoning_text.delta",
            fields,
        )
        .await
    }

    /// The worker is done: decode and validate the output, store the response and send the closing events.
    async fn complete(&mut self, done: Done) -> Flow {
        if self.thinking && done.finish == Finish::Length {
            let delta = self.reasoning_stream.finish();
            if !self.send_reasoning_delta(delta).await {
                return Flow::Finished;
            }
        }
        let decoded = self.decode(done.finish).await;
        let assembled = self.assemble(decoded, &done);
        match assembled {
            Ok(trace) => self.publish(trace).await,
            Err(error) => Flow::Failed(error),
        }
    }

    async fn decode(&mut self, finish: Finish) -> Result<DecodedGeneration, String> {
        let post_decode = crate::stage_trace::span("post_decode");
        let tokenizer = self.tokenizer.clone();
        let tokens = std::mem::take(&mut self.tokens);
        let thinking = self.thinking;
        let flat_tools = flat_tools(&self.request);
        let decoded = tokio::task::spawn_blocking(move || {
            decode_generation_with(tokenizer.as_ref(), &tokens, thinking, finish, &flat_tools)
        })
        .await
        .map_err(|e| e.to_string())
        .and_then(|result| result);
        drop(post_decode);
        decoded
    }

    fn assemble(
        &self,
        decoded: Result<DecodedGeneration, String>,
        done: &Done,
    ) -> Result<ResponseTrace, String> {
        let _post_assemble = crate::stage_trace::span("post_assemble");
        decoded
            .and_then(|output| {
                decoded_items(
                    &self.request,
                    output,
                    &self.id,
                    done.finish != Finish::Length,
                )
            })
            .and_then(|(items, reasoning_tokens)| {
                let usage = usage_with_reasoning(done, reasoning_tokens);
                ResponseTrace::build_with_terminal(
                    &self.request,
                    &items,
                    usage,
                    &self.id,
                    self.created_at,
                    self.env.now().as_secs(),
                    done.finish == Finish::Length,
                )
            })
    }

    /// Store the assembled response and send the events the initial envelope did not carry.
    async fn publish(&mut self, trace: ResponseTrace) -> Flow {
        let _post_store = crate::stage_trace::span("post_store");
        if let Some(error) =
            store_response(&self.request, &self.env, &self.id, &trace.response).await
        {
            return Flow::Failed(error);
        }
        let skip = self.prelude_len();
        send_trace_tail(
            &self.sender,
            &mut self.sequence,
            trace.events,
            skip,
            self.thinking,
        )
        .await;
        Flow::Finished
    }

    async fn fail(mut self, failure: Option<String>) {
        let failure = failure_message(failure);
        log_generation_failure(&failure);
        let error = json!({"code": "generation_failed", "message": failure});
        let failed = failed_response(self.pending, error);
        let _ = send_stream_event(
            &self.sender,
            &mut self.sequence,
            "response.failed",
            json!({"response": failed}),
        )
        .await;
    }
}
