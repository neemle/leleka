//! Buffered streaming for structured output and reasoning (moved from responses.rs, STRA-338 S6).

use super::{
    Collected, CreateRequest, Event, Finish, Flow, Next, OutputItem, Response, ResponseIdentity, ResponseTrace,
    SharedCodec, StreamEnv, Usage, Value, at_end_plan, classify, done_usage, failed_response, failure_message,
    finish_generation, json, log_generation_failure, mpsc, response_id, send_prelude, send_stream_event,
    send_trace_tail, sse_response, store_response, zero_usage,
};
#[cfg(test)]
use super::{Effort, Map, Message, Role};
use crate::wire::Done;
use leleka_gateway_domain::output::{AtEndDecoder, GENERATION_ENDED, OutputEvent, output_items};

/// What the stream is doing between the worker's events: the client connection, the numbering and the decoder.
struct BufferedRun {
    request: CreateRequest,
    tokenizer: SharedCodec,
    source: mpsc::Receiver<Result<Event, String>>,
    env: StreamEnv,
    sender: mpsc::Sender<Value>,
    sequence: usize,
    id: String,
    reasoning_id: String,
    created_at: u64,
    thinking: bool,
    pending: Value,
    initial: Vec<Value>,
    decoder: Option<AtEndDecoder>,
}

pub(in crate::responses) fn stream_live_buffered(
    request: CreateRequest,
    tokenizer: SharedCodec,
    source: mpsc::Receiver<Result<Event, String>>,
    env: StreamEnv,
) -> Response {
    let (run, receiver) = BufferedRun::build(request, tokenizer, source, env);
    tokio::spawn(run.run());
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
        ResponseIdentity::new(id, created_at, created_at),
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
    /// The run for a new response and the receiver the client reads it by.
    fn build(
        request: CreateRequest,
        tokenizer: SharedCodec,
        source: mpsc::Receiver<Result<Event, String>>,
        env: StreamEnv,
    ) -> (Self, mpsc::Receiver<Value>) {
        let now = env.now();
        let id = response_id(now);
        let created_at = now.as_secs();
        let plan = at_end_plan(&request, tokenizer.as_ref(), true);
        let thinking = plan.reasoning;
        let initial = initial_trace(&request, &id, created_at, thinking);
        let (sender, receiver) = mpsc::channel(16);
        let run = BufferedRun {
            decoder: Some(tokenizer.at_end_decoder(plan)),
            reasoning_id: format!("rs_{}_0", &id[5..]),
            pending: initial.events[0]["response"].clone(),
            initial: initial.events,
            request,
            tokenizer,
            source,
            env,
            sender,
            sequence: 0,
            id,
            created_at,
            thinking,
        };
        (run, receiver)
    }

    /// The number of events of the initial trace that are sent at once and not again at the end.
    fn prelude_len(&self) -> usize {
        if self.thinking { 4 } else { 2 }
    }

    async fn run(mut self) {
        let initial_events = std::mem::take(&mut self.initial);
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
        let mut ended = false;
        while let Some(event) = tokio::select! {
            biased;
            _ = self.sender.closed() => return None,
            event = self.source.recv() => event,
        } {
            match classify(event, ended) {
                Next::Token(token) if terminal.contains(&token) => ended = true,
                Next::Token(token) => match self.push_token(token).await {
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

    /// Decode one token and stream the reasoning it completes. `Ok(false)`: the client is gone.
    async fn push_token(&mut self, token: u32) -> Result<bool, String> {
        let decoder = self.decoder.as_mut().ok_or(GENERATION_ENDED)?;
        let events = decoder.push(token).map_err(|error| error.to_string())?;
        Ok(self.send_previews(events).await.is_some())
    }

    /// Stream the reasoning pieces among the events and return the others; `None`: the client is gone.
    async fn send_previews(&mut self, events: Vec<OutputEvent>) -> Option<Vec<OutputEvent>> {
        let mut rest = Vec::new();
        for event in events {
            match event {
                OutputEvent::ReasoningDelta(delta) => {
                    if !self.send_reasoning_delta(delta).await {
                        return None;
                    }
                }
                other => rest.push(other),
            }
        }
        Some(rest)
    }

    /// Stream one reasoning delta; `false`: the client is gone.
    async fn send_reasoning_delta(&mut self, delta: String) -> bool {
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
        let events = match self.finish_events(done.finish).await {
            Ok(events) => events,
            Err(error) => return Flow::Failed(error),
        };
        let Some(events) = self.send_previews(events).await else {
            return Flow::Finished;
        };
        match self.assemble(events, &done) {
            Ok(trace) => self.publish(trace).await,
            Err(error) => Flow::Failed(error),
        }
    }

    /// End the generation and read the response out of it, off the async threads.
    async fn finish_events(&mut self, finish: Finish) -> Result<Vec<OutputEvent>, String> {
        let post_decode = crate::stage_trace::span("post_decode");
        let mut decoder = self.decoder.take().ok_or(GENERATION_ENDED)?;
        let events = tokio::task::spawn_blocking(move || finish_generation(&mut decoder, finish))
            .await
            .map_err(|e| e.to_string())
            .and_then(|result| result.map_err(|error| error.to_string()));
        drop(post_decode);
        events
    }

    fn assemble(&self, events: Vec<OutputEvent>, done: &Done) -> Result<ResponseTrace, String> {
        let _post_assemble = crate::stage_trace::span("post_assemble");
        let (items, reasoning_tokens) = output_items(events, &self.id);
        let usage = usage_with_reasoning(done, reasoning_tokens);
        ResponseTrace::build_with_terminal(
            &self.request,
            &items,
            usage,
            ResponseIdentity::new(&self.id, self.created_at, self.env.now().as_secs()),
            done.finish == Finish::Length,
        )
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

#[cfg(test)]
mod tests;
