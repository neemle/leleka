//! Plain-text streaming of a Responses API generation (moved from responses.rs, STRA-338 S6).

use super::{
    Collected, CreateRequest, Event, Finish, Flow, NO_LIVE_READING, Next, OutputItem, Response, ResponseIdentity,
    ResponseTrace, SharedCodec, StreamEnv, Value, classify, done_usage, failed_response, failure_message,
    is_structured, json, log_generation_failure, mpsc, reasoning_enabled, response_id, send_prelude, send_stream_event,
    send_trace_tail, sse_response, store_response, stream_live_buffered, stream_live_tools, zero_usage,
};
#[cfg(test)]
use super::{Effort, Map, Message, Role};
use crate::wire::Done;
use leleka_gateway_domain::output::{LiveDecoder, LivePlan, OutputEvent};

/// What the stream is doing between the worker's events: the client connection, the numbering and the text so far.
struct TextRun {
    request: CreateRequest,
    tokenizer: SharedCodec,
    source: mpsc::Receiver<Result<Event, String>>,
    env: StreamEnv,
    sender: mpsc::Sender<Value>,
    sequence: usize,
    id: String,
    item_id: String,
    created_at: u64,
    pending_response: Value,
    output: String,
}

pub(in crate::responses) fn stream_live_text(
    request: CreateRequest,
    tokenizer: SharedCodec,
    source: mpsc::Receiver<Result<Event, String>>,
    env: StreamEnv,
) -> Response {
    if is_structured(&request) || reasoning_enabled(&request, tokenizer.as_ref()) {
        return stream_live_buffered(request, tokenizer, source, env);
    }
    if !request.tools.is_empty() {
        return stream_live_tools(request, tokenizer, source, env);
    }
    let (run, receiver, initial_events) = TextRun::start(request, tokenizer, source, env);
    tokio::spawn(run.run(initial_events));
    sse_response(receiver)
}

fn initial_trace(request: &CreateRequest, id: &str, created_at: u64) -> ResponseTrace {
    ResponseTrace::build(
        request,
        &[OutputItem::Text { deltas: vec![] }],
        zero_usage(),
        ResponseIdentity::new(id, created_at, created_at),
    )
    .expect("validated text request has a valid initial trace")
}

impl TextRun {
    /// The run for a new response, the receiver its events reach the client by and the initial events to send first.
    fn start(
        request: CreateRequest,
        tokenizer: SharedCodec,
        source: mpsc::Receiver<Result<Event, String>>,
        env: StreamEnv,
    ) -> (Self, mpsc::Receiver<Value>, Vec<Value>) {
        let now = env.now();
        let id = response_id(now);
        let created_at = now.as_secs();
        let initial = initial_trace(&request, &id, created_at);
        let (sender, receiver) = mpsc::channel::<Value>(16);
        let run = Self {
            pending_response: initial.events[0]["response"].clone(),
            item_id: initial.events[2]["item"]["id"].as_str().unwrap().to_owned(),
            request,
            tokenizer,
            source,
            env,
            sender,
            sequence: 0,
            id,
            created_at,
            output: String::new(),
        };
        (run, receiver, initial.events)
    }

    async fn run(mut self, initial_events: Vec<Value>) {
        let Some(sent) = send_prelude(&self.sender, initial_events, 4).await else {
            return;
        };
        self.sequence = sent;
        let plan = LivePlan {
            tools: None,
            recovery: false,
            keep_raw: false,
        };
        let Some(mut decoder) = self.tokenizer.live_decoder(plan) else {
            return self.fail(Some(NO_LIVE_READING.to_owned())).await;
        };
        let Some(collected) = self.collect(&mut decoder).await else {
            return;
        };
        let mut failure = collected.failure;
        if let Some(done) = collected.done.filter(|done| done.finish != Finish::Cancel) {
            match self.complete(&mut decoder, &done).await {
                Flow::Finished => return,
                Flow::Failed(message) => failure = Some(message),
            }
        }
        self.fail(failure).await;
    }

    /// Read the worker's events until DONE or a failure, streaming the text deltas. `None`: the client is gone.
    async fn collect(&mut self, decoder: &mut LiveDecoder<'_>) -> Option<Collected> {
        let terminal = self.tokenizer.terminal_ids();
        let mut text_ended = false;
        while let Some(result) = tokio::select! {
            biased;
            _ = self.sender.closed() => return None,
            result = self.source.recv() => result,
        } {
            match classify(result, text_ended) {
                Next::Token(token) if terminal.contains(&token) => text_ended = true,
                Next::Token(token) => match self.push_token(decoder, token).await {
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

    /// Decode one token and stream the text it completes; `Ok(false)`: the client is gone.
    async fn push_token(
        &mut self,
        decoder: &mut LiveDecoder<'_>,
        token: u32,
    ) -> Result<bool, String> {
        let events = decoder.push(token).map_err(|error| error.to_string())?;
        Ok(self.send_events(events).await)
    }

    /// Stream the text of the events; `false`: the client is gone.
    async fn send_events(&mut self, events: Vec<OutputEvent>) -> bool {
        for event in events {
            if let OutputEvent::Text(delta) = event
                && !self.send_delta(delta).await
            {
                return false;
            }
        }
        true
    }

    /// Stream one piece of text; `false`: the client is gone.
    async fn send_delta(&mut self, delta: String) -> bool {
        self.output.push_str(&delta);
        let fields = json!({
            "response_id": self.id, "item_id": self.item_id, "output_index": 0,
            "content_index": 0, "delta": delta, "logprobs": [],
        });
        send_stream_event(
            &self.sender,
            &mut self.sequence,
            "response.output_text.delta",
            fields,
        )
        .await
    }

    /// The worker is done: flush the text, assemble and store the response and send the closing events.
    async fn complete(&mut self, decoder: &mut LiveDecoder<'_>, done: &Done) -> Flow {
        let events = match decoder.finish(done.finish) {
            Ok(events) => events,
            Err(error) => return Flow::Failed(error.to_string()),
        };
        if !self.send_events(events).await {
            return Flow::Finished;
        }
        let trace = match self.final_trace(done) {
            Ok(trace) => trace,
            Err(message) => return Flow::Failed(message),
        };
        if let Some(error) =
            store_response(&self.request, &self.env, &self.id, &trace.response).await
        {
            return Flow::Failed(error);
        }
        send_trace_tail(&self.sender, &mut self.sequence, trace.events, 5, false).await;
        Flow::Finished
    }

    fn final_trace(&mut self, done: &Done) -> Result<ResponseTrace, String> {
        let completed_at = self.env.now().as_secs();
        ResponseTrace::build_with_terminal(
            &self.request,
            &[OutputItem::Text {
                deltas: vec![std::mem::take(&mut self.output)],
            }],
            done_usage(done),
            ResponseIdentity::new(&self.id, self.created_at, completed_at),
            done.finish == Finish::Length,
        )
    }

    async fn fail(mut self, failure: Option<String>) {
        let message = failure_message(failure);
        log_generation_failure(&message);
        let error = json!({"code": crate::memory_view::failure_code(&message), "message": message});
        let failed = failed_response(self.pending_response, error);
        let _ = send_stream_event(
            &self.sender,
            &mut self.sequence,
            "response.failed",
            json!({"response": failed}),
        )
        .await;
    }
}

// Structured output is withheld until DONE so schema-invalid text cannot be
// mistaken for a successful result by a streaming client. Disconnect still
// drops the live engine receiver immediately.
