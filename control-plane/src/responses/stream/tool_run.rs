//! Streaming of a response whose request declares tools: text and calls are published as the worker produces them.

use super::tools::ToolStream;
use super::{
    Catalog, Collected, CreateRequest, Event, Finish, Flow, NO_LIVE_READING, Next, OutputItem, Response,
    ResponseIdentity, ResponseTrace, SharedCodec, StreamEnv, Value, classify, debug_failed_output, done_usage,
    failed_response, failure_message, json, log_generation_failure, log_tool_notes, mpsc, response_id, send_prelude,
    sse_response, store_response, tool_call_recovery, zero_usage,
};
#[cfg(test)]
use super::{Effort, Map, Message, Role};
use crate::wire::Done;
use leleka_gateway_domain::output::{LiveDecoder, LivePlan, OutputEvent};

/// What the stream is doing between the worker's events: the published items and whether to keep the debug copy.
struct ToolsRun {
    request: CreateRequest,
    tokenizer: SharedCodec,
    source: mpsc::Receiver<Result<Event, String>>,
    env: StreamEnv,
    stream: ToolStream,
    created_at: u64,
    pending_response: Value,
    keep_raw: bool,
}

pub(in crate::responses) fn stream_live_tools(
    request: CreateRequest,
    tokenizer: SharedCodec,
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
        keep_raw: debug_failed_output(),
    };
    tokio::spawn(run.run(initial.events));
    sse_response(receiver)
}

fn initial_trace(request: &CreateRequest, id: &str, created_at: u64) -> ResponseTrace {
    ResponseTrace::build_with_terminal(
        request,
        &[OutputItem::Text { deltas: vec![] }],
        zero_usage(),
        ResponseIdentity::new(id, created_at, created_at),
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
        let plan = LivePlan {
            tools: Some(&catalog.flat),
            recovery: tool_call_recovery(),
            keep_raw: self.keep_raw,
        };
        let Some(mut decoder) = self.tokenizer.live_decoder(plan) else {
            return self.fail(Some(NO_LIVE_READING.to_owned()), None).await;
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
        self.fail(failure, decoder.raw_text()).await;
    }

    /// Read the worker's events until DONE or a failure, publishing the text and calls the tokens complete.
    /// `None`: the client is gone.
    async fn collect(&mut self, decoder: &mut LiveDecoder<'_>) -> Option<Collected> {
        let terminal = self.tokenizer.terminal_ids();
        let mut text_ended = false;
        while let Some(result) = tokio::select! {
            biased;
            _ = self.stream.sender.closed() => return None,
            result = self.source.recv() => result,
        } {
            match classify(result, text_ended) {
                Next::Token(token) if terminal.contains(&token) => text_ended = true,
                Next::Token(token) => {
                    if let Err(error) = self.push_token(decoder, token).await {
                        return Some(Collected::failed(error));
                    }
                }
                Next::Ended(collected) => return Some(collected),
                Next::Skip => {}
            }
        }
        Some(Collected::default())
    }

    /// Decode one token and publish the text and calls it makes whole.
    async fn push_token(
        &mut self,
        decoder: &mut LiveDecoder<'_>,
        token: u32,
    ) -> Result<(), String> {
        let events = decoder.push(token).map_err(|error| error.to_string())?;
        self.send_events(events).await
    }

    async fn send_events(&mut self, events: Vec<OutputEvent>) -> Result<(), String> {
        for event in events {
            self.stream
                .event_item(&self.request, event, self.created_at)
                .await?;
        }
        Ok(())
    }

    /// The worker is done: publish what is left, close the items, store the response and send the terminal event.
    async fn complete(&mut self, decoder: &mut LiveDecoder<'_>, done: &Done) -> Flow {
        let parsed = decoder.finish(done.finish);
        log_tool_notes(decoder.notes());
        let closed = match parsed {
            Ok(events) => {
                self.close_items(events, done.finish == Finish::Length)
                    .await
            }
            Err(error) => Err(error.to_string()),
        };
        match closed {
            Ok(()) => self.publish(done).await,
            Err(error) => Flow::Failed(error),
        }
    }

    async fn close_items(
        &mut self,
        events: Vec<OutputEvent>,
        incomplete: bool,
    ) -> Result<(), String> {
        self.send_events(events).await?;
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
            ResponseIdentity::new(&self.stream.response_id, self.created_at, completed_at),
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

    async fn fail(mut self, failure: Option<String>, raw_text: Option<&str>) {
        let message = failure_message(failure);
        log_generation_failure(&message);
        if let Some(text) = raw_text {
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
