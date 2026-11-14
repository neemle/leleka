//! Ends one generation: turns the engine's terminal event (completed, cancelled, failed or vanished) into the `Done`
//! record or the failure the HTTP layer sees, flushing any held-back text and settling the usage and timings.
//! It is separate because the end-of-stream cases (client cancel, stop marker, engine failure) are one decision table.

use super::{
    Cancel, Conclusion, Done, Event, Finish, GenerationCommand, Instant, RwLock, Served, WorkerStatus, api, deliver,
    fail_command, finish, text_tokens,
};

/// What `conclude` threads through its stages: the command, the text held back and the engine's own accounting.
struct Ending<'a> {
    command: &'a mut GenerationCommand,
    status: &'a RwLock<WorkerStatus>,
    buffered: Vec<Event>,
    state: Conclusion<'a>,
    prompt_ms: f64,
    decode_ms: f64,
    disconnected: bool,
}

impl Ending<'_> {
    /// The `Done` record; the engine's report wins over the last usage it sent, which wins over our own count.
    fn done(&self, reported: Option<&api::Usage>, finish: Finish) -> Done {
        let fallback = self.state.usage.as_ref();
        let usage = reported.or(fallback);
        Done {
            generated: usage.map_or(self.state.delivered, |usage| usage.output_tokens),
            prompt_tokens: usage.map_or(self.state.counted_input, |usage| usage.input_tokens),
            prompt_ms: self.prompt_ms,
            decode_ms: self.decode_ms,
            finish,
            drafts_accepted: None,
            drafts_offered: None,
            reused: usage.map(|usage| usage.reused_input_tokens.min(usage.input_tokens)),
            expert_hits: None,
            expert_lookups: None,
        }
    }

    async fn fail(&mut self, message: String) {
        self.status.write().await.metrics.fail();
        fail_command(self.command, message).await;
    }

    /// Hand the held-back text and the `Done` record to the client.
    async fn finish_with(&mut self, done: Done, disconnected: bool) {
        let buffered = std::mem::take(&mut self.buffered);
        let _ = finish(self.command, buffered, done, disconnected, self.status).await;
    }

    /// The text ended without a marker: whatever was held back was ordinary text.
    async fn deliver_tail(&mut self) -> Result<(), String> {
        let tail = self.state.stops.finish();
        if tail.is_empty() {
            return Ok(());
        }
        for id in text_tokens(self.state.tokenizer, &tail)? {
            self.state.delivered += 1;
            deliver(self.command, &mut self.buffered, Event::Token(id)).await;
        }
        Ok(())
    }

    /// The engine completed a generation we had already decided to end.
    async fn completed_after_cancel(&mut self, cancel: Cancel, usage: &api::Usage) {
        match cancel {
            Cancel::Failure(message) => self.fail(message).await,
            Cancel::Client => {
                let done = self.done(Some(usage), Finish::Cancel);
                self.finish_with(done, true).await;
            }
            Cancel::Marker => {
                let done = self.done(Some(usage), Finish::Stop);
                self.finish_with(done, self.disconnected).await;
            }
        }
    }

    async fn completed(&mut self, reason: api::FinishReason, usage: api::Usage) {
        if let Some(cancel) = self.state.cancel.take() {
            return self.completed_after_cancel(cancel, &usage).await;
        }
        if let Err(message) = self.deliver_tail().await {
            return self.fail(message).await;
        }
        if usage.input_tokens != self.state.counted_input {
            crate::elog!(
                "the engine counted {} input tokens, the control plane {}",
                usage.input_tokens,
                self.state.counted_input
            );
        }
        let finish_reason = match reason {
            api::FinishReason::Length => Finish::Length,
            // Tool calls are parsed from the text by this server, never taken from the engine.
            api::FinishReason::Stop | api::FinishReason::ToolCalls => Finish::Stop,
        };
        let done = self.done(Some(&usage), finish_reason);
        self.finish_with(done, self.disconnected).await;
    }

    async fn cancelled(&mut self) {
        match self.state.cancel.take() {
            Some(Cancel::Marker) => {
                let done = self.done(None, Finish::Stop);
                self.finish_with(done, self.disconnected).await;
            }
            Some(Cancel::Client) => {
                let done = self.done(None, Finish::Cancel);
                self.finish_with(done, true).await;
            }
            Some(Cancel::Failure(message)) => self.fail(message).await,
            None => {
                let message = "the engine cancelled the generation without a request";
                self.fail(message.to_owned()).await;
            }
        }
    }

    async fn failed(&mut self, message: String, code: api::ErrorCode) {
        let message = if message.is_empty() {
            format!("engine generation failed ({code:?})")
        } else {
            message
        };
        self.fail(message).await;
    }
}

/// How long the generation waited for its first text and how long it then decoded, in milliseconds.
fn timings(state: &Conclusion<'_>, ended: Instant) -> (f64, f64) {
    let prompt_ms = state
        .first_delta
        .unwrap_or(ended)
        .duration_since(state.started)
        .as_secs_f64()
        * 1000.0;
    let decode_ms = state
        .first_delta
        .map_or(0.0, |at| ended.duration_since(at).as_secs_f64() * 1000.0);
    (prompt_ms, decode_ms)
}

/// The terminal event of the engine, turned into the single terminal event the HTTP layer needs.
pub(super) async fn conclude(
    command: &mut GenerationCommand,
    status: &RwLock<WorkerStatus>,
    buffered: Vec<Event>,
    terminal: api::GenerationTerminal,
    state: Conclusion<'_>,
) -> Served {
    let (prompt_ms, decode_ms) = timings(&state, command.request.obs.now());
    let disconnected = matches!(state.cancel, Some(Cancel::Client)) || command.result.is_closed();
    let mut ending = Ending {
        command,
        status,
        buffered,
        state,
        prompt_ms,
        decode_ms,
        disconnected,
    };
    match terminal {
        api::GenerationTerminal::Completed { reason, usage } => {
            ending.completed(reason, usage).await
        }
        api::GenerationTerminal::Cancelled => ending.cancelled().await,
        api::GenerationTerminal::Failed { message, code, .. } => ending.failed(message, code).await,
    }
    Served::Done
}
