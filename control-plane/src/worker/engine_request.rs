//! One request to the engine: admission, the request frame and the generation pump, the single `DONE` the client sees
//! after a budget wrap-up, and the delivery of events to a buffered or streamed result.

use super::engine_io::EnginePipes;
use super::{
    Done, Duration, Event, Generation, GenerationCommand, GenerationResult, RwLock, STOP_DRAIN_TIMEOUT, WorkerStatus,
    add_opt, admit_request, wire, write_frame,
};

/// What the client sees after a budget wrap-up: one `DONE` for the whole request.
pub(super) fn combine_done(
    first: &Done,
    passes: &[Done],
    generated: u64,
    finish: wire::Finish,
) -> Done {
    let mut done = Done {
        generated,
        prompt_tokens: first.prompt_tokens,
        prompt_ms: 0.0,
        decode_ms: 0.0,
        finish,
        drafts_accepted: None,
        drafts_offered: None,
        // Only what the caller's own prompt reused: the tokens of the first pass's prefix, not the
        // generated text the second pass re-reads from the engine's own cache.
        reused: first.reused,
        expert_hits: None,
        expert_lookups: None,
    };
    for pass in passes {
        done.prompt_ms += pass.prompt_ms;
        done.decode_ms += pass.decode_ms;
        done.drafts_accepted = add_opt(done.drafts_accepted, pass.drafts_accepted);
        done.drafts_offered = add_opt(done.drafts_offered, pass.drafts_offered);
        done.expert_hits = add_opt(done.expert_hits, pass.expert_hits);
        done.expert_lookups = add_opt(done.expert_lookups, pass.expert_lookups);
    }
    done
}

pub(super) async fn generate(
    pipes: EnginePipes<'_>,
    command: &mut GenerationCommand,
    max_context: usize,
    status: &RwLock<WorkerStatus>,
    stall_timeout: Option<Duration>,
) -> Result<(), String> {
    let Some(request) = admit_request(command, max_context).await else {
        return Ok(());
    };
    status.write().await.metrics.start();
    command.request.obs.engine_start();
    let pipe = pipes.stdin.as_mut().ok_or("engine stdin is closed")?;
    write_frame(pipe, request.as_bytes()).await?;
    let stop_deadline = tokio::time::sleep(STOP_DRAIN_TIMEOUT);
    tokio::pin!(stop_deadline);
    Generation::new(command, status, stall_timeout)
        .pump(pipe, pipes.lines, stop_deadline.as_mut())
        .await
}

/// Hand one event to the client side (buffered or streamed).
pub(crate) async fn deliver(command: &GenerationCommand, events: &mut Vec<Event>, event: Event) {
    match &command.result {
        GenerationResult::Buffered(_) => events.push(event),
        GenerationResult::Streaming(_) => command.result.send_event(event).await,
        GenerationResult::Finished => {}
    }
}
