//! Moved out of the parent module by STRA-338: fn combine_done, fn generate, fn deliver.

#[allow(unused_imports)]
use super::*;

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
    stdin: &mut Option<ChildStdin>,
    lines: &mut tokio::io::Lines<BufReader<tokio::process::ChildStdout>>,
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
    let pipe = stdin.as_mut().ok_or("engine stdin is closed")?;
    write_frame(pipe, request.as_bytes()).await?;
    let stop_deadline = tokio::time::sleep(STOP_DRAIN_TIMEOUT);
    tokio::pin!(stop_deadline);
    let started = command.request.obs.now();
    let mut watch = StallWatch::new(stall_timeout);
    let mut run = Generation::new(command, status);
    loop {
        let line = tokio::select! {
            biased;
            _ = &mut stop_deadline, if run.stopped || run.wrap_pending => {
                return Err("engine did not terminate generation within 20 seconds of STOP".to_owned());
            }
            _ = run.command.result.closed(), if !run.stopped => {
                run.client_closed(pipe, stop_deadline.as_mut()).await?;
                continue;
            }
            _ = watch.ticker.tick(), if watch.dog.is_some() => {
                watch.poll(u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX))?;
                continue;
            }
            line = lines.next_line() => line.map_err(|error| error.to_string())?,
        }
        .ok_or("engine exited before a terminal line")?;
        watch.line_read();
        match wire::parse_line(&line)? {
            Some(Event::Error(message)) => {
                run.engine_error(message).await;
                return Ok(());
            }
            Some(Event::Done(done)) => {
                if run.on_done(done, pipe).await?.is_break() {
                    return Ok(());
                }
            }
            Some(Event::PromptProgress { .. }) if !run.first_pass => {}
            Some(_) if run.stopped || run.wrap_pending => {}
            Some(event) => run.on_event(event, pipe, stop_deadline.as_mut()).await?,
            None => {}
        }
    }
}

/// Hand one event to the client side (buffered or streamed).
pub(crate) async fn deliver(command: &GenerationCommand, events: &mut Vec<Event>, event: Event) {
    match &command.result {
        GenerationResult::Buffered(_) => events.push(event),
        GenerationResult::Streaming(_) => command.result.send_event(event).await,
        GenerationResult::Finished => {}
    }
}
