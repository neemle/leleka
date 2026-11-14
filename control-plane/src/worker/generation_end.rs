//! The end of a generation (the terminal event to the client, the failure answer, the legacy log line), the worker
//! status update, the reading of the engine's `READY` line, and the ways to stop the engine child process.

use super::{
    AsyncWriteExt, Child, ChildStdin, Done, Duration, Event, GenerationCommand, GenerationResult, RwLock, WorkerState,
    WorkerStatus, timeout,
};

/// The lab scripts (`scripts/cp/live_report.py`, `scripts/e2e/analyze_session.py`) parse this exact line: it is
/// written only under LELEKA_LOG_LEGACY=1.
fn legacy_done_line(finished_ms: u128, done: &Done, disconnected: bool) -> String {
    format!(
        "generation done: t_unix_ms={} finish={:?} prompt_tokens={} reused={} generated={} \
         prompt_ms={:.1} decode_ms={:.1} disconnected={}",
        finished_ms,
        done.finish,
        done.prompt_tokens,
        done.reused.unwrap_or(0),
        done.generated,
        done.prompt_ms,
        done.decode_ms,
        disconnected
    )
}

/// The terminal event: hand `done` to the client and record the generation.
pub(crate) async fn finish(
    command: &mut GenerationCommand,
    mut events: Vec<Event>,
    done: Done,
    disconnected: bool,
    status: &RwLock<WorkerStatus>,
) -> Result<(), String> {
    // The per-request record (`request_log`, one line, no prompt or output text) is completed here and written
    // after the client side has the terminal event, so a slow log sink never delays a response.
    command.request.obs.done(&done, disconnected);
    let finished_ms = unix_ms();
    let event = Event::Done(done.clone());
    match command.result.take() {
        GenerationResult::Buffered(sender) => {
            events.push(event);
            let _ = sender.send(Ok(events));
        }
        GenerationResult::Streaming(sender) => {
            let _ = sender.send(Ok(event)).await;
        }
        GenerationResult::Finished => {}
    }
    if leleka_obs::settings().legacy {
        leleka_obs::legacy_line(&legacy_done_line(finished_ms, &done, disconnected));
    }
    status.write().await.metrics.finish(&done, disconnected);
    command.request.obs.finalize();
    Ok(())
}

/// Wall-clock milliseconds for log lines that are joined with client-side timestamps.
pub(crate) fn unix_ms() -> u128 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_millis())
}

pub(crate) async fn send_failure(result: GenerationResult, message: String) {
    match result {
        GenerationResult::Buffered(sender) => {
            let _ = sender.send(Err(message));
        }
        GenerationResult::Streaming(sender) => {
            let _ = sender.send(Err(message)).await;
        }
        GenerationResult::Finished => {}
    }
}

pub(super) fn parse_ready(line: &str) -> Option<usize> {
    let mut fields = line.split_whitespace();
    if fields.next() != Some("READY") {
        return None;
    }
    let context = fields.next()?.parse::<usize>().ok()?;
    (context > 0).then_some(context)
}

pub(crate) async fn update(
    status: &RwLock<WorkerStatus>,
    state: WorkerState,
    max_context: Option<usize>,
) {
    let mut status = status.write().await;
    if state != WorkerState::Ready {
        status.metrics.fail();
    }
    status.state = state;
    status.max_context = max_context;
    if max_context.is_some() {
        status.known_max_context = max_context;
    }
}

pub(super) async fn stop(child: &mut Child, stdin: &mut Option<ChildStdin>) {
    if let Some(mut pipe) = stdin.take() {
        let _ = pipe.write_all(b"QUIT\n").await;
        let _ = pipe.flush().await;
    }
    if timeout(Duration::from_secs(20), child.wait())
        .await
        .is_err()
    {
        let _ = child.start_kill();
        let _ = child.wait().await;
    }
}

pub(super) async fn stop_active(child: &mut Child, stdin: &mut Option<ChildStdin>) {
    if let Some(pipe) = stdin.as_mut() {
        let _ = pipe.write_all(b"STOP\n").await;
        let _ = pipe.flush().await;
    }
    stop(child, stdin).await;
}

// Protocol alignment is lost: never reuse this process or add another graceful
// wait after an expired STOP deadline. Dropping the request receiver releases
// queued clients when the supervisor returns.
pub(super) async fn terminate(child: &mut Child, stdin: &mut Option<ChildStdin>) {
    stdin.take();
    let _ = child.start_kill();
    let _ = child.wait().await;
}
