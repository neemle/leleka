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
    if command.result.is_closed() {
        return Ok(());
    }
    let fits_context = usize::try_from(command.request.max_new)
        .ok()
        .and_then(|new| command.request.token_ids.len().checked_add(new))
        .and_then(|total| total.checked_add(8))
        .is_some_and(|total| total <= max_context);
    if !fits_context {
        send_failure(
            command.result.take(),
            "prompt, output budget, and 8-token margin exceed context".to_owned(),
        )
        .await;
        return Ok(());
    }
    let request = match command.request.line() {
        Ok(line) => line,
        Err(error) => {
            send_failure(command.result.take(), error.to_owned()).await;
            return Ok(());
        }
    };
    status.write().await.metrics.start();
    command.request.obs.engine_start();
    let pipe = stdin.as_mut().ok_or("engine stdin is closed")?;
    pipe.write_all(request.as_bytes())
        .await
        .map_err(|error| error.to_string())?;
    pipe.flush().await.map_err(|error| error.to_string())?;
    let mut events = Vec::new();
    let mut stopped = false;
    let stop_deadline = tokio::time::sleep(STOP_DRAIN_TIMEOUT);
    tokio::pin!(stop_deadline);

    // Reasoning budget (issue #123): the thinking is wrapped up at the budget and generation goes on.
    let mut budget = command.request.reasoning.clone().map(|plan| {
        (
            leleka_serving_policy::reasoning::BudgetTracker::new(plan.budget),
            plan,
        )
    });
    let budgeted = budget.is_some();
    let mut generated: u64 = 0; // tokens delivered to the client, wrap-up included
    let mut segment: Vec<u32> = Vec::new(); // this pass's delivered tokens
    let mut prompt: Vec<u32> = if budgeted {
        command.request.token_ids.clone()
    } else {
        Vec::new()
    };
    let mut wrap_pending = false; // a wrap-up STOP is in flight: tokens until its DONE are discarded
    let mut passes: Vec<Done> = Vec::new();
    let mut first_pass = true;

    // The stall watchdog seen from outside: one poll a second over the engine's lines.
    let started = tokio::time::Instant::now();
    let mut lines_read: u64 = 0;
    let mut dog = stall_timeout.map(|limit| {
        leleka_serving_policy::watchdog::StallWatchdog::new(
            i64::try_from(limit.as_secs().max(1)).unwrap_or(i64::MAX),
            0,
            leleka_serving_policy::watchdog::Counters {
                beats: 0,
                busy: true,
                ticks: 0,
            },
        )
    });
    let mut ticker = tokio::time::interval(Duration::from_secs(1));
    ticker.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
    ticker.reset();

    loop {
        let line = tokio::select! {
            biased;
            _ = &mut stop_deadline, if stopped || wrap_pending => {
                return Err("engine did not terminate generation within 20 seconds of STOP".to_owned());
            }
            _ = command.result.closed(), if !stopped => {
                if !wrap_pending {
                    pipe.write_all(b"STOP\n").await.map_err(|error| error.to_string())?;
                    pipe.flush().await.map_err(|error| error.to_string())?;
                    stop_deadline.as_mut().reset(tokio::time::Instant::now() + STOP_DRAIN_TIMEOUT);
                }
                stopped = true;
                continue;
            }
            _ = ticker.tick(), if dog.is_some() => {
                if let Some(dog) = dog.as_mut()
                    && let leleka_serving_policy::watchdog::Verdict::Stalled { quiet_ms, .. } = dog.poll(
                        u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX),
                        leleka_serving_policy::watchdog::Counters { beats: lines_read, busy: true, ticks: 0 },
                    )
                {
                    return Err(format!(
                        "{STALL_PREFIX} for {} s during a request (stall watchdog)",
                        quiet_ms / 1000
                    ));
                }
                continue;
            }
            line = lines.next_line() => line.map_err(|error| error.to_string())?,
        }
        .ok_or("engine exited before a terminal line")?;
        lines_read = lines_read.wrapping_add(1);
        match wire::parse_line(&line)? {
            Some(Event::Error(message)) => {
                status.write().await.metrics.fail();
                command.request.obs.error(&message);
                command.request.obs.finalize();
                send_failure(command.result.take(), message).await;
                return Ok(());
            }
            Some(Event::Done(done)) => {
                let disconnected = stopped || command.result.is_closed();
                if wrap_pending && !disconnected {
                    // The budget was reached: close the thinking and let the model answer.
                    wrap_pending = false;
                    passes.push(done);
                    let Some((_, plan)) = budget.take() else {
                        return Err("reasoning budget state lost".into());
                    };
                    let room = i64::from(command.request.max_new)
                        - i64::try_from(generated).unwrap_or(i64::MAX)
                        - i64::try_from(plan.wrap_up.len()).unwrap_or(i64::MAX);
                    if room < 1 {
                        // No room left to answer: "length", as without a budget.
                        let combined =
                            combine_done(&passes[0], &passes, generated, wire::Finish::Length);
                        return finish(command, events, combined, false, status).await;
                    }
                    crate::elog!(
                        "thinking budget reached ({} tokens): wrapping up the thinking",
                        plan.budget
                    );
                    for id in &plan.wrap_up {
                        generated += 1;
                        deliver(command, &mut events, Event::Token(*id)).await;
                    }
                    prompt.extend_from_slice(&segment);
                    prompt.extend_from_slice(&plan.wrap_up);
                    segment.clear();
                    let next = Generate {
                        token_ids: prompt.clone(),
                        max_new: u32::try_from(
                            i64::from(command.request.max_new)
                                - i64::try_from(generated).unwrap_or(i64::MAX),
                        )
                        .unwrap_or(1),
                        reasoning: None,
                        ..command.request.clone()
                    };
                    let next_line = next.line().map_err(str::to_owned)?;
                    pipe.write_all(next_line.as_bytes())
                        .await
                        .map_err(|error| error.to_string())?;
                    pipe.flush().await.map_err(|error| error.to_string())?;
                    first_pass = false;
                    continue;
                }
                let done_out = if passes.is_empty() {
                    done
                } else {
                    passes.push(done.clone());
                    combine_done(&passes[0], &passes, generated, done.finish)
                };
                return finish(command, events, done_out, disconnected, status).await;
            }
            Some(Event::PromptProgress { .. }) if !first_pass => {}
            Some(_) if stopped || wrap_pending => {}
            Some(event) => {
                if let (Event::Token(id), Some((tracker, plan))) = (&event, budget.as_mut()) {
                    generated += 1;
                    segment.push(*id);
                    let verdict = if plan.stop_ids.contains(id) {
                        leleka_serving_policy::reasoning::Verdict::Continue
                    } else {
                        tracker.push(&(plan.token_bytes)(*id))
                    };
                    deliver(command, &mut events, event).await;
                    if verdict == leleka_serving_policy::reasoning::Verdict::WrapUp {
                        pipe.write_all(b"STOP\n")
                            .await
                            .map_err(|error| error.to_string())?;
                        pipe.flush().await.map_err(|error| error.to_string())?;
                        wrap_pending = true;
                        stop_deadline
                            .as_mut()
                            .reset(tokio::time::Instant::now() + STOP_DRAIN_TIMEOUT);
                    }
                } else {
                    if matches!(event, Event::Token(_)) {
                        generated += 1;
                    }
                    deliver(command, &mut events, event).await;
                }
            }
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
