//! One generation on the engine pipe: the per-request state and the stages `generate` runs in order.

use std::{ops::ControlFlow, pin::Pin};

use leleka_serving_policy::{reasoning::BudgetTracker, watchdog};
use tokio::time::Sleep;

use crate::{adapters::SystemClock, ports::Clock};
use super::{
    AsyncWriteExt, BufReader, ChildStdin, Done, Duration, Event, Generate, GenerationCommand, RwLock, STALL_PREFIX,
    STOP_DRAIN_TIMEOUT, WorkerStatus, combine_done, deliver, finish, send_failure, wire,
};

/// Write one protocol frame to the engine and flush it.
pub(super) async fn write_frame(pipe: &mut ChildStdin, bytes: &[u8]) -> Result<(), String> {
    pipe.write_all(bytes)
        .await
        .map_err(|error| error.to_string())?;
    pipe.flush().await.map_err(|error| error.to_string())
}

/// What ended the wait for the engine's next line.
enum Wake {
    Deadline,
    ClientClosed,
    Tick,
    Line(std::io::Result<Option<String>>),
}

/// Ask the engine to stop and start the clock it has to answer within.
async fn request_stop(pipe: &mut ChildStdin, deadline: Pin<&mut Sleep>) -> Result<(), String> {
    write_frame(pipe, b"STOP\n").await?;
    arm_stop_deadline(deadline);
    Ok(())
}

/// Restart the 20 second clock a STOP has to be answered within.
pub(super) fn arm_stop_deadline(deadline: Pin<&mut Sleep>) {
    deadline.reset(SystemClock.now() + STOP_DRAIN_TIMEOUT);
}

/// The stall watchdog seen from outside: one poll a second over the engine's lines.
pub(super) struct StallWatch {
    pub(super) dog: Option<watchdog::StallWatchdog>,
    pub(super) ticker: tokio::time::Interval,
    lines_read: u64,
}

impl StallWatch {
    pub(super) fn new(stall_timeout: Option<Duration>) -> Self {
        let dog = stall_timeout.map(|limit| {
            watchdog::StallWatchdog::new(
                i64::try_from(limit.as_secs().max(1)).unwrap_or(i64::MAX),
                0,
                watchdog::Counters {
                    beats: 0,
                    busy: true,
                    ticks: 0,
                },
            )
        });
        let mut ticker = tokio::time::interval(Duration::from_secs(1));
        ticker.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
        ticker.reset();
        Self {
            dog,
            ticker,
            lines_read: 0,
        }
    }

    pub(super) fn line_read(&mut self) {
        self.lines_read = self.lines_read.wrapping_add(1);
    }

    /// The error a stalled request ends with, once the engine was quiet for too long.
    pub(super) fn poll(&mut self, elapsed_ms: u64) -> Result<(), String> {
        let counters = watchdog::Counters {
            beats: self.lines_read,
            busy: true,
            ticks: 0,
        };
        if let Some(dog) = self.dog.as_mut()
            && let watchdog::Verdict::Stalled { quiet_ms, .. } = dog.poll(elapsed_ms, counters)
        {
            return Err(format!(
                "{STALL_PREFIX} for {} s during a request (stall watchdog)",
                quiet_ms / 1000
            ));
        }
        Ok(())
    }
}

/// Reasoning budget: the thinking is wrapped up at the budget and generation goes on.
fn reasoning_budget(
    command: &GenerationCommand,
) -> (Option<(BudgetTracker, wire::ReasoningPlan)>, Vec<u32>) {
    let budget = command
        .request
        .reasoning
        .clone()
        .map(|plan| (BudgetTracker::new(plan.budget), plan));
    let prompt = if budget.is_some() {
        command.request.token_ids.clone()
    } else {
        Vec::new()
    };
    (budget, prompt)
}

/// The state one generation carries from line to line, including the reasoning-budget passes (issue #123).
pub(super) struct Generation<'a> {
    pub(super) command: &'a mut GenerationCommand,
    status: &'a RwLock<WorkerStatus>,
    events: Vec<Event>,
    pub(super) stopped: bool,
    budget: Option<(BudgetTracker, wire::ReasoningPlan)>,
    /// Tokens delivered to the client, wrap-up included.
    generated: u64,
    /// This pass's delivered tokens.
    segment: Vec<u32>,
    prompt: Vec<u32>,
    /// A wrap-up STOP is in flight: tokens until its DONE are discarded.
    pub(super) wrap_pending: bool,
    passes: Vec<Done>,
    pub(super) first_pass: bool,
    watch: StallWatch,
    started: tokio::time::Instant,
}

impl<'a> Generation<'a> {
    pub(super) fn new(
        command: &'a mut GenerationCommand,
        status: &'a RwLock<WorkerStatus>,
        stall_timeout: Option<Duration>,
    ) -> Self {
        let started = command.request.obs.now();
        let watch = StallWatch::new(stall_timeout);
        let (budget, prompt) = reasoning_budget(command);
        Self {
            command,
            status,
            events: Vec::new(),
            stopped: false,
            budget,
            generated: 0,
            segment: Vec::new(),
            prompt,
            wrap_pending: false,
            passes: Vec::new(),
            first_pass: true,
            watch,
            started,
        }
    }

    /// Read engine lines until the request ends: `Ok` on a terminal line, `Err` on a protocol failure.
    pub(super) async fn pump(
        mut self,
        pipe: &mut ChildStdin,
        lines: &mut tokio::io::Lines<BufReader<tokio::process::ChildStdout>>,
        mut deadline: Pin<&mut Sleep>,
    ) -> Result<(), String> {
        loop {
            let Some(line) = self.next_line(pipe, lines, deadline.as_mut()).await? else {
                continue;
            };
            if self
                .on_line(&line, pipe, deadline.as_mut())
                .await?
                .is_break()
            {
                return Ok(());
            }
        }
    }

    /// A STOP is in flight: the engine has to answer it before the deadline.
    fn draining(&self) -> bool {
        self.stopped || self.wrap_pending
    }

    /// The next line of the engine; `None` when the client left or the watchdog ticked instead.
    pub(super) async fn next_line(
        &mut self,
        pipe: &mut ChildStdin,
        lines: &mut tokio::io::Lines<BufReader<tokio::process::ChildStdout>>,
        mut deadline: Pin<&mut Sleep>,
    ) -> Result<Option<String>, String> {
        match self.wait_for_wake(lines, &mut deadline).await {
            Wake::Deadline => {
                Err("engine did not terminate generation within 20 seconds of STOP".to_owned())
            }
            Wake::ClientClosed => self
                .client_closed(pipe, deadline.as_mut())
                .await
                .map(|()| None),
            Wake::Tick => self.poll_watchdog().map(|()| None),
            Wake::Line(line) => self.accept_line(line).map(Some),
        }
    }

    /// Wait for the first of: the STOP deadline, the client leaving, the watchdog tick, a line of the engine.
    async fn wait_for_wake(
        &mut self,
        lines: &mut tokio::io::Lines<BufReader<tokio::process::ChildStdout>>,
        deadline: &mut Pin<&mut Sleep>,
    ) -> Wake {
        tokio::select! {
            biased;
            _ = &mut *deadline, if self.draining() => Wake::Deadline,
            _ = self.command.result.closed(), if !self.stopped => Wake::ClientClosed,
            _ = self.watch.ticker.tick(), if self.watch.dog.is_some() => Wake::Tick,
            line = lines.next_line() => Wake::Line(line),
        }
    }

    /// One watchdog poll; an error when the engine was quiet for too long.
    fn poll_watchdog(&mut self) -> Result<(), String> {
        let elapsed = self.started.elapsed().as_millis();
        self.watch.poll(u64::try_from(elapsed).unwrap_or(u64::MAX))
    }

    /// A line read from the engine, or why there is none.
    fn accept_line(&mut self, line: std::io::Result<Option<String>>) -> Result<String, String> {
        let line = line.map_err(|error| error.to_string()).and_then(|line| {
            line.ok_or_else(|| "engine exited before a terminal line".to_owned())
        })?;
        self.watch.line_read();
        Ok(line)
    }

    /// The client went away: ask the engine to stop, unless a wrap-up STOP is already in flight.
    pub(super) async fn client_closed(
        &mut self,
        pipe: &mut ChildStdin,
        deadline: Pin<&mut Sleep>,
    ) -> Result<(), String> {
        if !self.wrap_pending {
            request_stop(pipe, deadline).await?;
        }
        self.stopped = true;
        Ok(())
    }

    /// One line of the engine: an error or `DONE` ends the request, a token or progress goes to the client.
    pub(super) async fn on_line(
        &mut self,
        line: &str,
        pipe: &mut ChildStdin,
        deadline: Pin<&mut Sleep>,
    ) -> Result<ControlFlow<()>, String> {
        match wire::parse_line(line)? {
            Some(Event::Error(message)) => {
                self.engine_error(message).await;
                return Ok(ControlFlow::Break(()));
            }
            Some(Event::Done(done)) => return self.on_done(done, pipe).await,
            Some(Event::PromptProgress { .. }) if !self.first_pass => {}
            Some(_) if self.draining() => {}
            Some(event) => self.on_event(event, pipe, deadline).await?,
            None => {}
        }
        Ok(ControlFlow::Continue(()))
    }

    /// The engine reported an error: fail the request.
    pub(super) async fn engine_error(&mut self, message: String) {
        self.status.write().await.metrics.fail();
        self.command.request.obs.error(&message);
        self.command.request.obs.finalize();
        send_failure(self.command.result.take(), message).await;
    }

    /// Hand the terminal event to the client with the passes combined.
    async fn finish_with(&mut self, done: Done, disconnected: bool) -> Result<(), String> {
        let events = std::mem::take(&mut self.events);
        finish(self.command, events, done, disconnected, self.status).await
    }

    /// A `DONE` line: the end of the request, or the end of the pass a wrap-up STOP interrupted.
    pub(super) async fn on_done(
        &mut self,
        done: Done,
        pipe: &mut ChildStdin,
    ) -> Result<ControlFlow<()>, String> {
        let disconnected = self.stopped || self.command.result.is_closed();
        if self.wrap_pending && !disconnected {
            return self.continue_after_wrap_up(done, pipe).await;
        }
        let done_out = if self.passes.is_empty() {
            done
        } else {
            self.passes.push(done.clone());
            combine_done(&self.passes[0], &self.passes, self.generated, done.finish)
        };
        self.finish_with(done_out, disconnected).await?;
        Ok(ControlFlow::Break(()))
    }

    /// The budget was reached: close the thinking and let the model answer.
    async fn continue_after_wrap_up(
        &mut self,
        done: Done,
        pipe: &mut ChildStdin,
    ) -> Result<ControlFlow<()>, String> {
        self.wrap_pending = false;
        self.passes.push(done);
        let Some((_, plan)) = self.budget.take() else {
            return Err("reasoning budget state lost".into());
        };
        if self.room_after_wrap_up(&plan) < 1 {
            // No room left to answer: "length", as without a budget.
            let finish = wire::Finish::Length;
            let combined = combine_done(&self.passes[0], &self.passes, self.generated, finish);
            self.finish_with(combined, false).await?;
            return Ok(ControlFlow::Break(()));
        }
        self.deliver_wrap_up(&plan).await;
        self.start_continuation(&plan, pipe).await?;
        self.first_pass = false;
        Ok(ControlFlow::Continue(()))
    }

    /// What is left of the output budget once the wrap-up text is delivered.
    fn room_after_wrap_up(&self, plan: &wire::ReasoningPlan) -> i64 {
        i64::from(self.command.request.max_new)
            - i64::try_from(self.generated).unwrap_or(i64::MAX)
            - i64::try_from(plan.wrap_up.len()).unwrap_or(i64::MAX)
    }

    /// Log the budget and hand the wrap-up tokens to the client.
    async fn deliver_wrap_up(&mut self, plan: &wire::ReasoningPlan) {
        crate::elog!(
            "thinking budget reached ({} tokens): wrapping up the thinking",
            plan.budget
        );
        for id in &plan.wrap_up {
            self.generated += 1;
            deliver(self.command, &mut self.events, Event::Token(*id)).await;
        }
    }

    /// The second pass: the prompt, this pass's tokens and the wrap-up text, with what is left of the output budget.
    async fn start_continuation(
        &mut self,
        plan: &wire::ReasoningPlan,
        pipe: &mut ChildStdin,
    ) -> Result<(), String> {
        self.prompt.extend_from_slice(&self.segment);
        self.prompt.extend_from_slice(&plan.wrap_up);
        self.segment.clear();
        let left = i64::from(self.command.request.max_new)
            - i64::try_from(self.generated).unwrap_or(i64::MAX);
        let next = Generate {
            token_ids: self.prompt.clone(),
            max_new: u32::try_from(left).unwrap_or(1),
            reasoning: None,
            ..self.command.request.clone()
        };
        let next_line = next.line().map_err(str::to_owned)?;
        write_frame(pipe, next_line.as_bytes()).await
    }

    /// Count a token against the reasoning budget; `None` when the event is not a budgeted token.
    fn track_token(&mut self, event: &Event) -> Option<leleka_serving_policy::reasoning::Verdict> {
        let (Event::Token(id), Some((tracker, plan))) = (event, self.budget.as_mut()) else {
            return None;
        };
        self.generated += 1;
        self.segment.push(*id);
        Some(if plan.stop_ids.contains(id) {
            leleka_serving_policy::reasoning::Verdict::Continue
        } else {
            tracker.push(&(plan.token_bytes)(*id))
        })
    }

    /// A token or progress event for the client; a token that reaches the budget triggers the wrap-up STOP.
    pub(super) async fn on_event(
        &mut self,
        event: Event,
        pipe: &mut ChildStdin,
        deadline: Pin<&mut Sleep>,
    ) -> Result<(), String> {
        let verdict = self.track_token(&event);
        if verdict.is_none() && matches!(event, Event::Token(_)) {
            self.generated += 1;
        }
        deliver(self.command, &mut self.events, event).await;
        if verdict == Some(leleka_serving_policy::reasoning::Verdict::WrapUp) {
            write_frame(pipe, b"STOP\n").await?;
            self.wrap_pending = true;
            arm_stop_deadline(deadline);
        }
        Ok(())
    }
}
