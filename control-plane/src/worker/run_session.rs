//! One engine process from spawn to exit: start, wait for READY, then serve requests and control messages.

#[allow(unused_imports)]
use super::*;

type EngineLines = tokio::io::Lines<BufReader<tokio::process::ChildStdout>>;

/// `Err` when the supervisor is shutting down before the engine process exists.
async fn refuse_if_shutting_down(
    status: &RwLock<WorkerStatus>,
    shutdown: &watch::Receiver<bool>,
) -> Result<(), SessionExit> {
    if *shutdown.borrow() {
        update(status, WorkerState::Stopping, None).await;
        return Err(SessionExit::Stopped);
    }
    Ok(())
}

/// Spawn the engine process (GPU admission first); `Err` is the exit the session ends with.
async fn spawn_engine(
    config: &WorkerConfig,
    status: &RwLock<WorkerStatus>,
    shutdown: &watch::Receiver<bool>,
) -> Result<Child, SessionExit> {
    refuse_if_shutting_down(status, shutdown).await?;
    update(status, WorkerState::Starting, None).await;
    let mut command = Command::new(&config.executable);
    if let Some(selection) = &config.cuda_memory {
        if let Err(error) = selection.recheck().await {
            crate::elog!("GPU admission failed before worker spawn: {error}");
            update(status, WorkerState::Failed, None).await;
            return Err(SessionExit::StartupFailed);
        }
        command.env("CUDA_VISIBLE_DEVICES", &selection.uuid);
    }
    refuse_if_shutting_down(status, shutdown).await?;
    let spawned = command
        .arg("--serve")
        .args(&config.args)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::inherit())
        .kill_on_drop(true)
        .spawn();
    spawned.map_err(|error| {
        crate::elog!("failed to start Strata engine: {error}");
        SessionExit::StartupFailed
    })
}

/// Run one generation under the configured execution deadline; `true` when the deadline ended it.
async fn generate_within_deadline(
    stdin: &mut Option<ChildStdin>,
    lines: &mut EngineLines,
    command: &mut GenerationCommand,
    max_context: usize,
    status: &RwLock<WorkerStatus>,
    config: &WorkerConfig,
) -> (bool, Result<(), String>) {
    let generation = generate(
        stdin,
        lines,
        command,
        max_context,
        status,
        config.stall_timeout,
    );
    match config.generation_timeout {
        Some(duration) => match timeout(duration, generation).await {
            Ok(result) => (false, result),
            Err(_) => (
                true,
                Err("generation exceeded configured execution deadline".to_owned()),
            ),
        },
        None => (false, generation.await),
    }
}

/// The command parked in the inbox, or else the next one from the queue.
async fn next_command(
    inbox: &mut Option<GenerationCommand>,
    requests: &mut mpsc::Receiver<GenerationCommand>,
) -> Option<GenerationCommand> {
    match inbox.take() {
        Some(command) => Some(command),
        None => requests.recv().await,
    }
}

/// The engine process and the channels one supervised session listens on.
struct Session<'a> {
    config: &'a WorkerConfig,
    status: &'a RwLock<WorkerStatus>,
    shutdown: &'a mut watch::Receiver<bool>,
    requests: &'a mut mpsc::Receiver<GenerationCommand>,
    control: &'a mut mpsc::Receiver<Control>,
    inbox: &'a mut Option<GenerationCommand>,
    waiting: &'a mut Vec<LoadReply>,
    child: Child,
    stdin: Option<ChildStdin>,
    lines: EngineLines,
    requests_closed: bool,
    control_closed: bool,
}

pub(super) async fn run_session(
    config: &WorkerConfig,
    status: &RwLock<WorkerStatus>,
    shutdown: &mut watch::Receiver<bool>,
    requests: &mut mpsc::Receiver<GenerationCommand>,
    control: &mut mpsc::Receiver<Control>,
    inbox: &mut Option<GenerationCommand>,
    waiting: &mut Vec<LoadReply>,
) -> SessionExit {
    let mut session =
        match Session::open(config, status, shutdown, requests, control, inbox, waiting).await {
            Ok(session) => session,
            Err(exit) => return exit,
        };
    match session.wait_ready().await {
        Ok(max_context) => session.serve(max_context).await,
        Err(exit) => exit,
    }
}

impl<'a> Session<'a> {
    /// Spawn the engine and attach the session to its pipes.
    async fn open(
        config: &'a WorkerConfig,
        status: &'a RwLock<WorkerStatus>,
        shutdown: &'a mut watch::Receiver<bool>,
        requests: &'a mut mpsc::Receiver<GenerationCommand>,
        control: &'a mut mpsc::Receiver<Control>,
        inbox: &'a mut Option<GenerationCommand>,
        waiting: &'a mut Vec<LoadReply>,
    ) -> Result<Self, SessionExit> {
        let mut child = spawn_engine(config, status, shutdown).await?;
        // Keep stdin outside Child: Child::wait closes any stdin it still owns.
        let stdin = child.stdin.take();
        let stdout = child.stdout.take().expect("piped engine stdout");
        let lines = BufReader::new(stdout).lines();
        Ok(Self {
            config,
            status,
            shutdown,
            requests,
            control,
            inbox,
            waiting,
            child,
            stdin,
            lines,
            requests_closed: false,
            control_closed: false,
        })
    }
}

impl Session<'_> {
    /// The shutdown signal arrived: stop the engine through the protocol.
    async fn stopped_by_shutdown(&mut self) -> SessionExit {
        update(self.status, WorkerState::Stopping, None).await;
        stop(&mut self.child, &mut self.stdin).await;
        SessionExit::Stopped
    }

    /// The engine could not be started: stop it politely and mark the worker failed.
    async fn startup_failed(&mut self) -> SessionExit {
        stop(&mut self.child, &mut self.stdin).await;
        update(self.status, WorkerState::Failed, None).await;
        SessionExit::StartupFailed
    }

    /// Wait for the engine's READY line, answering control messages and requests meanwhile.
    async fn wait_ready(&mut self) -> Result<usize, SessionExit> {
        let startup_deadline = tokio::time::sleep(self.config.startup_timeout);
        tokio::pin!(startup_deadline);
        loop {
            let Some(line) = self.next_startup_line(startup_deadline.as_mut()).await? else {
                continue;
            };
            if let Some(max_context) = self.on_startup_line(line).await? {
                return Ok(max_context);
            }
        }
    }

    /// The next engine line before READY; `None` when a control message or request was answered instead.
    async fn next_startup_line(
        &mut self,
        mut deadline: std::pin::Pin<&mut tokio::time::Sleep>,
    ) -> Result<Option<std::io::Result<Option<String>>>, SessionExit> {
        let line = tokio::select! {
            biased;
            _ = self.shutdown.changed() => return Err(self.stopped_by_shutdown().await),
            _ = &mut deadline => {
                crate::elog!("Strata engine did not become ready before the startup timeout");
                return Err(self.startup_failed().await);
            }
            message = self.control.recv(), if !self.control_closed => {
                self.answer_starting_control(message);
                return Ok(None);
            }
            command = self.requests.recv(), if !self.requests_closed => {
                self.refuse_starting_request(command).await;
                return Ok(None);
            }
            line = self.lines.next_line() => line,
        };
        Ok(Some(line))
    }

    fn answer_starting_control(&mut self, message: Option<Control>) {
        match message {
            Some(Control::Reconfigure { reply, .. }) => {
                reconfigure_unavailable(reply, "the engine is starting")
            }
            // A load that arrives while the engine starts is answered at READY.
            Some(Control::Load { reply }) => self.waiting.push(reply),
            Some(Control::Unload { reply, .. }) => {
                let _ = reply.send(leleka_serving_policy::idle::Outcome::Busy);
            }
            None => self.control_closed = true,
        }
    }

    async fn refuse_starting_request(&mut self, command: Option<GenerationCommand>) {
        match command {
            Some(command) => {
                let message = "worker is starting; request was not replayed".to_owned();
                send_failure(command.result, message).await;
            }
            None => self.requests_closed = true,
        }
    }

    /// One line before READY: `Ok(Some(context))` when the engine is ready.
    async fn on_startup_line(
        &mut self,
        line: std::io::Result<Option<String>>,
    ) -> Result<Option<usize>, SessionExit> {
        match line {
            Ok(Some(line)) if line.starts_with("READY") => self.on_ready(&line).await.map(Some),
            Ok(Some(_)) => Ok(None),
            Ok(None) => {
                crate::elog!("Strata engine exited before READY");
                terminate(&mut self.child, &mut self.stdin).await;
                update(self.status, WorkerState::Failed, None).await;
                Err(SessionExit::StartupFailed)
            }
            Err(error) => {
                crate::elog!("failed to read Strata engine output: {error}");
                Err(self.startup_failed().await)
            }
        }
    }

    async fn on_ready(&mut self, line: &str) -> Result<usize, SessionExit> {
        let Some(max_context) = parse_ready(line) else {
            crate::elog!("Strata engine sent an invalid READY line");
            return Err(self.startup_failed().await);
        };
        update(self.status, WorkerState::Ready, Some(max_context)).await;
        self.status.write().await.last_activity = Some(tokio::time::Instant::now());
        for reply in self.waiting.drain(..) {
            let _ = reply.send(Ok(()));
        }
        Ok(max_context)
    }

    /// Serve requests and control messages until the engine exits, is unloaded or the supervisor stops.
    async fn serve(&mut self, max_context: usize) -> SessionExit {
        loop {
            tokio::select! {
                _ = self.shutdown.changed() => return self.stopped_by_shutdown().await,
                result = self.child.wait() => {
                    crate::elog!("Strata engine exited: {result:?}");
                    update(self.status, WorkerState::Failed, None).await;
                    return SessionExit::RuntimeFailed;
                },
                message = self.control.recv(), if !self.control_closed => {
                    if let Some(exit) = self.serve_control(message).await {
                        return exit;
                    }
                },
                command = next_command(self.inbox, self.requests), if !self.requests_closed => {
                    if let Some(exit) = self.serve_command(command, max_context).await {
                        return exit;
                    }
                }
            }
        }
    }

    async fn serve_control(&mut self, message: Option<Control>) -> Option<SessionExit> {
        match message {
            Some(Control::Reconfigure { reply, .. }) => {
                reconfigure_unavailable(reply, "this engine cannot be reconfigured at run time")
            }
            Some(Control::Load { reply }) => {
                let _ = reply.send(Ok(()));
            }
            Some(Control::Unload { idle_for, reply }) => {
                return self.serve_unload(idle_for, reply).await;
            }
            None => self.control_closed = true,
        }
        None
    }

    /// `/unload` or the idle thread: stop the engine when the policy says it may go.
    async fn serve_unload(
        &mut self,
        idle_for: Option<Duration>,
        reply: oneshot::Sender<leleka_serving_policy::idle::Outcome>,
    ) -> Option<SessionExit> {
        let outcome = self.unload_outcome(idle_for).await;
        if outcome == leleka_serving_policy::idle::Outcome::Unloaded {
            update(self.status, WorkerState::Unloaded, None).await;
            stop(&mut self.child, &mut self.stdin).await;
            if let Some(vision) = &self.config.vision {
                vision.unload().await;
            }
            let _ = reply.send(outcome);
            return Some(SessionExit::Unloaded);
        }
        let _ = reply.send(outcome);
        None
    }

    /// What the idle policy decides about unloading right now.
    async fn unload_outcome(
        &self,
        idle_for: Option<Duration>,
    ) -> leleka_serving_policy::idle::Outcome {
        let idle_s = self
            .status
            .read()
            .await
            .last_activity
            .map_or(f64::MAX, |at| at.elapsed().as_secs_f64());
        leleka_serving_policy::idle::decide(
            leleka_serving_policy::idle::Situation {
                supported: true,
                loaded: true,
                busy: self.inbox.is_some() || !self.requests.is_empty(),
                idle_s,
            },
            idle_for.map(|d| d.as_secs_f64()),
        )
    }

    /// One request: run it on the engine unless the client left or the queue ticket was lost.
    async fn serve_command(
        &mut self,
        command: Option<GenerationCommand>,
        max_context: usize,
    ) -> Option<SessionExit> {
        let Some(mut command) = command else {
            self.requests_closed = true;
            return None;
        };
        if command.result.is_closed() || command.queue.take().is_some_and(|ticket| !ticket.claim())
        {
            return None;
        }
        self.status.write().await.last_activity = Some(command.request.obs.now());
        // Retain the command activity until protocol cleanup,
        // including STOP/QUIT and failed-process termination.
        let _activity = command.activity.take();
        let _turn = self.vision_turn().await;
        self.generate_or_shutdown(command, max_context).await
    }

    /// The encoder and the engine never use the GPU at the same time.
    async fn vision_turn(&self) -> Option<tokio::sync::OwnedMutexGuard<()>> {
        match &self.config.vision {
            Some(vision) => Some(vision.gate.clone().lock_owned().await),
            None => None,
        }
    }

    /// Run the command on the engine, unless the supervisor shuts down first.
    async fn generate_or_shutdown(
        &mut self,
        mut command: GenerationCommand,
        max_context: usize,
    ) -> Option<SessionExit> {
        tokio::select! {
            (timed_out, result) = generate_within_deadline(
                &mut self.stdin,
                &mut self.lines,
                &mut command,
                max_context,
                self.status,
                self.config,
            ) => self.after_generation(command, timed_out, result).await,
            _ = self.shutdown.changed() => {
                update(self.status, WorkerState::Stopping, None).await;
                stop_active(&mut self.child, &mut self.stdin).await;
                Some(SessionExit::Stopped)
            }
        }
    }

    /// A protocol failure ends the process; a success only refreshes the activity clock.
    async fn after_generation(
        &mut self,
        command: GenerationCommand,
        timed_out: bool,
        result: Result<(), String>,
    ) -> Option<SessionExit> {
        if let Err(error) = result {
            crate::wlog!("Strata engine protocol failed: {error}");
            command.request.obs.error(&error);
            command.request.obs.engine_restarted();
            command.request.obs.finalize();
            update(self.status, WorkerState::Failed, None).await;
            terminate(&mut self.child, &mut self.stdin).await;
            // A full streaming channel must not delay process cleanup
            // or finite restart indefinitely. Closing it also signals
            // failure to the response adapter once buffered tokens drain.
            if timed_out || error.starts_with(STALL_PREFIX) {
                let failure = send_failure(command.result, error);
                let _ = timeout(Duration::from_secs(1), failure).await;
            }
            return Some(SessionExit::RuntimeFailed);
        }
        self.status.write().await.last_activity = Some(tokio::time::Instant::now());
        None
    }
}

/// Add up one pass's `DONE` counters (reasoning-budget passes report separately).
pub(super) fn add_opt(total: Option<u64>, part: Option<u64>) -> Option<u64> {
    match (total, part) {
        (None, None) => None,
        (a, b) => Some(a.unwrap_or(0).saturating_add(b.unwrap_or(0))),
    }
}
