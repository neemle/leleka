//! Starting the engine, loading the model through `leleka-cli` and recovering a dead engine.

#[allow(unused_imports)]
use super::*;

impl Supervisor {
    /// Engine process -> port -> gateway connected -> typed load -> model_ready.
    pub(super) async fn start_engine(&mut self, gateway: &mut Child) -> Result<Child, Flow> {
        self.set_phase(Phase::StartingEngine, "starting the engine");
        // The expert tier is re-checked at every start: a missing or changed table is logged loudly and the engine is
        // not handed the switches that name it (`expert_profile::start_environment`).
        let (env, tier) =
            crate::expert_profile::start_environment(&self.config, &self.paths.dirs.assets);
        self.log.line(&tier.line());
        let inference = self.paths.bin("leleka-inference");
        let (kar_arg, stdin) = match &self.archive {
            Some(file) => (
                KarArg::Fd,
                Some(file.try_clone().map_err(|e| {
                    Flow::Fatal(Failure {
                        code: 1,
                        message: format!("cannot duplicate the sealed descriptor: {e}"),
                    })
                })?),
            ),
            None if self.config.profile.kar_source == KarSource::None => (KarArg::None, None),
            None => (KarArg::File, None),
        };
        let mut engine_args = self.config.engine_args(kar_arg);
        if let Some(pin) = self.archive_sparse_pin
            && stdin.is_some()
        {
            engine_args.push("--kar-sparse-extents-sha256".into());
            engine_args.push(pin.iter().map(|b| format!("{b:02x}")).collect());
        } else if self.archive_attested && stdin.is_some() {
            engine_args.push("--kar-attested-by-stamp".into());
        }
        let mut engine = if stdin.is_some() {
            let mut args = vec![
                "exec-inherit".to_owned(),
                "--".to_owned(),
                inference.display().to_string(),
            ];
            args.extend(engine_args);
            self.spawn("engine", &self.paths.bin("leleka"), &args, &env, stdin)?
        } else {
            self.spawn("engine", &inference, &engine_args, &env, None)?
        };
        self.pids[0] = engine.id();
        self.log.line(&format!(
            "engine started (pid {:?}); the log is {}",
            engine.id(),
            self.paths.logs().join("engine.log").display()
        ));
        let result = self.load_model(&mut engine, gateway).await;
        if let Err(flow) = result {
            self.kill_children(&mut [Some(&mut engine)]).await;
            self.pids[0] = None;
            return Err(flow);
        }
        // The engine hashed the sealed copy (or was told it matched). Either way this memfd is known good for the
        // life of this supervisor, so a restarted engine need not hash it again; and when the copy came from a file
        // in a stable state, record that state so the next start of the service can skip the hash too.
        if self.config.verify_stamps && self.archive.is_some() && self.archive_sparse_pin.is_none()
        {
            if !self.archive_attested
                && let Some(identity) = self.source_identity
            {
                match self
                    .stamps
                    .record("kar-source", &archive_sha256(), &identity)
                {
                    Ok(()) => self
                        .log
                        .line("recorded the verification stamp of the archive file"),
                    Err(error) => self
                        .log
                        .line(&format!("could not record the archive stamp: {error}")),
                }
            }
            self.archive_attested = true;
        }
        Ok(engine)
    }

    pub(super) async fn wait_port(
        &mut self,
        address: SocketAddr,
        watched: &mut Child,
        what: &str,
        limit: Duration,
    ) -> Result<(), Flow> {
        let started = Instant::now();
        loop {
            if self.stopping() {
                return Err(Flow::Stopped);
            }
            if let Ok(Some(status)) = watched.try_wait() {
                return fail(
                    1,
                    format!(
                        "{what} exited ({status}) before listening on {address}; see {}",
                        self.paths.logs().display()
                    ),
                );
            }
            if tokio::net::TcpStream::connect(address).await.is_ok() {
                return Ok(());
            }
            if started.elapsed() > limit {
                return fail(
                    1,
                    format!(
                        "{what} did not listen on {address} within {}s",
                        limit.as_secs()
                    ),
                );
            }
            if !self.pause(Duration::from_millis(500)).await {
                return Err(Flow::Stopped);
            }
        }
    }

    pub(super) async fn cli(&self, args: &[&str]) -> Result<(bool, String), String> {
        let mut command = Command::new(self.paths.bin("leleka-cli"));
        command
            .arg("--config")
            .arg(self.paths.daemon_config())
            .args(args)
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .kill_on_drop(true);
        self.child_env(&mut command, &BTreeMap::new());
        let output = timeout(Duration::from_secs(60), command.output())
            .await
            .map_err(|_| "leleka-cli timed out".to_owned())?
            .map_err(|e| format!("cannot run leleka-cli: {e}"))?;
        Ok((
            output.status.success(),
            String::from_utf8_lossy(&output.stdout).into_owned(),
        ))
    }

    pub(super) async fn load_model(
        &mut self,
        engine: &mut Child,
        gateway: &mut Child,
    ) -> Result<(), Flow> {
        let engine_addr = self.engine_addr;
        self.wait_port(engine_addr, engine, "the engine", Duration::from_secs(300))
            .await?;
        let daemon_addr = self.daemon_addr;
        self.wait_port(daemon_addr, gateway, "the gateway", Duration::from_secs(60))
            .await?;
        let id = self.config.model_id.clone();
        // The gateway connects to the engine lazily; wait until it reports the runtime connected.
        let started = Instant::now();
        loop {
            if self.stopping() {
                return Err(Flow::Stopped);
            }
            if let Ok(Some(status)) = engine.try_wait() {
                return fail(
                    1,
                    format!("the engine exited ({status}) before the gateway connected"),
                );
            }
            if let Ok((true, text)) = self.cli(&["status"]).await
                && parse_runtime_status(&text, &id).is_some_and(|(connected, _)| connected)
            {
                break;
            }
            if started.elapsed() > Duration::from_secs(120) {
                return fail(1, "the gateway did not connect to the engine within 120 s");
            }
            if !self.pause(Duration::from_secs(2)).await {
                return Err(Flow::Stopped);
            }
        }
        self.set_phase(
            Phase::Loading,
            "loading the model (verifies the shards and the archive)",
        );
        self.log.line("loading the model: leleka-cli load-mtp (the engine verifies SHA-256 of shards and archive; this takes minutes)");
        let operation: Option<(String, String)> = match self
            .cli(&["load-mtp", &id, self.config.mtp_profile()])
            .await
        {
            Ok((true, text)) => parse_operation(&text),
            // The CLI never retries an uncertain command; neither do we.
            Ok((false, text)) => {
                return fail(
                    1,
                    format!(
                        "load-mtp was refused: {}",
                        text.lines().last().unwrap_or("no output")
                    ),
                );
            }
            Err(message) => return fail(1, message),
        };
        let started = Instant::now();
        let mut last_report = Instant::now();
        loop {
            if self.stopping() {
                return Err(Flow::Stopped);
            }
            if let Ok(Some(status)) = engine.try_wait() {
                return fail(
                    1,
                    format!(
                        "the engine exited ({status}) while loading; see {}",
                        self.paths.logs().join("engine.log").display()
                    ),
                );
            }
            if let Ok((true, text)) = self.cli(&["status"]).await
                && parse_runtime_status(&text, &id).is_some_and(|(_, ready)| ready)
            {
                self.log.line(&format!(
                    "model loaded in {:.0}s",
                    started.elapsed().as_secs_f32()
                ));
                return Ok(());
            }
            // The engine process stays up when its load fails; the operation record says so. Do not wait
            // out the timeout for a load that has already been refused.
            if let Some((operation_id, epoch)) = &operation
                && let Ok((true, text)) = self.cli(&["operation", &id, operation_id, epoch]).await
                && let Some(state) = parse_operation_state(&text)
                && matches!(state, OPERATION_FAILED | OPERATION_INDETERMINATE)
            {
                return fail(
                    1,
                    format!(
                        "the engine {} the load; the last lines of {}:
{}",
                        if state == OPERATION_FAILED {
                            "refused"
                        } else {
                            "lost"
                        },
                        self.paths.logs().join("engine.log").display(),
                        tail_of(&self.paths.logs().join("engine.log"), 8)
                    ),
                );
            }
            if started.elapsed() > Duration::from_secs(self.config.load_timeout_s) {
                return fail(
                    1,
                    format!(
                        "the model was not ready within {} s; see {}",
                        self.config.load_timeout_s,
                        self.paths.logs().join("engine.log").display()
                    ),
                );
            }
            if last_report.elapsed() >= Duration::from_secs(30) {
                last_report = Instant::now();
                self.log.line(&format!(
                    "still loading ({:.0}s)",
                    started.elapsed().as_secs_f32()
                ));
            }
            if !self.pause(Duration::from_secs(3)).await {
                return Err(Flow::Stopped);
            }
        }
    }

    /// The engine process is gone (it exited, or `hard_kill` ended it): start it again, waiting longer after each attempt in a
    /// row, until it is ready, or give up after `restart.max_engine_restarts` and let the caller end the service (systemd
    /// then starts everything afresh). A start that fails (the load is refused, the port is taken) counts as an attempt.
    pub(super) async fn recover_engine(
        &mut self,
        engine: &mut Child,
        gateway: &mut Child,
        ready_since: &mut Instant,
        reason: String,
    ) -> Result<(), Flow> {
        self.pids[0] = None;
        self.restarts_total += 1;
        self.last_restart = Some((unix_now(), reason.clone()));
        if ready_since.elapsed() >= Duration::from_secs(self.config.restart.stable_after_s) {
            self.engine_restarts = 0;
        }
        loop {
            if self.engine_restarts >= self.config.restart.max_engine_restarts {
                return fail(
                    1,
                    format!(
                        "the engine failed {} times in a row (last: {reason}); see {}",
                        self.engine_restarts,
                        self.paths.logs().join("engine.log").display()
                    ),
                );
            }
            self.engine_restarts += 1;
            let wait = self.config.restart.backoff(self.engine_restarts);
            self.set_phase(
                Phase::EngineRestarting,
                &format!(
                    "restarting the engine (attempt {} of {}, in {} s): {reason}",
                    self.engine_restarts,
                    self.config.restart.max_engine_restarts,
                    wait.as_secs()
                ),
            );
            if !self.pause(wait).await {
                return Err(Flow::Stopped);
            }
            match self.start_engine(gateway).await {
                Ok(child) => {
                    *engine = child;
                    self.set_phase(Phase::Ready, "ready (engine restarted)");
                    *ready_since = Instant::now();
                    return Ok(());
                }
                Err(Flow::Stopped) => return Err(Flow::Stopped),
                Err(Flow::Fatal(failure)) => {
                    self.log.line(&format!(
                        "the engine did not come back: {}",
                        failure.message
                    ));
                }
            }
        }
    }
}
