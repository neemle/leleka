//! Starting the engine, waiting for its port, the `leleka-cli` calls and recovering a dead engine.

use super::{
    Clock, BTreeMap, Child, ChildSpec, Command, Duration, Failure, File, FileIdentity, Flow, Instant, KarArg, KarSource,
    Phase, ServiceSupervisor, SocketAddr, Stdio, archive_sha256, fail, timeout, unix_now,
};

impl ServiceSupervisor {
    /// Engine process -> port -> gateway connected -> typed load -> model_ready.
    pub(super) async fn start_engine(&mut self, gateway: &mut Child) -> Result<Child, Flow> {
        self.set_phase(Phase::StartingEngine, "starting the engine");
        // The expert tier is re-checked at every start: a missing or changed table is logged loudly and the engine is
        // not handed the switches that name it (`expert_profile::start_environment`).
        let (env, tier) =
            crate::expert_profile::start_environment(&self.config, &self.paths.dirs.assets);
        self.log.line(&tier.line());
        let (kar_arg, stdin) = self.archive_handoff()?;
        let engine_args = self.engine_arguments(kar_arg, stdin.is_some());
        let mut engine = self.spawn_engine(engine_args, &env, stdin)?;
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
        self.remember_verified_archive();
        Ok(engine)
    }

    /// How the engine gets the archive: a duplicate of the sealed descriptor on its standard input, the file, or
    /// nothing.
    fn archive_handoff(&self) -> Result<(KarArg, Option<File>), Flow> {
        match &self.archive {
            Some(file) => {
                let stdin = file.try_clone().map_err(|e| {
                    Flow::Fatal(Failure {
                        code: 1,
                        message: format!("cannot duplicate the sealed descriptor: {e}"),
                    })
                })?;
                Ok((KarArg::Fd, Some(stdin)))
            }
            None if self.config.profile.kar_source == KarSource::None => Ok((KarArg::None, None)),
            None => Ok((KarArg::File, None)),
        }
    }

    fn engine_arguments(&self, kar_arg: KarArg, has_descriptor: bool) -> Vec<String> {
        let mut engine_args = self.config.engine_args(kar_arg);
        if let Some(pin) = self.archive_sparse_pin
            && has_descriptor
        {
            engine_args.push("--kar-sparse-extents-sha256".into());
            engine_args.push(pin.iter().map(|b| format!("{b:02x}")).collect());
        } else if self.archive_attested && has_descriptor {
            engine_args.push("--kar-attested-by-stamp".into());
        }
        engine_args
    }

    /// With a descriptor the engine runs through `leleka exec-inherit`, which hands the memfd on as its input.
    fn spawn_engine(
        &self,
        engine_args: Vec<String>,
        env: &BTreeMap<String, String>,
        stdin: Option<File>,
    ) -> Result<Child, Flow> {
        let inference = self.paths.bin("leleka-inference");
        let (program, args) = if stdin.is_some() {
            let mut args = vec![
                "exec-inherit".to_owned(),
                "--".to_owned(),
                inference.display().to_string(),
            ];
            args.extend(engine_args);
            (self.paths.bin("leleka"), args)
        } else {
            (inference, engine_args)
        };
        let spec = ChildSpec {
            program: &program,
            args: &args,
            extra: env,
            stdin,
        };
        self.spawn("engine", spec)
    }

    /// The engine hashed the sealed copy (or was told it matched). Either way this memfd is known good for the
    /// life of this supervisor, so a restarted engine need not hash it again; and when the copy came from a file
    /// in a stable state, record that state so the next start of the service can skip the hash too.
    fn remember_verified_archive(&mut self) {
        if self.config.verify_stamps && self.archive.is_some() && self.archive_sparse_pin.is_none()
        {
            if !self.archive_attested
                && let Some(identity) = self.source_identity
            {
                self.record_archive_stamp(&identity);
            }
            self.archive_attested = true;
        }
    }

    fn record_archive_stamp(&self, identity: &FileIdentity) {
        match self
            .stamps
            .record("kar-source", &archive_sha256(), identity)
        {
            Ok(()) => self
                .log
                .line("recorded the verification stamp of the archive file"),
            Err(error) => self
                .log
                .line(&format!("could not record the archive stamp: {error}")),
        }
    }

    pub(super) async fn wait_port(
        &mut self,
        address: SocketAddr,
        watched: &mut Child,
        what: &str,
        limit: Duration,
    ) -> Result<(), Flow> {
        let started = self.clock.now();
        loop {
            if self.stopping() {
                return Err(Flow::Stopped);
            }
            self.check_not_exited(watched, what, address)?;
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

    fn check_not_exited(
        &self,
        watched: &mut Child,
        what: &str,
        address: SocketAddr,
    ) -> Result<(), Flow> {
        if let Ok(Some(status)) = watched.try_wait() {
            return fail(
                1,
                format!(
                    "{what} exited ({status}) before listening on {address}; see {}",
                    self.paths.logs().display()
                ),
            );
        }
        Ok(())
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

    /// The engine process is gone (it exited, or `hard_kill` ended it): start it again, waiting longer after each
    /// attempt in a row, until it is ready, or give up after `restart.max_engine_restarts` and let the caller end
    /// the service (systemd then starts everything afresh). A start that fails (the load is refused, the port is
    /// taken) counts as an attempt.
    pub(super) async fn recover_engine(
        &mut self,
        engine: &mut Child,
        gateway: &mut Child,
        ready_since: &mut Instant,
        reason: String,
    ) -> Result<(), Flow> {
        self.begin_recovery(ready_since, &reason);
        loop {
            self.check_restart_budget(&reason)?;
            self.engine_restarts += 1;
            let wait = self.config.restart.backoff(self.engine_restarts);
            self.announce_restart(wait, &reason);
            if !self.pause(wait).await {
                return Err(Flow::Stopped);
            }
            if let Some(child) = self.try_start_engine(gateway).await? {
                *engine = child;
                self.set_phase(Phase::Ready, "ready (engine restarted)");
                *ready_since = self.clock.now();
                return Ok(());
            }
        }
    }

    /// The engine is gone: count the restart, and forget the attempts in a row when the service was stable.
    fn begin_recovery(&mut self, ready_since: &Instant, reason: &str) {
        self.pids[0] = None;
        self.restarts_total += 1;
        self.last_restart = Some((unix_now(), reason.to_owned()));
        if ready_since.elapsed() >= Duration::from_secs(self.config.restart.stable_after_s) {
            self.engine_restarts = 0;
        }
    }

    /// One start: the engine, or `None` after a failure that is logged (the next attempt follows); a stop ends it.
    async fn try_start_engine(&mut self, gateway: &mut Child) -> Result<Option<Child>, Flow> {
        match self.start_engine(gateway).await {
            Ok(child) => Ok(Some(child)),
            Err(Flow::Stopped) => Err(Flow::Stopped),
            Err(Flow::Fatal(failure)) => {
                self.log.line(&format!(
                    "the engine did not come back: {}",
                    failure.message
                ));
                Ok(None)
            }
        }
    }

    fn check_restart_budget(&self, reason: &str) -> Result<(), Flow> {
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
        Ok(())
    }

    fn announce_restart(&mut self, wait: Duration, reason: &str) {
        self.set_phase(
            Phase::EngineRestarting,
            &format!(
                "restarting the engine (attempt {} of {}, in {} s): {reason}",
                self.engine_restarts,
                self.config.restart.max_engine_restarts,
                wait.as_secs()
            ),
        );
    }
}
