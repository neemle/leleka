//! The supervision loop of a running service and its health sampling.

use super::{
    Child, ChildSpec, Clock, Duration, Flow, Instant, Phase, RunConfig, ServiceSupervisor, fail, http, logs,
    reconfigure, unix_now, watchdog,
};
use std::process::ExitStatus;

/// What a branch of the supervision loop decided: carry on, or leave with this result (after the drain).
enum Step {
    Go,
    End(Result<(), Flow>),
}

/// A stop ends the loop cleanly, anything else ends it with the failure.
fn end_of(flow: Flow) -> Step {
    match flow {
        Flow::Stopped => Step::End(Ok(())),
        flow => Step::End(Err(flow)),
    }
}

fn describe_exit(status: std::io::Result<ExitStatus>) -> String {
    status.map_or_else(|e| e.to_string(), |s| s.to_string())
}

/// The three children and the clocks the loop keeps about them.
struct Running {
    engine: Child,
    gateway: Child,
    api: Child,
    ready_since: Instant,
    // Gateway and API restarts in a row; like the engine ones they are forgotten after a stable period, so that a
    // service that
    // runs for weeks is not ended by the sixth API crash of the month.
    gateway_restarts: u32,
    api_restarts: u32,
    gateway_since: Instant,
    api_since: Instant,
    stable: Duration,
    // `leleka reconfigure` leaves a request file; look for it once a second.
    requests: tokio::time::Interval,
    logs_tick: tokio::time::Interval,
    health_tick: tokio::time::Interval,
    watchdog: watchdog::Watchdog,
}

fn skipping_interval(period: Duration) -> tokio::time::Interval {
    let mut tick = tokio::time::interval(period);
    tick.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
    tick
}

impl Running {
    fn new(config: &RunConfig, now: Instant, children: [Child; 3]) -> Self {
        let health = config.health.clone();
        let [engine, gateway, api] = children;
        Self {
            engine,
            gateway,
            api,
            ready_since: now,
            gateway_restarts: 0,
            api_restarts: 0,
            gateway_since: now,
            api_since: now,
            stable: Duration::from_secs(config.restart.stable_after_s),
            requests: skipping_interval(Duration::from_secs(1)),
            logs_tick: skipping_interval(Duration::from_secs(10)),
            health_tick: skipping_interval(Duration::from_secs(health.interval_s.max(1))),
            watchdog: watchdog::Watchdog::new(watchdog::Limits {
                fail: Duration::from_secs(health.fail_s),
                max_request: Duration::from_secs(health.max_request_s),
            }),
        }
    }

    /// A recovery that succeeded forgets what the watchdog suspected; one that did not ends the loop.
    fn recovered(&mut self, result: Result<(), Flow>) -> Step {
        match result {
            Ok(()) => {
                self.watchdog.reset();
                Step::Go
            }
            Err(flow) => end_of(flow),
        }
    }
}

impl ServiceSupervisor {
    pub(super) async fn drive(&mut self, kar_fd: Option<u32>) -> Result<(), Flow> {
        // 1. the archive
        self.archive = self.prepare_archive(kar_fd).await?;
        if self.stopping() {
            return Err(Flow::Stopped);
        }
        // 2. gateway (needed for the typed load), engine, 3. public API
        let mut running = self.start_children().await?;
        // 4. supervise
        let result = self.supervise(&mut running).await?;
        // 5. drain: API first so streams end with a terminal event, then the gateway and the engine.
        self.set_phase(Phase::Draining, "draining");
        self.log.line("stopping: API, gateway, engine");
        self.kill_children(&mut [
            Some(&mut running.api),
            Some(&mut running.gateway),
            Some(&mut running.engine),
        ])
        .await;
        self.pids = [None; 3];
        result
    }

    fn daemon_args(&self) -> Vec<String> {
        vec![
            "--config".to_owned(),
            self.paths.daemon_config().display().to_string(),
        ]
    }

    fn api_args(&self) -> Vec<String> {
        vec![
            "serve".to_owned(),
            "--config".to_owned(),
            self.paths.strata_config().display().to_string(),
        ]
    }

    fn spawn_gateway(&self) -> Result<Child, Flow> {
        let program = self.paths.bin("leleka-daemon");
        self.spawn("gateway", ChildSpec::plain(&program, &self.daemon_args()))
    }

    fn spawn_api(&self) -> Result<Child, Flow> {
        let program = self.paths.bin("strata-next");
        self.spawn("api", ChildSpec::plain(&program, &self.api_args()))
    }

    async fn start_children(&mut self) -> Result<Running, Flow> {
        self.set_phase(Phase::StartingGateway, "starting the gateway");
        let mut gateway = self.spawn_gateway()?;
        self.pids[1] = gateway.id();
        let mut engine = match self.start_engine(&mut gateway).await {
            Ok(engine) => engine,
            Err(flow) => {
                self.kill_children(&mut [Some(&mut gateway)]).await;
                return Err(flow);
            }
        };
        let api = self.start_api(&mut engine, &mut gateway).await?;
        self.set_phase(Phase::Ready, "ready");
        self.log.line(&format!(
            "ready: http://{} model {} (profile {}, logs {})",
            self.api_addr,
            self.config.model_id,
            self.config.profile.name,
            self.paths.logs().display()
        ));
        Ok(Running::new(&self.config, self.clock.now(), [engine, gateway, api]))
    }

    /// The public API; the engine and the gateway are stopped when it does not come up.
    async fn start_api(&mut self, engine: &mut Child, gateway: &mut Child) -> Result<Child, Flow> {
        self.set_phase(Phase::StartingApi, "starting the API");
        let mut api = match self.spawn_api() {
            Ok(child) => child,
            Err(flow) => {
                self.kill_children(&mut [Some(engine), Some(gateway)]).await;
                return Err(flow);
            }
        };
        self.pids[2] = api.id();
        if let Err(flow) = self.wait_api_ready(&mut api).await {
            self.kill_children(&mut [Some(&mut api), Some(engine), Some(gateway)])
                .await;
            return Err(flow);
        }
        Ok(api)
    }

    /// The loop proper. `Err` leaves without the drain (a child that cannot be respawned); `Ok(result)` is drained
    /// first.
    async fn supervise(&mut self, r: &mut Running) -> Result<Result<(), Flow>, Flow> {
        loop {
            if let Step::End(result) = self.next_step(r).await? {
                return Ok(result);
            }
        }
    }

    /// Wait for the next thing that happens to the service and deal with it.
    async fn next_step(&mut self, r: &mut Running) -> Result<Step, Flow> {
        tokio::select! {
            _ = self.shutdown.changed() => Ok(Step::End(Ok(()))),
            _ = r.requests.tick() => Ok(self.on_request(r).await),
            status = r.engine.wait() => Ok(self.on_engine_exit(r, describe_exit(status)).await),
            _ = r.logs_tick.tick() => Ok(self.on_logs_tick()),
            _ = r.health_tick.tick(), if self.config.health.enabled => Ok(self.on_health_tick(r).await),
            status = r.gateway.wait() => self.on_gateway_exit(r, describe_exit(status)).await,
            status = r.api.wait() => self.on_api_exit(r, describe_exit(status)).await,
        }
    }

    async fn on_request(&mut self, r: &mut Running) -> Step {
        let request = match reconfigure::take_request(&self.paths) {
            None => return Step::Go,
            Some(Ok(request)) => request,
            Some(Err(message)) => {
                self.log.line(&format!("reconfigure: {message}"));
                self.answer("", reconfigure::State::Refused, message, false);
                return Step::Go;
            }
        };
        match self
            .reconfigure(request, &mut r.engine, &mut r.gateway, &mut r.api)
            .await
        {
            Ok(()) => {
                r.ready_since = self.clock.now();
                r.watchdog.reset();
                Step::Go
            }
            Err(flow) => end_of(flow),
        }
    }

    async fn on_engine_exit(&mut self, r: &mut Running, text: String) -> Step {
        self.log.event(
            leleka_obs::Level::Warn,
            "engine_exit",
            &[
                ("status", text.as_str().into()),
                ("restarts_total", self.restarts_total.into()),
                (
                    "msg",
                    "the API reports not-ready until the engine is back".into(),
                ),
            ],
        );
        let why = format!("the engine process exited ({text})");
        let result = self
            .recover_engine(&mut r.engine, &mut r.gateway, &mut r.ready_since, why)
            .await;
        r.recovered(result)
    }

    fn on_logs_tick(&mut self) -> Step {
        self.enforce_logs();
        self.beats += 1;
        if self.beats.is_multiple_of(3) {
            self.heartbeat();
        }
        Step::Go
    }

    async fn on_health_tick(&mut self, r: &mut Running) -> Step {
        let sample = self.sample_health().await;
        match r.watchdog.observe(self.clock.now(), &sample) {
            watchdog::Verdict::Healthy => {
                self.note_health("healthy");
                Step::Go
            }
            watchdog::Verdict::Suspect(why) => {
                if self.health_note != why {
                    self.log.event(
                        leleka_obs::Level::Warn,
                        "health",
                        &[("finding", why.as_str().into())],
                    );
                }
                self.note_health(&why);
                Step::Go
            }
            watchdog::Verdict::RestartApi(why) => self.restart_api_for(r, why).await,
            watchdog::Verdict::RestartEngine(why) => self.restart_engine_for(r, why).await,
        }
    }

    async fn restart_api_for(&mut self, r: &mut Running, why: String) -> Step {
        let fields = [("target", "api".into()), ("reason", why.as_str().into())];
        self.log.event(leleka_obs::Level::Warn, "restart", &fields);
        self.restarts_total += 1;
        self.last_restart = Some((unix_now(), why));
        r.api_since = self.clock.now();
        let result = self.restart_api(&mut r.api).await;
        r.recovered(result)
    }

    async fn restart_engine_for(&mut self, r: &mut Running, why: String) -> Step {
        let fields = [("target", "engine".into()), ("reason", why.as_str().into())];
        self.log.event(leleka_obs::Level::Warn, "restart", &fields);
        if let Err(flow) = self.hard_kill(&mut r.engine).await {
            return Step::End(Err(flow));
        }
        let result = self
            .recover_engine(&mut r.engine, &mut r.gateway, &mut r.ready_since, why)
            .await;
        r.recovered(result)
    }

    async fn on_gateway_exit(&mut self, r: &mut Running, text: String) -> Result<Step, Flow> {
        if r.gateway_since.elapsed() >= r.stable {
            r.gateway_restarts = 0;
        }
        r.gateway_restarts += 1;
        let fields = [
            ("status", text.as_str().into()),
            ("restart", r.gateway_restarts.into()),
            ("of", 3u32.into()),
        ];
        self.log
            .event(leleka_obs::Level::Warn, "gateway_exit", &fields);
        if r.gateway_restarts > 3 {
            return Ok(Step::End(fail(1, "the gateway keeps dying")));
        }
        if !self.pause(Duration::from_secs(2)).await {
            return Ok(Step::End(Ok(())));
        }
        r.gateway = self.spawn_gateway()?;
        self.pids[1] = r.gateway.id();
        r.gateway_since = self.clock.now();
        Ok(Step::Go)
    }

    async fn on_api_exit(&mut self, r: &mut Running, text: String) -> Result<Step, Flow> {
        if r.api_since.elapsed() >= r.stable {
            r.api_restarts = 0;
        }
        r.api_restarts += 1;
        let fields = [
            ("status", text.as_str().into()),
            ("restart", r.api_restarts.into()),
            ("of", 5u32.into()),
        ];
        self.log.event(leleka_obs::Level::Warn, "api_exit", &fields);
        if r.api_restarts > 5 {
            return Ok(Step::End(fail(1, "the API keeps dying")));
        }
        if !self.pause(Duration::from_secs(2)).await {
            return Ok(Step::End(Ok(())));
        }
        r.api = self.spawn_api()?;
        self.pids[2] = r.api.id();
        r.api_since = self.clock.now();
        Ok(Step::Go)
    }

    /// One look at `GET /metrics` (the control plane's own view of the worker and the active request) for the hang
    /// detector.
    pub(super) async fn sample_health(&self) -> watchdog::Sample {
        match http::get(
            self.api_addr,
            "/metrics",
            Some(&self.api_key),
            Duration::from_secs(5),
        )
        .await
        {
            Ok(response) if response.status == 200 => watchdog::parse_metrics(&response.body),
            Ok(response) => watchdog::Sample::Unreachable(format!("HTTP {}", response.status)),
            Err(why) => watchdog::Sample::Unreachable(why),
        }
    }

    /// Keep the log directory bounded (`logs.rs`).
    pub(super) fn enforce_logs(&self) {
        let policy = logs::Policy {
            limit: self
                .config
                .logs
                .limit_mib
                .saturating_mul(1 << 20)
                .max(1 << 20),
            keep: self.config.logs.keep,
        };
        for (path, outcome) in logs::enforce(&self.paths.logs(), policy) {
            match outcome {
                Ok(true) => self.log.event(
                    leleka_obs::Level::Info,
                    "log_rotated",
                    &[("file", path.display().to_string().as_str().into())],
                ),
                Ok(false) => {}
                Err(error) => self
                    .log
                    .line(&format!("cannot rotate {}: {error}", path.display())),
            }
        }
    }
}
