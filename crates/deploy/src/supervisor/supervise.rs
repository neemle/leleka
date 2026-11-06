//! The supervision loop of a running service and its health sampling.

#[allow(unused_imports)]
use super::*;

impl Supervisor {
    pub(super) async fn drive(&mut self, kar_fd: Option<u32>) -> Result<(), Flow> {
        // 1. the archive
        self.archive = match (kar_fd, self.config.profile.kar_source) {
            (Some(fd), KarSource::None) => {
                return fail(
                    2,
                    format!(
                        "descriptor {fd} was inherited but profile {} has kar_source none (no archive is used)",
                        self.config.profile.name
                    ),
                );
            }
            (None, KarSource::None) => {
                self.log.line("kar_source none: no KAR archive; the PLE rows are read from the GGUF shard (qwen4exp-native-mtp-v1)");
                None
            }
            (Some(fd), _) => {
                self.log.line(&format!(
                    "using the sealed archive descriptor {fd} inherited from the parent"
                ));
                self.archive_sparse_pin = self.sparse_pin()?;
                Some(
                    sealed::open_inherited(fd)
                        .map_err(|message| Flow::Fatal(Failure { code: 2, message }))?,
                )
            }
            (None, KarSource::Memfd) => {
                let kar = self.paths.kar();
                // `memfd_extents: ple_only`: only the byte ranges the serve path reads (about 16 GB of 55) go into the memfd.
                let sparse = self.sparse_pin()?;
                let extents = match sparse {
                    Some(_) => Some(Self::serve_extents(&kar)?),
                    None => None,
                };
                match &extents {
                    Some(list) => {
                        self.set_phase(
                            Phase::Sealing,
                            "copying the archive extents the serve path reads into a sealed memfd",
                        );
                        self.log.line(&format!(
                            "sealing {} extents ({:.2} GiB of {:.2} GiB) of {} into RAM; the rest of the memfd is a hole (once per service life)",
                            list.len(),
                            leleka_model_format::kar::extents_bytes(list) as f64 / 1073741824.0,
                            ARCHIVE_BYTES as f64 / 1073741824.0,
                            kar.display()
                        ));
                    }
                    None => {
                        self.set_phase(Phase::Sealing, "copying the archive into a sealed memfd");
                        self.log.line(&format!(
                            "sealing {} into RAM (once per service life)",
                            kar.display()
                        ));
                    }
                }
                let started = Instant::now();
                let mut preverify = self.spawn_shard_preverify();
                // A stamp of the archive file (written after a start whose engine hashed the copy) lets the engine
                // skip the hash of the memfd; it applies only if the file is still in the stamped state before
                // AND after the copy.
                let before = std::fs::File::open(&kar)
                    .and_then(|f| f.metadata())
                    .ok()
                    .and_then(|m| FileIdentity::of(&m));
                let stamped = self.config.verify_stamps
                    && before
                        .is_some_and(|id| self.stamps.trusts("kar-source", &archive_sha256(), &id));
                let log = &self.log;
                let mut progress = |done: u64, total: u64| {
                    log.line(&format!(
                        "sealing archive: {:.1} of {:.1} GiB",
                        done as f64 / 1073741824.0,
                        total as f64 / 1073741824.0
                    ));
                };
                let sealed = match &extents {
                    Some(list) => {
                        sealed::seal_extents_report(&kar, Some(ARCHIVE_BYTES), list, &mut progress)
                    }
                    None => sealed::seal_file_report(&kar, Some(ARCHIVE_BYTES), &mut progress),
                };
                if let Some(child) = preverify.as_mut() {
                    let waited = Instant::now();
                    match child.wait().await {
                        Ok(status) if status.success() => self.log.line(&format!(
                            "shards verified ({:.1}s after the copy ended)",
                            waited.elapsed().as_secs_f32()
                        )),
                        Ok(status) => {
                            return fail(
                                1,
                                format!(
                                    "a shard does not match its pinned digest ({status}); see {}",
                                    self.paths.logs().join("preverify.log").display()
                                ),
                            );
                        }
                        Err(error) => {
                            return fail(1, format!("shard verification did not finish: {error}"));
                        }
                    }
                }
                match sealed {
                    Ok((file, identity, read)) => {
                        self.log.line(&format!(
                            "sealed memfd ready in {:.1}s (read: {} blocks, {:.0} MB/s)",
                            started.elapsed().as_secs_f32(),
                            read.strategy.as_str(),
                            read.mb_per_s()
                        ));
                        if sparse.is_some() {
                            // A sparse copy says nothing about the archive file as a whole: no identity, no stamp, no attestation.
                            self.archive_sparse_pin = sparse;
                            self.source_identity = None;
                            self.archive_attested = false;
                        } else {
                            self.source_identity = identity;
                            self.archive_attested = stamped && identity == before;
                        }
                        if self.archive_attested {
                            self.log.line("the archive file matches its verification stamp: the engine will not hash the copy again");
                        }
                        Some(file)
                    }
                    Err(message) => return fail(1, format!("cannot seal the archive: {message}")),
                }
            }
            (None, KarSource::File) => None,
        };
        if self.stopping() {
            return Err(Flow::Stopped);
        }

        // 2. gateway (needed for the typed load)
        self.set_phase(Phase::StartingGateway, "starting the gateway");
        let daemon_args = vec![
            "--config".to_owned(),
            self.paths.daemon_config().display().to_string(),
        ];
        let mut gateway = self.spawn(
            "gateway",
            &self.paths.bin("leleka-daemon"),
            &daemon_args,
            &BTreeMap::new(),
            None,
        )?;
        self.pids[1] = gateway.id();
        let mut engine = match self.start_engine(&mut gateway).await {
            Ok(engine) => engine,
            Err(flow) => {
                self.kill_children(&mut [Some(&mut gateway)]).await;
                return Err(flow);
            }
        };

        // 3. public API
        self.set_phase(Phase::StartingApi, "starting the API");
        let api_args = vec![
            "serve".to_owned(),
            "--config".to_owned(),
            self.paths.strata_config().display().to_string(),
        ];
        let mut api = match self.spawn(
            "api",
            &self.paths.bin("strata-next"),
            &api_args,
            &BTreeMap::new(),
            None,
        ) {
            Ok(child) => child,
            Err(flow) => {
                self.kill_children(&mut [Some(&mut engine), Some(&mut gateway)])
                    .await;
                return Err(flow);
            }
        };
        self.pids[2] = api.id();
        if let Err(flow) = self.wait_api_ready(&mut api).await {
            self.kill_children(&mut [Some(&mut api), Some(&mut engine), Some(&mut gateway)])
                .await;
            return Err(flow);
        }
        self.set_phase(Phase::Ready, "ready");
        self.log.line(&format!(
            "ready: http://{} model {} (profile {}, logs {})",
            self.api_addr,
            self.config.model_id,
            self.config.profile.name,
            self.paths.logs().display()
        ));
        let mut ready_since = Instant::now();
        // Gateway and API restarts in a row; like the engine's they are forgotten after a stable period, so that a service that
        // runs for weeks is not ended by the sixth API crash of the month.
        let (mut gateway_restarts, mut api_restarts) = (0u32, 0u32);
        let (mut gateway_since, mut api_since) = (Instant::now(), Instant::now());
        let stable = Duration::from_secs(self.config.restart.stable_after_s);
        // `leleka reconfigure` leaves a request file; look for it once a second.
        let mut requests = tokio::time::interval(Duration::from_secs(1));
        requests.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
        let mut logs_tick = tokio::time::interval(Duration::from_secs(10));
        logs_tick.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
        let health = self.config.health.clone();
        let mut health_tick = tokio::time::interval(Duration::from_secs(health.interval_s.max(1)));
        health_tick.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
        let mut watchdog = watchdog::Watchdog::new(watchdog::Limits {
            fail: Duration::from_secs(health.fail_s),
            max_request: Duration::from_secs(health.max_request_s),
        });

        // 4. supervise
        let result: Result<(), Flow> = loop {
            tokio::select! {
                _ = self.shutdown.changed() => break Ok(()),
                _ = requests.tick() => {
                    let Some(taken) = reconfigure::take_request(&self.paths) else { continue };
                    match taken {
                        Err(message) => {
                            self.log.line(&format!("reconfigure: {message}"));
                            self.answer("", reconfigure::State::Refused, message, false);
                        }
                        Ok(request) => match self.reconfigure(request, &mut engine, &mut gateway, &mut api).await {
                            Ok(()) => {
                                ready_since = Instant::now();
                                watchdog.reset();
                            }
                            Err(Flow::Stopped) => break Ok(()),
                            Err(flow) => break Err(flow),
                        },
                    }
                }
                status = engine.wait() => {
                    let text = status.map_or_else(|e| e.to_string(), |s| s.to_string());
                    self.log.event(
                        leleka_obs::Level::Warn,
                        "engine_exit",
                        &[("status", text.as_str().into()), ("restarts_total", self.restarts_total.into()), ("msg", "the API reports not-ready until the engine is back".into())],
                    );
                    match self.recover_engine(&mut engine, &mut gateway, &mut ready_since, format!("the engine process exited ({text})")).await {
                        Ok(()) => watchdog.reset(),
                        Err(Flow::Stopped) => break Ok(()),
                        Err(flow) => break Err(flow),
                    }
                }
                _ = logs_tick.tick() => {
                    self.enforce_logs();
                    self.beats += 1;
                    if self.beats.is_multiple_of(3) {
                        self.heartbeat();
                    }
                }
                _ = health_tick.tick(), if self.config.health.enabled => {
                    let sample = self.sample_health().await;
                    match watchdog.observe(Instant::now(), &sample) {
                        watchdog::Verdict::Healthy => self.note_health("healthy"),
                        watchdog::Verdict::Suspect(why) => {
                            if self.health_note != why {
                                self.log.event(leleka_obs::Level::Warn, "health", &[("finding", why.as_str().into())]);
                            }
                            self.note_health(&why);
                        }
                        watchdog::Verdict::RestartApi(why) => {
                            self.log.event(leleka_obs::Level::Warn, "restart", &[("target", "api".into()), ("reason", why.as_str().into())]);
                            self.restarts_total += 1;
                            self.last_restart = Some((unix_now(), why));
                            api_since = Instant::now();
                            match self.restart_api(&mut api).await {
                                Ok(()) => watchdog.reset(),
                                Err(Flow::Stopped) => break Ok(()),
                                Err(flow) => break Err(flow),
                            }
                        }
                        watchdog::Verdict::RestartEngine(why) => {
                            self.log.event(leleka_obs::Level::Warn, "restart", &[("target", "engine".into()), ("reason", why.as_str().into())]);
                            if let Err(flow) = self.hard_kill(&mut engine).await {
                                break Err(flow);
                            }
                            match self.recover_engine(&mut engine, &mut gateway, &mut ready_since, why).await {
                                Ok(()) => watchdog.reset(),
                                Err(Flow::Stopped) => break Ok(()),
                                Err(flow) => break Err(flow),
                            }
                        }
                    }
                }
                status = gateway.wait() => {
                    let text = status.map_or_else(|e| e.to_string(), |s| s.to_string());
                    if gateway_since.elapsed() >= stable {
                        gateway_restarts = 0;
                    }
                    gateway_restarts += 1;
                    self.log.event(
                        leleka_obs::Level::Warn,
                        "gateway_exit",
                        &[("status", text.as_str().into()), ("restart", gateway_restarts.into()), ("of", 3u32.into())],
                    );
                    if gateway_restarts > 3 {
                        break fail(1, "the gateway keeps dying");
                    }
                    if !self.pause(Duration::from_secs(2)).await {
                        break Ok(());
                    }
                    gateway = self.spawn("gateway", &self.paths.bin("leleka-daemon"), &daemon_args, &BTreeMap::new(), None)?;
                    self.pids[1] = gateway.id();
                    gateway_since = Instant::now();
                }
                status = api.wait() => {
                    let text = status.map_or_else(|e| e.to_string(), |s| s.to_string());
                    if api_since.elapsed() >= stable {
                        api_restarts = 0;
                    }
                    api_restarts += 1;
                    self.log.event(
                        leleka_obs::Level::Warn,
                        "api_exit",
                        &[("status", text.as_str().into()), ("restart", api_restarts.into()), ("of", 5u32.into())],
                    );
                    if api_restarts > 5 {
                        break fail(1, "the API keeps dying");
                    }
                    if !self.pause(Duration::from_secs(2)).await {
                        break Ok(());
                    }
                    api = self.spawn("api", &self.paths.bin("strata-next"), &api_args, &BTreeMap::new(), None)?;
                    self.pids[2] = api.id();
                    api_since = Instant::now();
                }
            }
        };

        // 5. drain: API first so streams end with a terminal event, then the gateway and the engine.
        self.set_phase(Phase::Draining, "draining");
        self.log.line("stopping: API, gateway, engine");
        self.kill_children(&mut [Some(&mut api), Some(&mut gateway), Some(&mut engine)])
            .await;
        self.pids = [None; 3];
        result
    }

    /// One look at `GET /metrics` (the control plane's own view of the worker and the active request) for the hang detector.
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
