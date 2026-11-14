//! Loading the model into a started engine through `leleka-cli` and waiting until it is ready.

use super::{
    Child, Clock, Duration, Flow, Instant, OPERATION_FAILED, OPERATION_INDETERMINATE, Phase, ServiceSupervisor, fail,
    parse_operation, parse_operation_state, parse_runtime_status, tail_of,
};

/// The id and epoch of a `load-mtp` operation, as the CLI reports them.
type Operation = (String, String);

impl ServiceSupervisor {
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
        self.wait_gateway_connected(engine, &id).await?;
        let operation = self.request_load(&id).await?;
        self.wait_model_ready(engine, &id, operation.as_ref()).await
    }

    /// The gateway connects to the engine lazily; wait until it reports the runtime connected.
    async fn wait_gateway_connected(&mut self, engine: &mut Child, id: &str) -> Result<(), Flow> {
        let started = self.clock.now();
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
                && parse_runtime_status(&text, id).is_some_and(|(connected, _)| connected)
            {
                return Ok(());
            }
            if started.elapsed() > Duration::from_secs(120) {
                return fail(1, "the gateway did not connect to the engine within 120 s");
            }
            if !self.pause(Duration::from_secs(2)).await {
                return Err(Flow::Stopped);
            }
        }
    }

    /// The typed `load-mtp`; the operation it started, when the CLI printed one.
    async fn request_load(&mut self, id: &str) -> Result<Option<Operation>, Flow> {
        self.set_phase(
            Phase::Loading,
            "loading the model (verifies the shards and the archive)",
        );
        self.log.line(concat!(
            "loading the model: leleka-cli load-mtp (the engine verifies SHA-256 ",
            "of shards and archive; this takes minutes)"
        ));
        match self.cli(&["load-mtp", id, self.config.mtp_profile()]).await {
            Ok((true, text)) => Ok(parse_operation(&text)),
            // The CLI never retries an uncertain command; neither do we.
            Ok((false, text)) => fail(
                1,
                format!(
                    "load-mtp was refused: {}",
                    text.lines().last().unwrap_or("no output")
                ),
            ),
            Err(message) => fail(1, message),
        }
    }

    async fn wait_model_ready(
        &mut self,
        engine: &mut Child,
        id: &str,
        operation: Option<&Operation>,
    ) -> Result<(), Flow> {
        let started = self.clock.now();
        let mut last_report = self.clock.now();
        loop {
            if self.stopping() {
                return Err(Flow::Stopped);
            }
            self.fail_if_engine_exited(engine)?;
            if self.model_is_ready(id).await {
                self.log.line(&format!(
                    "model loaded in {:.0}s",
                    started.elapsed().as_secs_f32()
                ));
                return Ok(());
            }
            self.check_load_progress(id, operation, started).await?;
            if last_report.elapsed() >= Duration::from_secs(30) {
                last_report = self.clock.now();
                self.say_still_loading(started);
            }
            if !self.pause(Duration::from_secs(3)).await {
                return Err(Flow::Stopped);
            }
        }
    }

    /// The load has not been refused, and its time is not up.
    async fn check_load_progress(
        &self,
        id: &str,
        operation: Option<&Operation>,
        started: Instant,
    ) -> Result<(), Flow> {
        self.check_load_not_failed(id, operation).await?;
        self.check_load_deadline(started)
    }

    fn say_still_loading(&self, started: Instant) {
        self.log.line(&format!(
            "still loading ({:.0}s)",
            started.elapsed().as_secs_f32()
        ));
    }

    fn fail_if_engine_exited(&self, engine: &mut Child) -> Result<(), Flow> {
        if let Ok(Some(status)) = engine.try_wait() {
            return fail(
                1,
                format!(
                    "the engine exited ({status}) while loading; see {}",
                    self.paths.logs().join("engine.log").display()
                ),
            );
        }
        Ok(())
    }

    async fn model_is_ready(&self, id: &str) -> bool {
        matches!(self.cli(&["status"]).await, Ok((true, text))
            if parse_runtime_status(&text, id).is_some_and(|(_, ready)| ready))
    }

    /// The engine process stays up when its load fails; the operation record says so. Do not wait
    /// out the timeout for a load that has already been refused.
    async fn check_load_not_failed(
        &self,
        id: &str,
        operation: Option<&Operation>,
    ) -> Result<(), Flow> {
        if let Some((operation_id, epoch)) = operation
            && let Ok((true, text)) = self.cli(&["operation", id, operation_id, epoch]).await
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
        Ok(())
    }

    fn check_load_deadline(&self, started: Instant) -> Result<(), Flow> {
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
        Ok(())
    }
}
