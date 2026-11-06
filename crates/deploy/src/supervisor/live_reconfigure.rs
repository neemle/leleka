//! Applying a reconfigure request to the running service (budget changes restart only the engine).

use super::*;

impl Supervisor {
    /// A `leleka reconfigure` request.
    ///
    /// Settings alone were applied to the live engine by the CLI; only the configuration in force is updated (and written when
    /// asked). A budget or preset change restarts the engine process, and only that: the sealed archive descriptor this
    /// process holds goes to the new engine, the gateway and the API keep their processes and ports. The planner checks the
    /// request twice, first without disturbing the service (only what is impossible even with the engine gone is refused), then
    /// with the engine stopped and the real free memory of the host. Whatever goes wrong after the stop, the previous settings
    /// are started again. `Err` only when no engine can be started at all.
    pub(super) async fn reconfigure(
        &mut self,
        request: reconfigure::Request,
        engine: &mut Child,
        gateway: &mut Child,
        api: &mut Child,
    ) -> Result<(), Flow> {
        let id = request.id.clone();
        self.log.line(&format!(
            "reconfigure {id}: budget {:?} GiB, preset {:?}, settings {}, persist {}",
            request.gpu_budget_gib,
            request.preset.map(|p| p.as_str()),
            serde_json::Value::Object(request.settings.clone()),
            request.persist
        ));
        if !request.needs_restart() {
            self.record_settings_only(&request);
            return Ok(());
        }
        let resident = self.archive.is_some();
        if self.refused_before_stopping(&request, resident) {
            return Ok(());
        }
        self.stop_engine_for(&request, engine).await;
        let verdict = self.plan_on_stopped_host(&request, resident).await?;
        let previous = self.config.clone();
        let refusal = match verdict {
            Ok(planned) => {
                let started = self
                    .start_reconfigured(planned.config, &request, &previous, (engine, gateway, api))
                    .await?;
                match started {
                    None => return Ok(()),
                    Some(failed) => failed,
                }
            }
            Err(why) => why,
        };
        self.restore_previous(previous, &request, refusal, engine, gateway)
            .await
    }

    /// Settings alone: only the configuration in force changes (and the file, when asked).
    fn record_settings_only(&mut self, request: &reconfigure::Request) {
        let id = &request.id;
        let mut next = self.config.clone();
        match reconfigure::record_settings(&mut next, &request.settings) {
            Err(why) => self.answer(id, reconfigure::State::Refused, why, false),
            Ok(changed) => {
                self.config = next;
                let (persisted, note) = self.persist_note(request.persist);
                self.answer(
                    id,
                    reconfigure::State::Done,
                    format!("recorded {changed:?}; {note}"),
                    persisted,
                );
            }
        }
    }

    /// Write the configuration when asked: whether it was written, and the words for the answer.
    fn persist_note(&self, persist: bool) -> (bool, String) {
        if !persist {
            return (false, "in force until the service restarts".to_owned());
        }
        match reconfigure::persist(&self.paths, &self.config) {
            Ok(()) => (true, "written to leleka.json".to_owned()),
            Err(why) => (false, format!("not persisted: {why}")),
        }
    }

    /// The first planning, without disturbing the service. True when the request was answered (refused or already in force).
    fn refused_before_stopping(&mut self, request: &reconfigure::Request, resident: bool) -> bool {
        let id = &request.id;
        let facts = self.host_facts();
        match reconfigure::plan(
            &self.config,
            request,
            &reconfigure::optimistic(&facts),
            resident,
        ) {
            Err(why) => {
                self.log.line(&format!(
                    "reconfigure {id} refused before any change: {why}"
                ));
                self.answer(
                    id,
                    reconfigure::State::Refused,
                    format!("{why}; nothing was changed"),
                    false,
                );
                true
            }
            Ok(planned) if planned.unchanged => {
                self.answer(
                    id,
                    reconfigure::State::Done,
                    "the engine already runs with these settings",
                    false,
                );
                true
            }
            Ok(_) => false,
        }
    }

    async fn stop_engine_for(&mut self, request: &reconfigure::Request, engine: &mut Child) {
        self.answer(
            &request.id,
            reconfigure::State::Running,
            "stopping the engine",
            false,
        );
        self.set_phase(
            Phase::EngineRestarting,
            "reconfiguring: restarting the engine",
        );
        self.log.line(
            "reconfigure: stopping the engine (the sealed archive stays with the supervisor)",
        );
        self.kill_children(&mut [Some(&mut *engine)]).await;
        self.pids[0] = None;
    }

    /// The memory of the card returns when the process is gone; give the driver a moment before asking what is free.
    async fn plan_on_stopped_host(
        &mut self,
        request: &reconfigure::Request,
        resident: bool,
    ) -> Result<Result<reconfigure::Planned, String>, Flow> {
        let mut verdict = Err(String::new());
        for attempt in 0..10 {
            if !self.pause(Duration::from_secs(1)).await {
                return Err(Flow::Stopped);
            }
            verdict = reconfigure::plan(&self.config, request, &self.host_facts(), resident);
            let waiting_for_vram = matches!(&verdict, Err(why) if why.starts_with("GPU memory"));
            if !waiting_for_vram || attempt == 9 {
                break;
            }
        }
        Ok(verdict)
    }

    /// Start the engine with the planned configuration. `None`: it runs and the request is answered; `Some`: why it did not.
    async fn start_reconfigured(
        &mut self,
        planned: RunConfig,
        request: &reconfigure::Request,
        previous: &RunConfig,
        (engine, gateway, api): (&mut Child, &mut Child, &mut Child),
    ) -> Result<Option<String>, Flow> {
        self.config = planned;
        self.log.line(&format!(
            "reconfigure: starting the engine with {}",
            reconfigure::effective(&self.config)
        ));
        match self.start_engine(gateway).await {
            Ok(child) => {
                *engine = child;
                let (persisted, note) = self.persist_note(request.persist);
                // the API advertises the context of strata.json: follow it
                if persisted
                    && self.config.profile.context_tokens != previous.profile.context_tokens
                {
                    self.restart_api(api).await?;
                }
                self.set_phase(Phase::Ready, "ready (engine reconfigured)");
                self.log.line("reconfigure: done");
                self.answer(
                    &request.id,
                    reconfigure::State::Done,
                    format!("the engine runs with the new settings; {note}"),
                    persisted,
                );
                Ok(None)
            }
            Err(Flow::Stopped) => Err(Flow::Stopped),
            Err(Flow::Fatal(failure)) => Ok(Some(failure.message)),
        }
    }

    /// Refused on the stopped host, or the new engine did not come up: put the previous engine back.
    async fn restore_previous(
        &mut self,
        previous: RunConfig,
        request: &reconfigure::Request,
        refusal: String,
        engine: &mut Child,
        gateway: &mut Child,
    ) -> Result<(), Flow> {
        let id = &request.id;
        self.config = previous;
        self.log.line(&format!(
            "reconfigure {id}: {refusal}; restoring the previous settings"
        ));
        let child = match self.start_engine(gateway).await {
            Ok(child) => child,
            Err(flow) => {
                let why = format!("{refusal}; the previous settings could not be restored either");
                self.answer(id, reconfigure::State::Failed, why, false);
                return Err(flow);
            }
        };
        *engine = child;
        self.set_phase(Phase::Ready, "ready (previous settings restored)");
        self.answer(
            id,
            reconfigure::State::Refused,
            format!("{refusal}; the previous settings are back"),
            false,
        );
        Ok(())
    }
}
