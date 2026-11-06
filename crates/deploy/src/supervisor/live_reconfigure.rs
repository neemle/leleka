//! Applying a reconfigure request to the running service (budget changes restart only the engine).

#[allow(unused_imports)]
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
            let mut next = self.config.clone();
            match reconfigure::record_settings(&mut next, &request.settings) {
                Err(why) => self.answer(&id, reconfigure::State::Refused, why, false),
                Ok(changed) => {
                    self.config = next;
                    let (persisted, note) = if request.persist {
                        match reconfigure::persist(&self.paths, &self.config) {
                            Ok(()) => (true, "written to leleka.json".to_owned()),
                            Err(why) => (false, format!("not persisted: {why}")),
                        }
                    } else {
                        (false, "in force until the service restarts".to_owned())
                    };
                    self.answer(
                        &id,
                        reconfigure::State::Done,
                        format!("recorded {changed:?}; {note}"),
                        persisted,
                    );
                }
            }
            return Ok(());
        }
        let resident = self.archive.is_some();
        let facts = self.host_facts();
        match reconfigure::plan(
            &self.config,
            &request,
            &reconfigure::optimistic(&facts),
            resident,
        ) {
            Err(why) => {
                self.log.line(&format!(
                    "reconfigure {id} refused before any change: {why}"
                ));
                self.answer(
                    &id,
                    reconfigure::State::Refused,
                    format!("{why}; nothing was changed"),
                    false,
                );
                return Ok(());
            }
            Ok(planned) if planned.unchanged => {
                self.answer(
                    &id,
                    reconfigure::State::Done,
                    "the engine already runs with these settings",
                    false,
                );
                return Ok(());
            }
            Ok(_) => {}
        }
        self.answer(
            &id,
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
        // The memory of the card returns when the process is gone; give the driver a moment before asking what is free.
        let mut verdict = Err(String::new());
        for attempt in 0..10 {
            if !self.pause(Duration::from_secs(1)).await {
                return Err(Flow::Stopped);
            }
            verdict = reconfigure::plan(&self.config, &request, &self.host_facts(), resident);
            let waiting_for_vram = matches!(&verdict, Err(why) if why.starts_with("GPU memory"));
            if !waiting_for_vram || attempt == 9 {
                break;
            }
        }
        let previous = self.config.clone();
        let refusal = match verdict {
            Ok(planned) => {
                self.config = planned.config;
                self.log.line(&format!(
                    "reconfigure: starting the engine with {}",
                    reconfigure::effective(&self.config)
                ));
                match self.start_engine(gateway).await {
                    Ok(child) => {
                        *engine = child;
                        let mut persisted = false;
                        let mut note = "in force until the service restarts".to_owned();
                        if request.persist {
                            match reconfigure::persist(&self.paths, &self.config) {
                                Ok(()) => {
                                    persisted = true;
                                    note = "written to leleka.json".to_owned();
                                    // the API advertises the context of strata.json: follow it
                                    if self.config.profile.context_tokens
                                        != previous.profile.context_tokens
                                    {
                                        self.restart_api(api).await?;
                                    }
                                }
                                Err(why) => note = format!("not persisted: {why}"),
                            }
                        }
                        self.set_phase(Phase::Ready, "ready (engine reconfigured)");
                        self.log.line("reconfigure: done");
                        self.answer(
                            &id,
                            reconfigure::State::Done,
                            format!("the engine runs with the new settings; {note}"),
                            persisted,
                        );
                        return Ok(());
                    }
                    Err(Flow::Stopped) => return Err(Flow::Stopped),
                    Err(Flow::Fatal(failure)) => failure.message,
                }
            }
            Err(why) => why,
        };
        // Refused on the stopped host, or the new engine did not come up: put the previous engine back.
        self.config = previous;
        self.log.line(&format!(
            "reconfigure {id}: {refusal}; restoring the previous settings"
        ));
        let child = match self.start_engine(gateway).await {
            Ok(child) => child,
            Err(flow) => {
                let why = format!("{refusal}; the previous settings could not be restored either");
                self.answer(&id, reconfigure::State::Failed, why, false);
                return Err(flow);
            }
        };
        *engine = child;
        self.set_phase(Phase::Ready, "ready (previous settings restored)");
        self.answer(
            &id,
            reconfigure::State::Refused,
            format!("{refusal}; the previous settings are back"),
            false,
        );
        Ok(())
    }
}
