//! Moved out of the parent module by STRA-338: fn run_backend_worker, fn refresh_prefix_view, fn trigger_cancel, fn fail_command.

#[allow(unused_imports)]
use super::*;

pub async fn run_backend_worker(
    backend: Box<dyn api::Backend>,
    config: BackendWorkerConfig,
    status: Arc<RwLock<WorkerStatus>>,
    mut shutdown: watch::Receiver<bool>,
    mut requests: mpsc::Receiver<GenerationCommand>,
    mut control: mpsc::Receiver<Control>,
) {
    let engine: Engine = Arc::new(Mutex::new(backend));
    let mut waiting: Vec<LoadReply> = Vec::new();
    let mut attached_before = false;
    let mut requests_closed = false;
    let mut control_closed = false;
    'attach: loop {
        update(
            &status,
            if attached_before {
                WorkerState::Restarting
            } else {
                WorkerState::Starting
            },
            None,
        )
        .await;
        // Fail what queued up while the engine was away; nothing is replayed.
        while let Ok(command) = requests.try_recv() {
            command
                .request
                .obs
                .error("worker is restarting; request was not replayed");
            command.request.obs.finalize();
            send_failure(
                command.result,
                "worker is restarting; request was not replayed".to_owned(),
            )
            .await;
        }
        let loaded = loop {
            let model = config.model.clone();
            let runtime = config.runtime.clone();
            match on_engine(&engine, move |backend| backend.load(model, runtime)).await {
                Ok(Ok(loaded))
                    if loaded
                        .validate_for_load(&config.model, &config.runtime)
                        .is_ok() =>
                {
                    break loaded;
                }
                Ok(Ok(_)) => crate::elog!(
                    "the engine returned a load result that does not match the request"
                ),
                Ok(Err(error)) => leleka_obs::info(
                    "api",
                    "engine_wait",
                    &[("reason", error.to_string().as_str().into())],
                ),
                Err(error) => leleka_obs::info(
                    "api",
                    "engine_wait",
                    &[("reason", error.to_string().as_str().into())],
                ),
            }
            let retry = tokio::time::sleep(config.attach_retry);
            tokio::pin!(retry);
            loop {
                tokio::select! {
                    biased;
                    _ = shutdown.changed() => {
                        update(&status, WorkerState::Stopping, None).await;
                        return;
                    }
                    _ = &mut retry => break,
                    message = control.recv(), if !control_closed => match message {
                        Some(Control::Load { reply }) => waiting.push(reply),
                        Some(Control::Reconfigure { reply, .. }) => crate::worker::reconfigure_unavailable(reply, "the worker is not attached to the engine"),
                        Some(Control::Unload { reply, .. }) => {
                            let _ = reply.send(leleka_serving_policy::idle::Outcome::NotLoaded);
                        }
                        None => control_closed = true,
                    },
                    command = requests.recv(), if !requests_closed => match command {
                        Some(command) => {
                            command.request.obs.error("worker is not attached to the engine; request was not replayed");
                            command.request.obs.finalize();
                            send_failure(
                                command.result,
                                "worker is not attached to the engine; request was not replayed".to_owned(),
                            )
                            .await
                        }
                        None => requests_closed = true,
                    },
                }
            }
        };
        attached_before = true;
        crate::request_log::note_engine_attached();
        update(&status, WorkerState::Ready, Some(config.max_context)).await;
        status.write().await.output_cap = Some(config.max_output_tokens);
        status.write().await.text_level_engine = true;
        status.write().await.last_activity = Some(Instant::now());
        for reply in waiting.drain(..) {
            let _ = reply.send(Ok(()));
        }
        let mut health = tokio::time::interval(config.health_interval);
        health.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
        health.reset();
        loop {
            tokio::select! {
                biased;
                _ = shutdown.changed() => {
                    update(&status, WorkerState::Stopping, None).await;
                    return;
                }
                _ = health.tick() => {
                    let wanted = config.model.clone();
                    let present = on_engine(&engine, move |backend| backend.capabilities().supports(&wanted)).await;
                    if present != Ok(true) {
                        crate::request_log::note_engine_lost("the runtime no longer reports the model as loaded");
                        update(&status, WorkerState::Failed, None).await;
                        continue 'attach;
                    }
                    refresh_prefix_view(&engine, &config).await;
                }
                message = control.recv(), if !control_closed => match message {
                    Some(Control::Load { reply }) => {
                        let _ = reply.send(Ok(()));
                    }
                    Some(Control::Reconfigure { settings, reply }) => {
                        // Requests that arrive meanwhile wait in the queue: the engine reopens its serve stack in tens of seconds.
                        let answer = match on_engine(&engine, move |backend| backend.reconfigure(&settings)).await {
                            Ok(Ok(effective)) => Ok(effective),
                            Ok(Err(error)) => Err((
                                match error.code {
                                    api::ErrorCode::InvalidRequest => 400,
                                    api::ErrorCode::UnsupportedModel => 501,
                                    api::ErrorCode::ResourceExhausted => 409,
                                    api::ErrorCode::BackendUnavailable => 503,
                                    api::ErrorCode::Internal => 500,
                                },
                                error.message,
                            )),
                            Err(message) => Err((500, message)),
                        };
                        let _ = reply.send(answer);
                        refresh_prefix_view(&engine, &config).await;
                    }
                    Some(Control::Unload { reply, .. }) => {
                        // The runtime's lifecycle belongs to its operator (leleka-cli), not to HTTP.
                        let _ = reply.send(leleka_serving_policy::idle::Outcome::Unsupported);
                    }
                    None => control_closed = true,
                },
                command = requests.recv(), if !requests_closed => {
                    let Some(mut command) = command else {
                        requests_closed = true;
                        continue;
                    };
                    if command.result.is_closed()
                        || command.queue.take().is_some_and(|ticket| !ticket.claim())
                    {
                        continue;
                    }
                    status.write().await.last_activity = Some(command.request.obs.now());
                    let _activity = command.activity.take();
                    match serve_one(&engine, &config, &status, &mut shutdown, &mut command, &loaded)
                        .await
                    {
                        Served::Done => {
                            status.write().await.last_activity = Some(command.request.obs.now());
                            refresh_prefix_view(&engine, &config).await;
                        }
                        Served::Shutdown => {
                            update(&status, WorkerState::Stopping, None).await;
                            return;
                        }
                        Served::Lost(reason) => {
                            crate::request_log::note_engine_lost(&reason);
                            update(&status, WorkerState::Failed, None).await;
                            continue 'attach;
                        }
                    }
                }
            }
        }
    }
}

/// Copy the engine's prefix-cache summary into the view the status endpoint reads.
pub(super) async fn refresh_prefix_view(engine: &Engine, config: &BackendWorkerConfig) {
    if let Some(view) = &config.prefix_view {
        let summary = on_engine(engine, |backend| backend.prefix_cache_summary())
            .await
            .ok()
            .flatten();
        view.set(summary);
    }
    if let Some(view) = &config.memory_view {
        let report = on_engine(engine, |backend| backend.memory_report())
            .await
            .ok()
            .flatten();
        view.set(report);
        let telemetry = on_engine(engine, |backend| backend.telemetry_report())
            .await
            .ok()
            .flatten();
        view.set_telemetry(telemetry);
    }
}

pub(super) async fn trigger_cancel(engine: &Engine, request_id: &str) {
    let id = request_id.to_owned();
    // The engine may already have finished; "not active" is not an error here.
    let _ = on_engine(engine, move |backend| backend.cancel(&id)).await;
}

/// Fail a queued request: the client gets `message`, the request record gets its class.
pub(super) async fn fail_command(command: &mut GenerationCommand, message: String) {
    command.request.obs.error(&message);
    send_failure(command.result.take(), message).await;
}
