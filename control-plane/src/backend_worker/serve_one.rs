//! Moved out of the parent module by STRA-338: fn serve_one, fn serve_one_inner.

#[allow(unused_imports)]
use super::*;

/// One generation, from the contract request to the terminal event the HTTP layer sees, plus its record.
pub(super) async fn serve_one(
    engine: &Engine,
    config: &BackendWorkerConfig,
    status: &RwLock<WorkerStatus>,
    shutdown: &mut watch::Receiver<bool>,
    command: &mut GenerationCommand,
    loaded: &api::LoadedModel,
) -> Served {
    let served = serve_one_inner(engine, config, status, shutdown, command, loaded).await;
    let obs = &command.request.obs;
    match &served {
        Served::Lost(reason) => {
            obs.error(reason);
            obs.engine_restarted();
        }
        Served::Shutdown => obs.error("the service is shutting down"),
        Served::Done => {}
    }
    obs.finalize();
    served
}

pub(super) async fn serve_one_inner(
    engine: &Engine,
    config: &BackendWorkerConfig,
    status: &RwLock<WorkerStatus>,
    shutdown: &mut watch::Receiver<bool>,
    command: &mut GenerationCommand,
    loaded: &api::LoadedModel,
) -> Served {
    let request = match prepare(config, &command.request).await {
        Ok(request) => request,
        Err(message) => {
            fail_command(command, message).await;
            return Served::Done;
        }
    };
    let id = request.request_id.clone();
    let counted_input = u64::try_from(command.request.token_ids.len()).unwrap_or(u64::MAX);
    status.write().await.metrics.start();
    command.request.obs.engine_start();
    // The line is written once the engine has the request (its time is taken now), so a slow log sink cannot delay the start.
    let start_ms = crate::worker::unix_ms();
    let max_new = request.max_output_tokens;
    let started = command.request.obs.now();
    let start = {
        let _span = crate::stage_trace::span("engine_start");
        let model = loaded.clone();
        on_engine(engine, move |backend| {
            backend.start_generation(&model, request)
        })
        .await
    };
    if leleka_obs::settings().legacy {
        // parsed by the lab scripts (scripts/cp/live_report.py, scripts/e2e/analyze_session.py)
        leleka_obs::legacy_line(&format!(
            "generation start: t_unix_ms={start_ms} prompt_tokens={counted_input} max_new={max_new}"
        ));
    }
    let stream = match start {
        Ok(Ok(stream)) => stream,
        Ok(Err(error)) => {
            status.write().await.metrics.fail();
            let message = format!("engine refused the generation: {error}");
            fail_command(command, message.clone()).await;
            return if error.code == api::ErrorCode::BackendUnavailable {
                Served::Lost(message)
            } else {
                Served::Done
            };
        }
        Err(message) => {
            status.write().await.metrics.fail();
            fail_command(command, message.clone()).await;
            return Served::Lost(message);
        }
    };

    // The contract stream blocks; a thread moves it onto an async channel. Dropping the receiver
    // ends the thread, and dropping the stream tells the engine nobody is listening.
    let (pump, mut events) = mpsc::channel::<Result<api::GenerationEvent, api::StreamError>>(16);
    std::thread::spawn(move || {
        let mut stream = stream;
        loop {
            match stream.recv() {
                Ok(Some(event)) => {
                    let last = matches!(event, api::GenerationEvent::Terminal(_));
                    if pump.blocking_send(Ok(event)).is_err() || last {
                        return;
                    }
                }
                Ok(None) => return,
                Err(error) => {
                    let _ = pump.blocking_send(Err(error));
                    return;
                }
            }
        }
    });

    let mut stops = leleka_serving_policy::stop::LiteralStops::new(&STOP_LITERALS);
    let mut buffered: Vec<Event> = Vec::new();
    let mut usage: Option<api::Usage> = None;
    let mut cancel: Option<Cancel> = None;
    let mut first_delta: Option<Instant> = None;
    let mut delivered: u64 = 0;
    let mut last_progress = Instant::now();
    let deadline = config.generation_timeout.map(|limit| started + limit);
    let mut drain_deadline: Option<Instant> = None;
    let mut ticker = tokio::time::interval(Duration::from_secs(1));
    ticker.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
    ticker.reset();

    macro_rules! begin_cancel {
        ($cause:expr) => {{
            cancel = Some($cause);
            drain_deadline = Some(Instant::now() + config.cancel_drain_timeout);
            trigger_cancel(engine, &id).await;
        }};
    }

    loop {
        let item = tokio::select! {
            biased;
            _ = shutdown.changed() => {
                trigger_cancel(engine, &id).await;
                return Served::Shutdown;
            }
            _ = tokio::time::sleep_until(drain_deadline.unwrap_or_else(Instant::now)), if drain_deadline.is_some() => {
                status.write().await.metrics.fail();
                let message = match cancel.take() {
                    Some(Cancel::Failure(message)) => message,
                    _ => "engine did not terminate the generation after it was cancelled".to_owned(),
                };
                fail_command(command, message.clone()).await;
                return Served::Lost(message);
            }
            _ = tokio::time::sleep_until(deadline.unwrap_or_else(Instant::now)), if deadline.is_some() && cancel.is_none() => {
                begin_cancel!(Cancel::Failure(
                    "generation exceeded configured execution deadline".to_owned()
                ));
                continue;
            }
            _ = command.result.closed(), if cancel.is_none() => {
                begin_cancel!(Cancel::Client);
                continue;
            }
            _ = ticker.tick(), if config.stall_timeout.is_some() && cancel.is_none() => {
                if let Some(limit) = config.stall_timeout
                    && last_progress.elapsed() >= limit
                {
                    begin_cancel!(Cancel::Failure(format!(
                        "engine made no progress for {} s during a request (stall watchdog)",
                        last_progress.elapsed().as_secs()
                    )));
                }
                continue;
            }
            item = events.recv() => item,
        };
        last_progress = Instant::now();
        let event = match item {
            Some(Ok(event)) => event,
            Some(Err(api::StreamError::MissingTerminal)) | None => {
                status.write().await.metrics.fail();
                let message = match cancel.take() {
                    Some(Cancel::Failure(message)) => message,
                    _ => "engine stream ended without a terminal event".to_owned(),
                };
                fail_command(command, message.clone()).await;
                return Served::Lost(message);
            }
        };
        match event {
            api::GenerationEvent::TextDelta { text } => {
                if cancel.is_some() {
                    continue;
                }
                if first_delta.is_none() {
                    command.request.obs.first_token();
                }
                first_delta.get_or_insert_with(Instant::now);
                let piece = stops.push(&text);
                if !piece.emit.is_empty() {
                    let retokenize = crate::stage_trace::time("delta_retokenize", || {
                        text_tokens(&config.tokenizer, &piece.emit)
                    });
                    match retokenize {
                        Ok(ids) => {
                            for id in ids {
                                delivered += 1;
                                deliver(command, &mut buffered, Event::Token(id)).await;
                            }
                        }
                        Err(message) => {
                            begin_cancel!(Cancel::Failure(message));
                            continue;
                        }
                    }
                }
                if piece.stopped {
                    begin_cancel!(Cancel::Marker);
                }
            }
            api::GenerationEvent::Usage(report) => usage = Some(report),
            api::GenerationEvent::ToolCallDelta { .. } => {
                if cancel.is_none() {
                    begin_cancel!(Cancel::Failure(
                        "the engine sent a tool-call delta although it advertises native tool calls as unsupported".to_owned()
                    ));
                }
            }
            api::GenerationEvent::Terminal(terminal) => {
                return conclude(
                    command,
                    status,
                    buffered,
                    terminal,
                    Conclusion {
                        cancel,
                        stops: &mut stops,
                        usage,
                        delivered,
                        started,
                        first_delta,
                        counted_input,
                        tokenizer: &config.tokenizer,
                    },
                )
                .await;
            }
        }
    }
}
