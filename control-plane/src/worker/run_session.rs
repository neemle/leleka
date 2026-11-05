//! Moved out of the parent module by STRA-338: fn run_session, fn add_opt.

#[allow(unused_imports)]
use super::*;

pub(super) async fn run_session(
    config: &WorkerConfig,
    status: &RwLock<WorkerStatus>,
    shutdown: &mut watch::Receiver<bool>,
    requests: &mut mpsc::Receiver<GenerationCommand>,
    control: &mut mpsc::Receiver<Control>,
    inbox: &mut Option<GenerationCommand>,
    waiting: &mut Vec<LoadReply>,
) -> SessionExit {
    if *shutdown.borrow() {
        update(status, WorkerState::Stopping, None).await;
        return SessionExit::Stopped;
    }
    update(status, WorkerState::Starting, None).await;
    let mut command = Command::new(&config.executable);
    if let Some(selection) = &config.cuda_memory {
        if let Err(error) = selection.recheck().await {
            crate::elog!("GPU admission failed before worker spawn: {error}");
            update(status, WorkerState::Failed, None).await;
            return SessionExit::StartupFailed;
        }
        command.env("CUDA_VISIBLE_DEVICES", &selection.uuid);
    }
    if *shutdown.borrow() {
        update(status, WorkerState::Stopping, None).await;
        return SessionExit::Stopped;
    }
    let mut child = match command
        .arg("--serve")
        .args(&config.args)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::inherit())
        .kill_on_drop(true)
        .spawn()
    {
        Ok(child) => child,
        Err(error) => {
            crate::elog!("failed to start Strata engine: {error}");
            update(status, WorkerState::Failed, None).await;
            return SessionExit::StartupFailed;
        }
    };

    // Keep stdin outside Child: Child::wait closes any stdin it still owns.
    let mut stdin = child.stdin.take();
    let stdout = child.stdout.take().expect("piped engine stdout");
    let mut lines = BufReader::new(stdout).lines();
    let startup_deadline = tokio::time::sleep(config.startup_timeout);
    tokio::pin!(startup_deadline);
    let mut requests_closed = false;
    let mut control_closed = false;
    let max_context = loop {
        let line = tokio::select! {
            biased;
            _ = shutdown.changed() => {
                update(status, WorkerState::Stopping, None).await;
                stop(&mut child, &mut stdin).await;
                return SessionExit::Stopped;
            }
            _ = &mut startup_deadline => {
                crate::elog!("Strata engine did not become ready before the startup timeout");
                stop(&mut child, &mut stdin).await;
                update(status, WorkerState::Failed, None).await;
                return SessionExit::StartupFailed;
            }
            message = control.recv(), if !control_closed => {
                match message {
                    Some(Control::Reconfigure { reply, .. }) => reconfigure_unavailable(reply, "the engine is starting"),
                    // A load that arrives while the engine starts is answered at READY.
                    Some(Control::Load { reply }) => waiting.push(reply),
                    Some(Control::Unload { reply, .. }) => {
                        let _ = reply.send(leleka_serving_policy::idle::Outcome::Busy);
                    }
                    None => control_closed = true,
                }
                continue;
            }
            command = requests.recv(), if !requests_closed => {
                match command {
                    Some(command) => send_failure(command.result,
                        "worker is starting; request was not replayed".to_owned()).await,
                    None => requests_closed = true,
                }
                continue;
            }
            line = lines.next_line() => line,
        };
        match line {
            Ok(Some(line)) if line.starts_with("READY") => {
                if let Some(max_context) = parse_ready(&line) {
                    update(status, WorkerState::Ready, Some(max_context)).await;
                    status.write().await.last_activity = Some(tokio::time::Instant::now());
                    for reply in waiting.drain(..) {
                        let _ = reply.send(Ok(()));
                    }
                    break max_context;
                }
                crate::elog!("Strata engine sent an invalid READY line");
                stop(&mut child, &mut stdin).await;
                update(status, WorkerState::Failed, None).await;
                return SessionExit::StartupFailed;
            }
            Ok(Some(_)) => {}
            Ok(None) => {
                crate::elog!("Strata engine exited before READY");
                terminate(&mut child, &mut stdin).await;
                update(status, WorkerState::Failed, None).await;
                return SessionExit::StartupFailed;
            }
            Err(error) => {
                crate::elog!("failed to read Strata engine output: {error}");
                stop(&mut child, &mut stdin).await;
                update(status, WorkerState::Failed, None).await;
                return SessionExit::StartupFailed;
            }
        }
    };

    loop {
        tokio::select! {
            _ = shutdown.changed() => {
                update(status, WorkerState::Stopping, None).await;
                stop(&mut child, &mut stdin).await;
                return SessionExit::Stopped;
            },
            result = child.wait() => {
                crate::elog!("Strata engine exited: {result:?}");
                update(status, WorkerState::Failed, None).await;
                return SessionExit::RuntimeFailed;
            },
            message = control.recv(), if !control_closed => {
                match message {
                    Some(Control::Reconfigure { reply, .. }) => reconfigure_unavailable(reply, "this engine cannot be reconfigured at run time"),
                    Some(Control::Load { reply }) => {
                        let _ = reply.send(Ok(()));
                    }
                    Some(Control::Unload { idle_for, reply }) => {
                        let idle_s = status
                            .read()
                            .await
                            .last_activity
                            .map_or(f64::MAX, |at| at.elapsed().as_secs_f64());
                        let outcome = leleka_serving_policy::idle::decide(
                            leleka_serving_policy::idle::Situation {
                                supported: true,
                                loaded: true,
                                busy: inbox.is_some() || !requests.is_empty(),
                                idle_s,
                            },
                            idle_for.map(|d| d.as_secs_f64()),
                        );
                        if outcome == leleka_serving_policy::idle::Outcome::Unloaded {
                            update(status, WorkerState::Unloaded, None).await;
                            stop(&mut child, &mut stdin).await;
                            if let Some(vision) = &config.vision {
                                vision.unload().await;
                            }
                            let _ = reply.send(outcome);
                            return SessionExit::Unloaded;
                        }
                        let _ = reply.send(outcome);
                    }
                    None => control_closed = true,
                }
            },
            command = async {
                match inbox.take() {
                    Some(command) => Some(command),
                    None => requests.recv().await,
                }
            }, if !requests_closed => {
                match command {
                    Some(mut command) => {
                        if command.result.is_closed() || command.queue.take().is_some_and(|ticket| !ticket.claim()) {
                            continue;
                        }
                        status.write().await.last_activity = Some(tokio::time::Instant::now());
                        // Retain the command activity until protocol cleanup,
                        // including STOP/QUIT and failed-process termination.
                        let _activity = command.activity.take();
                        // The encoder and the engine never use the GPU at the same time.
                        let _turn = match &config.vision {
                            Some(vision) => Some(vision.gate.clone().lock_owned().await),
                            None => None,
                        };
                        tokio::select! {
                            (timed_out, result) = async {
                                let generation = generate(&mut stdin, &mut lines, &mut command, max_context, status, config.stall_timeout);
                                match config.generation_timeout {
                                    Some(duration) => match timeout(duration, generation).await {
                                        Ok(result) => (false, result),
                                        Err(_) => (true, Err("generation exceeded configured execution deadline".to_owned())),
                                    },
                                    None => (false, generation.await),
                                }
                            } => {
                                if let Err(error) = result {
                                    crate::wlog!("Strata engine protocol failed: {error}");
                                    command.request.obs.error(&error);
                                    command.request.obs.engine_restarted();
                                    command.request.obs.finalize();
                                    update(status, WorkerState::Failed, None).await;
                                    terminate(&mut child, &mut stdin).await;
                                    // A full streaming channel must not delay process cleanup
                                    // or finite restart indefinitely. Closing it also signals
                                    // failure to the response adapter once buffered tokens drain.
                                    if timed_out || error.starts_with(STALL_PREFIX) {
                                        let _ = timeout(Duration::from_secs(1), send_failure(command.result, error)).await;
                                    }
                                    return SessionExit::RuntimeFailed;
                                }
                                status.write().await.last_activity = Some(tokio::time::Instant::now());
                            }
                            _ = shutdown.changed() => {
                                update(status, WorkerState::Stopping, None).await;
                                stop_active(&mut child, &mut stdin).await;
                                return SessionExit::Stopped;
                            }
                        }
                    }
                    None => requests_closed = true,
                }
            }
        }
    }
}

/// Add up one pass's `DONE` counters (reasoning-budget passes report separately).
pub(super) fn add_opt(total: Option<u64>, part: Option<u64>) -> Option<u64> {
    match (total, part) {
        (None, None) => None,
        (a, b) => Some(a.unwrap_or(0).saturating_add(b.unwrap_or(0))),
    }
}
