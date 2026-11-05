//! Moved out of the parent module by STRA-338: fn run_supervised.

#[allow(unused_imports)]
use super::*;

pub async fn run_supervised(
    config: WorkerConfig,
    status: Arc<RwLock<WorkerStatus>>,
    mut shutdown: watch::Receiver<bool>,
    mut requests: mpsc::Receiver<GenerationCommand>,
    mut control: mpsc::Receiver<Control>,
) {
    if config.max_restarts > 3 {
        crate::elog!("worker max_restarts must be between 0 and 3");
        update(&status, WorkerState::Failed, None).await;
        return;
    }
    // A lazy engine has not reported its context yet: `--max-context N` says what it will be.
    if let Some(configured) = config
        .args
        .windows(2)
        .find(|pair| pair[0] == "--max-context")
        .and_then(|pair| pair[1].parse::<usize>().ok())
        .filter(|context| *context > 0)
    {
        status.write().await.known_max_context = Some(configured);
    }
    let mut waiting: Vec<LoadReply> = Vec::new();
    let mut inbox: Option<GenerationCommand> = None;
    let mut unloaded = config.lazy;
    let mut started_before = false;
    let mut attempt: u32 = 0;
    loop {
        if unloaded {
            update(&status, WorkerState::Unloaded, None).await;
            match wait_unloaded(&mut shutdown, &mut requests, &mut control, &mut waiting).await {
                Wake::Shutdown => {
                    update(&status, WorkerState::Stopping, None).await;
                    return;
                }
                Wake::Load => {}
                Wake::Command(command) => inbox = Some(*command),
            }
            unloaded = false;
            attempt = 0;
        }
        if (started_before || config.lazy)
            && let Err(error) = reload_gate(&config).await
        {
            let message = match &error {
                LoadError::GpuBusy(m) | LoadError::Failed(m) => m.clone(),
            };
            crate::elog!("{message}");
            fail_loads(&mut waiting, &error).await;
            if let Some(command) = inbox.take() {
                send_failure(command.result, message).await;
            }
            unloaded = true;
            continue;
        }
        // The image encoder first, as at a start: a GPU encoder takes its VRAM before the engine sizes its cache.
        if let Some(vision) = &config.vision
            && let Err(error) = vision.ensure_running().await
        {
            let message = error.to_string();
            crate::elog!("{message}");
            let error = LoadError::Failed(message.clone());
            fail_loads(&mut waiting, &error).await;
            if let Some(command) = inbox.take() {
                send_failure(command.result, message).await;
            }
            unloaded = true;
            continue;
        }
        started_before = true;
        match run_session(
            &config,
            &status,
            &mut shutdown,
            &mut requests,
            &mut control,
            &mut inbox,
            &mut waiting,
        )
        .await
        {
            SessionExit::Stopped => return,
            SessionExit::StartupFailed => {
                fail_loads(
                    &mut waiting,
                    &LoadError::Failed("the engine failed to start".into()),
                )
                .await;
                return;
            }
            SessionExit::Unloaded => {
                unloaded = true;
                continue;
            }
            SessionExit::RuntimeFailed if attempt == config.max_restarts => {
                fail_loads(&mut waiting, &LoadError::Failed("the engine failed".into())).await;
                return;
            }
            SessionExit::RuntimeFailed => {}
        }
        update(&status, WorkerState::Restarting, None).await;
        let delay = Duration::from_secs(2 << attempt);
        crate::elog!(
            "Strata engine restart {}/{} in {} seconds",
            attempt + 1,
            config.max_restarts,
            delay.as_secs()
        );
        attempt += 1;
        while let Ok(command) = requests.try_recv() {
            send_failure(
                command.result,
                "worker failed; request was not replayed".to_owned(),
            )
            .await;
        }
        let backoff = tokio::time::sleep(delay);
        tokio::pin!(backoff);
        let mut requests_closed = requests.is_closed() && requests.is_empty();
        loop {
            tokio::select! {
                biased;
                _ = shutdown.changed() => {
                    update(&status, WorkerState::Stopping, None).await;
                    return;
                }
                _ = &mut backoff => break,
                command = requests.recv(), if !requests_closed => {
                    match command {
                        Some(command) => send_failure(command.result,
                            "worker is restarting; request was not replayed".to_owned()).await,
                        None => requests_closed = true,
                    }
                }
            }
        }
    }
}
