//! Spawning the engine process and the one generation round trip bounded by its deadline.

use super::{
    BufReader, Child, ChildStdin, Command, GenerationCommand, RwLock, SessionExit, Stdio, WorkerConfig, WorkerState,
    WorkerStatus, generate, timeout, update, watch,
};

pub(super) type EngineLines = tokio::io::Lines<BufReader<tokio::process::ChildStdout>>;

/// The two pipes to the engine process: the stdin frames go into and the stdout lines come from.
pub(super) struct EnginePipes<'a> {
    pub(super) stdin: &'a mut Option<ChildStdin>,
    pub(super) lines: &'a mut EngineLines,
}

/// `Err` when the supervisor is shutting down before the engine process exists.
pub(super) async fn refuse_if_shutting_down(
    status: &RwLock<WorkerStatus>,
    shutdown: &watch::Receiver<bool>,
) -> Result<(), SessionExit> {
    if *shutdown.borrow() {
        update(status, WorkerState::Stopping, None).await;
        return Err(SessionExit::Stopped);
    }
    Ok(())
}

/// Recheck the selected GPU and pin the engine to it; `Err` when the GPU no longer admits the engine.
async fn pin_engine_gpu(
    config: &WorkerConfig,
    status: &RwLock<WorkerStatus>,
    command: &mut Command,
) -> Result<(), SessionExit> {
    let Some(selection) = &config.cuda_memory else {
        return Ok(());
    };
    if let Err(error) = selection.recheck().await {
        crate::elog!("GPU admission failed before worker spawn: {error}");
        update(status, WorkerState::Failed, None).await;
        return Err(SessionExit::StartupFailed);
    }
    command.env("CUDA_VISIBLE_DEVICES", &selection.uuid);
    Ok(())
}

/// Spawn the engine process (GPU admission first); `Err` is the exit the session ends with.
pub(super) async fn spawn_engine(
    config: &WorkerConfig,
    status: &RwLock<WorkerStatus>,
    shutdown: &watch::Receiver<bool>,
) -> Result<Child, SessionExit> {
    refuse_if_shutting_down(status, shutdown).await?;
    update(status, WorkerState::Starting, None).await;
    let mut command = Command::new(&config.executable);
    pin_engine_gpu(config, status, &mut command).await?;
    refuse_if_shutting_down(status, shutdown).await?;
    let spawned = command
        .arg("--serve")
        .args(&config.args)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::inherit())
        .kill_on_drop(true)
        .spawn();
    match spawned {
        Ok(child) => Ok(child),
        Err(error) => {
            crate::elog!("failed to start Strata engine: {error}");
            update(status, WorkerState::Failed, None).await;
            Err(SessionExit::StartupFailed)
        }
    }
}

/// Run one generation under the configured execution deadline; `true` when the deadline ended it.
pub(super) async fn generate_within_deadline(
    pipes: EnginePipes<'_>,
    command: &mut GenerationCommand,
    max_context: usize,
    status: &RwLock<WorkerStatus>,
    config: &WorkerConfig,
) -> (bool, Result<(), String>) {
    let generation = generate(pipes, command, max_context, status, config.stall_timeout);
    match config.generation_timeout {
        Some(duration) => match timeout(duration, generation).await {
            Ok(result) => (false, result),
            Err(_) => (
                true,
                Err("generation exceeded configured execution deadline".to_owned()),
            ),
        },
        None => (false, generation.await),
    }
}
