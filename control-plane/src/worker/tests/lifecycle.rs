//! Load and unload: unload, lazy start, idle unload, the before-load command.

use super::{
    BeforeLoad, Duration, Event, RwLock, SessionExit, Supervised, WorkerConfig, WorkerState, WorkerStatus,
    fixture_config, lifecycle_request, lines_of, scratch, supervise, wait_for, watch,
};

async fn assert_context_survives_unload(worker: &Supervised) {
    let status = worker.status.read().await;
    assert_eq!(status.max_context, None);
    assert_eq!(
        status.known_max_context,
        Some(4096),
        "the last context survives an unload"
    );
}

#[tokio::test]
async fn unload_stops_the_engine_and_the_next_command_loads_it_again() {
    use leleka_serving_policy::idle::Outcome;
    let dir = scratch("unload");
    let mut config = fixture_config("lifecycle", 5);
    config.args.push(dir.to_string_lossy().into_owned());
    let worker = supervise(config);
    wait_for(&worker.status, WorkerState::Ready).await;
    assert_eq!(worker.status.read().await.known_max_context, Some(4096));
    assert_eq!(worker.unload(None).await, Outcome::Unloaded);
    wait_for(&worker.status, WorkerState::Unloaded).await;
    assert_context_survives_unload(&worker).await;
    assert_eq!(
        lines_of(&dir.join("quits")),
        1,
        "the engine is asked to QUIT, not killed"
    );
    assert_eq!(worker.unload(None).await, Outcome::NotLoaded);
    // A command that arrives while unloaded starts the engine and is served.
    let events = worker.generate(lifecycle_request()).await.unwrap();
    assert_eq!(events[..2], [Event::Token(31), Event::Token(32)]);
    assert_eq!(worker.status.read().await.state, WorkerState::Ready);
    assert_eq!(lines_of(&dir.join("boots")), 2);
    worker.shutdown().await;
    std::fs::remove_dir_all(dir).unwrap();
}

#[tokio::test]
async fn lazy_start_waits_for_load_and_load_is_idempotent() {
    let dir = scratch("lazy");
    let mut config = fixture_config("lifecycle", 5);
    config.args.push(dir.to_string_lossy().into_owned());
    config.lazy = true;
    let worker = supervise(config);
    wait_for(&worker.status, WorkerState::Unloaded).await;
    tokio::time::sleep(Duration::from_millis(200)).await;
    assert_eq!(
        lines_of(&dir.join("boots")),
        0,
        "no process before the first load"
    );
    worker.load().await.unwrap();
    assert_eq!(worker.status.read().await.state, WorkerState::Ready);
    worker.load().await.unwrap();
    assert_eq!(lines_of(&dir.join("boots")), 1);
    worker.shutdown().await;
    std::fs::remove_dir_all(dir).unwrap();
}

#[tokio::test]
async fn idle_unload_waits_for_the_idle_period_and_for_queued_work() {
    use leleka_serving_policy::idle::Outcome;
    let dir = scratch("idle");
    let mut config = fixture_config("lifecycle", 5);
    config.args.push(dir.to_string_lossy().into_owned());
    let worker = supervise(config);
    wait_for(&worker.status, WorkerState::Ready).await;
    assert_eq!(
        worker.unload(Some(Duration::from_secs(3600))).await,
        Outcome::Busy
    );
    assert_eq!(worker.status.read().await.state, WorkerState::Ready);
    tokio::time::sleep(Duration::from_millis(1100)).await;
    assert_eq!(
        worker.unload(Some(Duration::from_secs(1))).await,
        Outcome::Unloaded
    );
    wait_for(&worker.status, WorkerState::Unloaded).await;
    worker.shutdown().await;
    std::fs::remove_dir_all(dir).unwrap();
}

#[tokio::test]
async fn the_before_load_command_runs_on_reload_but_not_on_the_first_start() {
    let dir = scratch("gate");
    let marker = dir.join("before");
    let mut config = fixture_config("lifecycle", 5);
    config.args.push(dir.to_string_lossy().into_owned());
    config.before_load = Some(BeforeLoad::Shell(format!(
        "echo hook >> {}",
        marker.display()
    )));
    let worker = supervise(config);
    wait_for(&worker.status, WorkerState::Ready).await;
    assert_eq!(lines_of(&marker), 0);
    worker.unload(None).await;
    worker.load().await.unwrap();
    assert_eq!(lines_of(&marker), 1);
    worker.unload(None).await;
    worker.load().await.unwrap();
    assert_eq!(lines_of(&marker), 2);
    worker.shutdown().await;
    std::fs::remove_dir_all(dir).unwrap();
}

/// Runs `spawn_engine` against `status`; the result is the exit the session would end with.
async fn spawn_engine_with(
    config: &WorkerConfig,
    status: &RwLock<WorkerStatus>,
) -> Result<(), SessionExit> {
    let (_stop, shutdown) = watch::channel(false);
    crate::worker::engine_io::spawn_engine(config, status, &shutdown)
        .await
        .map(|_| ())
}

fn unspawnable_config() -> WorkerConfig {
    let mut config = fixture_config("lifecycle", 5);
    config.executable = "/nonexistent/leleka/engine-that-cannot-be-spawned".into();
    config
}

#[tokio::test]
async fn a_failed_engine_spawn_marks_the_worker_failed() {
    let status = RwLock::new(WorkerStatus::default());
    let exit = spawn_engine_with(&unspawnable_config(), &status).await;
    assert!(matches!(exit, Err(SessionExit::StartupFailed)));
    assert_eq!(status.read().await.state, WorkerState::Failed);
}

#[tokio::test]
async fn a_failed_engine_spawn_counts_the_active_request_as_failed() {
    let status = RwLock::new(WorkerStatus::default());
    status.write().await.metrics.start();
    let exit = spawn_engine_with(&unspawnable_config(), &status).await;
    assert!(matches!(exit, Err(SessionExit::StartupFailed)));
    assert_eq!(status.read().await.metrics.failed_or_interrupted, 1);
}

#[tokio::test]
async fn a_failed_gpu_admission_marks_the_worker_failed_before_any_spawn() {
    use crate::cuda_memory::{Policy, Selection};
    let mut config = fixture_config("lifecycle", 5);
    config.cuda_memory = Some(Selection {
        uuid: "GPU-00000000-0000-0000-0000-000000000000".to_owned(),
        policy: Policy {
            required_mib: 1,
            reserve_mib: 0,
        },
    });
    let status = RwLock::new(WorkerStatus::default());
    let exit = spawn_engine_with(&config, &status).await;
    assert!(matches!(exit, Err(SessionExit::StartupFailed)));
    assert_eq!(status.read().await.state, WorkerState::Failed);
}
