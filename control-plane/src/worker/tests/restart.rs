//! Crash handling: restart budget, backoff, startup failure, drain guard.

use super::{
    Arc, Duration, Event, GenerationResult, Path, Rig, RwLock, WorkerState, WorkerStatus, answer_within, command,
    generate_command, mpsc, restart_fixture, run, start_rig, timeout, wait_for, wait_for_file, watch,
};

/// How many times the mock engine booted (one line per boot in the fixture directory).
fn boot_count(root: &Path) -> usize {
    std::fs::read_to_string(root.join("boots"))
        .unwrap()
        .lines()
        .count()
}

/// Send a request the restarting or starting worker must refuse, and return the refusal.
async fn refusal_within(rig: &Rig, secs: u64) -> String {
    let (refused, rejected) = command(vec![99], 1);
    rig.send(refused).await;
    answer_within(rejected, secs).await.unwrap_err()
}

/// The crash fails the active request and rejects the queued one without replaying either.
async fn crash_active_and_queued(rig: &Rig, root: &Path) {
    let (first, failed) = command(vec![10, 20], 3);
    rig.send(first).await;
    wait_for_file(&root.join("active")).await;
    let (queued, rejected) = command(vec![99], 1);
    rig.send(queued).await;
    std::fs::write(root.join("release"), "").unwrap();
    assert!(
        timeout(Duration::from_secs(5), failed)
            .await
            .unwrap()
            .is_err()
    );
    assert!(
        answer_within(rejected, 5)
            .await
            .unwrap_err()
            .contains("not replayed")
    );
}

/// Requests during the backoff and the new start are refused; a fresh request after `Ready` runs once.
async fn refuse_until_the_new_worker_is_ready(rig: &Rig) {
    wait_for(&rig.status, WorkerState::Restarting).await;
    assert!(refusal_within(rig, 1).await.contains("restarting"));
    wait_for(&rig.status, WorkerState::Starting).await;
    assert_eq!(rig.status.read().await.max_context, None);
    assert!(refusal_within(rig, 1).await.contains("starting"));
    wait_for(&rig.status, WorkerState::Ready).await;
    let events = rig.buffered_events(vec![99], 1).await;
    assert_eq!(events[0], Event::Token(42));
}

#[tokio::test]
async fn crash_restarts_worker_without_replaying_active_or_queued_requests() {
    let (config, root) = restart_fixture("restart-once", "once", 1);
    let rig = start_rig(config, 1).await;
    crash_active_and_queued(&rig, &root).await;
    refuse_until_the_new_worker_is_ready(&rig).await;
    let metrics = rig.status.read().await.metrics;
    assert_eq!(
        (
            metrics.started,
            metrics.completed,
            metrics.failed_or_interrupted
        ),
        (2, 1, 1)
    );
    assert_eq!(metrics.cancelled, 0);
    assert!(metrics.active_since.is_none());
    assert_eq!(boot_count(&root), 2);
    assert_eq!(
        std::fs::read_to_string(root.join("requests")).unwrap(),
        "GEN 3 10,20
GEN 1 99
"
    );
    rig.shut_down().await;
    std::fs::remove_dir_all(root).unwrap();
}

#[tokio::test]
async fn cancelled_command_keeps_drain_guard_until_stop_terminal() {
    let (config, root) = restart_fixture("cancel-drain", "drain", 0);
    let lifecycle = crate::lifecycle::Lifecycle::default();
    let rig = start_rig(config, 1).await;
    let (events_tx, mut events_rx) = mpsc::channel(2);
    let mut streaming = generate_command(vec![10, 20], 3, GenerationResult::Streaming(events_tx));
    streaming.activity = Some(lifecycle.generation());
    rig.send(streaming).await;
    assert_eq!(events_rx.recv().await.unwrap().unwrap(), Event::Token(31));
    lifecycle.set_draining(true);
    drop(events_rx);
    wait_for_file(&root.join("stopped")).await;
    assert_eq!(lifecycle.snapshot().generation_jobs, 1);
    assert!(rig.status.read().await.metrics.active_since.is_some());
    std::fs::write(root.join("release"), "").unwrap();
    timeout(Duration::from_secs(5), async {
        while lifecycle.snapshot().generation_jobs != 0 {
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    })
    .await
    .unwrap();
    assert_eq!(rig.status.read().await.metrics.cancelled, 1);
    rig.shut_down().await;
    std::fs::remove_dir_all(root).unwrap();
}

#[tokio::test]
async fn repeated_crashes_exhaust_lifetime_restart_budget() {
    let (config, root) = restart_fixture("restart-loop", "loop", 2);
    let status = Arc::new(RwLock::new(WorkerStatus::default()));
    let (_stop_tx, stop_rx) = watch::channel(false);
    timeout(
        Duration::from_secs(10),
        run(config, status.clone(), stop_rx),
    )
    .await
    .unwrap();
    assert_eq!(status.read().await.state, WorkerState::Failed);
    assert_eq!(status.read().await.max_context, None);
    assert_eq!(boot_count(&root), 3);
    std::fs::remove_dir_all(root).unwrap();
}

#[tokio::test]
async fn shutdown_during_backoff_prevents_respawn() {
    let (config, root) = restart_fixture("restart-loop", "shutdown", 3);
    let status = Arc::new(RwLock::new(WorkerStatus::default()));
    let (stop_tx, stop_rx) = watch::channel(false);
    let task = tokio::spawn(run(config, status.clone(), stop_rx));
    wait_for(&status, WorkerState::Restarting).await;
    stop_tx.send(true).unwrap();
    timeout(Duration::from_secs(1), task)
        .await
        .unwrap()
        .unwrap();
    assert_eq!(status.read().await.state, WorkerState::Stopping);
    assert_eq!(boot_count(&root), 1);
    std::fs::remove_dir_all(root).unwrap();
}

#[tokio::test]
async fn startup_failure_is_not_restarted() {
    let (config, root) = restart_fixture("restart-bad", "startup", 3);
    let status = Arc::new(RwLock::new(WorkerStatus::default()));
    let (_stop_tx, stop_rx) = watch::channel(false);
    timeout(Duration::from_secs(5), run(config, status.clone(), stop_rx))
        .await
        .unwrap();
    assert_eq!(status.read().await.state, WorkerState::Failed);
    assert_eq!(boot_count(&root), 1);
    std::fs::remove_dir_all(root).unwrap();
}
