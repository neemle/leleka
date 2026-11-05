//! Crash handling: restart budget, backoff, startup failure, drain guard.

use super::*;

#[tokio::test]
async fn crash_restarts_worker_without_replaying_active_or_queued_requests() {
    let (config, root) = restart_fixture("restart-once", "once", 1);
    let status = Arc::new(RwLock::new(WorkerStatus::default()));
    let (stop_tx, stop_rx) = watch::channel(false);
    let (commands_tx, commands_rx) = mpsc::channel(1);
    let task = tokio::spawn(run_with_requests(
        config,
        status.clone(),
        stop_rx,
        commands_rx,
    ));
    wait_for(&status, WorkerState::Ready).await;
    let (first, failed) = command(vec![10, 20], 3);
    commands_tx.send(first).await.unwrap();
    timeout(Duration::from_secs(5), async {
        while !root.join("active").exists() {
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    })
    .await
    .unwrap();
    let (queued, rejected) = command(vec![99], 1);
    commands_tx.send(queued).await.unwrap();
    std::fs::write(root.join("release"), "").unwrap();
    assert!(
        timeout(Duration::from_secs(5), failed)
            .await
            .unwrap()
            .is_err()
    );
    assert!(
        timeout(Duration::from_secs(5), rejected)
            .await
            .unwrap()
            .unwrap()
            .unwrap_err()
            .contains("not replayed")
    );
    wait_for(&status, WorkerState::Restarting).await;
    let (during_backoff, rejected) = command(vec![99], 1);
    commands_tx.send(during_backoff).await.unwrap();
    assert!(
        timeout(Duration::from_secs(1), rejected)
            .await
            .unwrap()
            .unwrap()
            .unwrap_err()
            .contains("restarting")
    );
    wait_for(&status, WorkerState::Starting).await;
    assert_eq!(status.read().await.max_context, None);
    let (during_startup, rejected) = command(vec![99], 1);
    commands_tx.send(during_startup).await.unwrap();
    assert!(
        timeout(Duration::from_secs(1), rejected)
            .await
            .unwrap()
            .unwrap()
            .unwrap_err()
            .contains("starting")
    );
    wait_for(&status, WorkerState::Ready).await;
    let (fresh, result) = command(vec![99], 1);
    commands_tx.send(fresh).await.unwrap();
    let events = timeout(Duration::from_secs(5), result)
        .await
        .unwrap()
        .unwrap()
        .unwrap();
    assert_eq!(events[0], Event::Token(42));
    let metrics = status.read().await.metrics;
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
    assert_eq!(
        std::fs::read_to_string(root.join("boots"))
            .unwrap()
            .lines()
            .count(),
        2
    );
    assert_eq!(
        std::fs::read_to_string(root.join("requests")).unwrap(),
        "GEN 3 10,20\nGEN 1 99\n"
    );
    stop_tx.send(true).unwrap();
    timeout(Duration::from_secs(5), task)
        .await
        .unwrap()
        .unwrap();
    std::fs::remove_dir_all(root).unwrap();
}

#[tokio::test]
async fn cancelled_command_keeps_drain_guard_until_stop_terminal() {
    let (config, root) = restart_fixture("cancel-drain", "drain", 0);
    let lifecycle = crate::lifecycle::Lifecycle::default();
    let status = Arc::new(RwLock::new(WorkerStatus::default()));
    let (stop_tx, stop_rx) = watch::channel(false);
    let (commands_tx, commands_rx) = mpsc::channel(1);
    let task = tokio::spawn(run_with_requests(
        config,
        status.clone(),
        stop_rx,
        commands_rx,
    ));
    wait_for(&status, WorkerState::Ready).await;
    let (events_tx, mut events_rx) = mpsc::channel(2);
    commands_tx
        .send(GenerationCommand {
            queue: None,
            activity: Some(lifecycle.generation()),
            request: Generate {
                token_ids: vec![10, 20],
                max_new: 3,
                ..Default::default()
            },
            result: GenerationResult::Streaming(events_tx),
        })
        .await
        .unwrap();
    assert_eq!(events_rx.recv().await.unwrap().unwrap(), Event::Token(31));
    lifecycle.set_draining(true);
    drop(events_rx);
    timeout(Duration::from_secs(5), async {
        while !root.join("stopped").exists() {
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    })
    .await
    .unwrap();
    assert_eq!(lifecycle.snapshot().generation_jobs, 1);
    assert!(status.read().await.metrics.active_since.is_some());
    std::fs::write(root.join("release"), "").unwrap();
    timeout(Duration::from_secs(5), async {
        while lifecycle.snapshot().generation_jobs != 0 {
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    })
    .await
    .unwrap();
    assert_eq!(status.read().await.metrics.cancelled, 1);
    stop_tx.send(true).unwrap();
    timeout(Duration::from_secs(5), task)
        .await
        .unwrap()
        .unwrap();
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
    assert_eq!(
        std::fs::read_to_string(root.join("boots"))
            .unwrap()
            .lines()
            .count(),
        3
    );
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
    assert_eq!(
        std::fs::read_to_string(root.join("boots"))
            .unwrap()
            .lines()
            .count(),
        1
    );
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
    assert_eq!(
        std::fs::read_to_string(root.join("boots"))
            .unwrap()
            .lines()
            .count(),
        1
    );
    std::fs::remove_dir_all(root).unwrap();
}
