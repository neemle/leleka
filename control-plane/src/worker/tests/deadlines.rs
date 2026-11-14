//! Execution deadline, startup timeout and the stall watchdog.

use super::{
    Arc, Duration, Event, Generate, GenerationResult, RwLock, WorkerState, WorkerStatus, answer_within, fixture_config,
    generate_command, join_within, mpsc, oneshot, run, start_rig, supervise, timeout, wait_for, watch,
};

#[tokio::test]
async fn execution_deadline_covers_blocked_engine_stdin() {
    let mut config = fixture_config("blocked-input", 5);
    config.generation_timeout = Some(Duration::from_millis(100));
    let rig = start_rig(config, 1).await;
    let (result, received) = oneshot::channel();
    rig.send(generate_command(
        vec![10000; 200000],
        1,
        GenerationResult::Buffered(result),
    ))
    .await;
    let error = answer_within(received, 5).await.unwrap_err();
    assert_eq!(error, "generation exceeded configured execution deadline");
    join_within(rig.task, Duration::from_secs(5)).await;
    assert_eq!(rig.status.read().await.state, WorkerState::Failed);
    assert_eq!(rig.status.read().await.metrics.failed_or_interrupted, 1);
}

#[tokio::test]
async fn execution_deadline_covers_full_stream_channel_and_releases_activity() {
    let mut config = fixture_config("flood", 5);
    config.generation_timeout = Some(Duration::from_millis(100));
    let rig = start_rig(config, 2).await;
    let lifecycle = crate::lifecycle::Lifecycle::default();
    let (events, mut received) = mpsc::channel(1);
    let mut flood = generate_command(vec![10], 100, GenerationResult::Streaming(events));
    flood.activity = Some(lifecycle.generation());
    rig.send(flood).await;
    // Do not read until the worker exits: channel backpressure must not mask timeout.
    join_within(rig.task, Duration::from_secs(5)).await;
    assert_eq!(rig.status.read().await.state, WorkerState::Failed);
    assert_eq!(rig.status.read().await.metrics.failed_or_interrupted, 1);
    assert_eq!(rig.status.read().await.metrics.completed, 0);
    assert_eq!(lifecycle.snapshot().generation_jobs, 0);
    assert!(matches!(received.recv().await, Some(Ok(Event::Token(31)))));
    assert!(received.recv().await.is_none());
}

#[tokio::test]
async fn startup_timeout_never_sets_ready() {
    let status = Arc::new(RwLock::new(WorkerStatus::default()));
    let (_stop_tx, stop_rx) = watch::channel(false);
    run(fixture_config("slow", 1), status.clone(), stop_rx).await;
    assert_eq!(status.read().await.state, WorkerState::Failed);
}

#[tokio::test]
async fn the_stall_watchdog_ends_a_request_that_makes_no_progress() {
    let mut config = fixture_config("stall", 5);
    config.stall_timeout = Some(Duration::from_secs(1));
    let worker = supervise(config);
    wait_for(&worker.status, WorkerState::Ready).await;
    let started = std::time::Instant::now();
    let error = worker
        .generate(Generate {
            token_ids: vec![1],
            max_new: 1,
            ..Default::default()
        })
        .await;
    assert!(started.elapsed() < Duration::from_secs(8));
    let message = error.unwrap_err();
    assert!(
        message.starts_with("engine made no progress for"),
        "{message}"
    );
    // The engine is ended and marked failed (no restarts are configured here).
    wait_for(&worker.status, WorkerState::Failed).await;
    let _ = worker.stop.send(true);
    let _ = timeout(Duration::from_secs(25), worker.task).await;
}
