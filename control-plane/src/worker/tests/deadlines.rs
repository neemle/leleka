//! Execution deadline, startup timeout and the stall watchdog.

use super::*;

#[tokio::test]
async fn execution_deadline_covers_blocked_engine_stdin() {
    let mut config = fixture_config("blocked-input", 5);
    config.generation_timeout = Some(Duration::from_millis(100));
    let status = Arc::new(RwLock::new(WorkerStatus::default()));
    let (_stop, stop_rx) = watch::channel(false);
    let (requests, requests_rx) = mpsc::channel(1);
    let task = tokio::spawn(run_with_requests(
        config,
        status.clone(),
        stop_rx,
        requests_rx,
    ));
    wait_for(&status, WorkerState::Ready).await;
    let (result, received) = oneshot::channel();
    requests
        .send(GenerationCommand {
            queue: None,
            activity: None,
            request: Generate {
                token_ids: vec![10000; 200000],
                max_new: 1,
                ..Default::default()
            },
            result: GenerationResult::Buffered(result),
        })
        .await
        .unwrap();
    let error = timeout(Duration::from_secs(5), received)
        .await
        .unwrap()
        .unwrap()
        .unwrap_err();
    assert_eq!(error, "generation exceeded configured execution deadline");
    timeout(Duration::from_secs(5), task)
        .await
        .unwrap()
        .unwrap();
    assert_eq!(status.read().await.state, WorkerState::Failed);
    assert_eq!(status.read().await.metrics.failed_or_interrupted, 1);
}

#[tokio::test]
async fn execution_deadline_covers_full_stream_channel_and_releases_activity() {
    let mut config = fixture_config("flood", 5);
    config.generation_timeout = Some(Duration::from_millis(100));
    let status = Arc::new(RwLock::new(WorkerStatus::default()));
    let (_stop, stop_rx) = watch::channel(false);
    let (requests, requests_rx) = mpsc::channel(2);
    let task = tokio::spawn(run_with_requests(
        config,
        status.clone(),
        stop_rx,
        requests_rx,
    ));
    wait_for(&status, WorkerState::Ready).await;
    let lifecycle = crate::lifecycle::Lifecycle::default();
    let (events, mut received) = mpsc::channel(1);
    requests
        .send(GenerationCommand {
            queue: None,
            activity: Some(lifecycle.generation()),
            request: Generate {
                token_ids: vec![10],
                max_new: 100,
                ..Default::default()
            },
            result: GenerationResult::Streaming(events),
        })
        .await
        .unwrap();
    // Do not read until the worker exits: channel backpressure must not mask timeout.
    timeout(Duration::from_secs(5), task)
        .await
        .unwrap()
        .unwrap();
    assert_eq!(status.read().await.state, WorkerState::Failed);
    assert_eq!(status.read().await.metrics.failed_or_interrupted, 1);
    assert_eq!(status.read().await.metrics.completed, 0);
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
