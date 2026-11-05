//! One generation through the supervisor: exchange, cancellation, shutdown and stop.

use super::*;

#[tokio::test]
async fn supervisor_exchanges_one_generation_and_stays_ready() {
    let status = Arc::new(RwLock::new(WorkerStatus::default()));
    let (stop_tx, stop_rx) = watch::channel(false);
    let (commands_tx, commands_rx) = mpsc::channel(1);
    let task = tokio::spawn(run_with_requests(
        fixture_config("exchange", 5),
        status.clone(),
        stop_rx,
        commands_rx,
    ));
    wait_for(&status, WorkerState::Ready).await;
    let (result_tx, result_rx) = oneshot::channel();
    commands_tx
        .send(GenerationCommand {
            queue: None,
            activity: None,
            request: Generate {
                token_ids: vec![10, 20],
                max_new: 3,
                sampling: leleka_sampler_ref::RequestSampling {
                    temperature: Some(0.5),
                    top_p: Some(0.9),
                    ..Default::default()
                },
                ..Default::default()
            },
            result: GenerationResult::Buffered(result_tx),
        })
        .await
        .unwrap();
    let events = timeout(Duration::from_secs(5), result_rx)
        .await
        .unwrap()
        .unwrap()
        .unwrap();
    assert_eq!(events.len(), 4);
    assert_eq!(events[1], Event::Token(31));
    assert_eq!(events[2], Event::Token(32));
    assert!(matches!(events[3], Event::Done(_)));
    let metrics = status.read().await.metrics;
    assert_eq!(metrics.started, 1);
    assert_eq!(metrics.completed, 1);
    assert_eq!(metrics.done_generated_tokens, 2);
    assert_eq!(metrics.done_prompt_tokens, 2);
    assert_eq!(
        metrics.last_done.unwrap().decode_tokens_per_second,
        Some(1000.0)
    );
    assert!(metrics.active_since.is_none());
    assert_eq!(status.read().await.state, WorkerState::Ready);
    let (result_tx, result_rx) = oneshot::channel();
    commands_tx
        .send(GenerationCommand {
            queue: None,
            activity: None,
            request: Generate {
                token_ids: vec![10, 20],
                max_new: 300_000,
                ..Default::default()
            },
            result: GenerationResult::Buffered(result_tx),
        })
        .await
        .unwrap();
    assert!(
        result_rx
            .await
            .unwrap()
            .unwrap_err()
            .contains("exceed context")
    );
    assert_eq!(status.read().await.metrics.started, 1);
    let (invalid, result) = command(vec![99], 1);
    commands_tx.send(invalid).await.unwrap();
    assert_eq!(result.await.unwrap().unwrap_err(), "unexpected request");
    let metrics = status.read().await.metrics;
    assert_eq!(
        (
            metrics.started,
            metrics.completed,
            metrics.failed_or_interrupted
        ),
        (2, 1, 1)
    );
    assert!(metrics.active_since.is_none());
    assert_eq!(status.read().await.state, WorkerState::Ready);
    stop_tx.send(true).unwrap();
    timeout(Duration::from_secs(5), task)
        .await
        .unwrap()
        .unwrap();
}

#[tokio::test]
async fn dropped_generation_receiver_sends_stop_and_preserves_worker() {
    let marker = std::env::temp_dir().join(format!("strata-cancel-drop-{}", std::process::id()));
    let _ = std::fs::remove_file(&marker);
    let mut config = fixture_config("cancel", 5);
    config.args.push(marker.display().to_string());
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
    let (result_tx, result_rx) = oneshot::channel();
    commands_tx
        .send(GenerationCommand {
            queue: None,
            activity: None,
            request: Generate {
                token_ids: vec![10, 20],
                max_new: 3,
                ..Default::default()
            },
            result: GenerationResult::Buffered(result_tx),
        })
        .await
        .unwrap();
    timeout(Duration::from_secs(5), async {
        while !marker.exists() {
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    })
    .await
    .unwrap();
    assert!(status.read().await.metrics.active_since.is_some());
    drop(result_rx);
    let (result_tx, result_rx) = oneshot::channel();
    commands_tx
        .send(GenerationCommand {
            queue: None,
            activity: None,
            request: Generate {
                token_ids: vec![99],
                max_new: 1,
                ..Default::default()
            },
            result: GenerationResult::Buffered(result_tx),
        })
        .await
        .unwrap();
    let events = timeout(Duration::from_secs(5), result_rx)
        .await
        .unwrap()
        .unwrap()
        .unwrap();
    assert_eq!(events[0], Event::Token(42));
    let metrics = status.read().await.metrics;
    assert_eq!(
        (metrics.started, metrics.completed, metrics.cancelled),
        (2, 1, 1)
    );
    assert_eq!(metrics.failed_or_interrupted, 0);
    assert!(metrics.active_since.is_none());
    assert_eq!(status.read().await.state, WorkerState::Ready);
    stop_tx.send(true).unwrap();
    timeout(Duration::from_secs(5), task)
        .await
        .unwrap()
        .unwrap();
    std::fs::remove_file(marker).unwrap();
}

#[tokio::test]
async fn dropped_stream_receiver_stops_generation_and_preserves_worker() {
    let marker = std::env::temp_dir().join(format!("strata-stream-cancel-{}", std::process::id()));
    let mut config = fixture_config("cancel", 5);
    config.args.push(marker.display().to_string());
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
            activity: None,
            request: Generate {
                token_ids: vec![10, 20],
                max_new: 3,
                ..Default::default()
            },
            result: GenerationResult::Streaming(events_tx),
        })
        .await
        .unwrap();
    assert_eq!(
        timeout(Duration::from_secs(5), events_rx.recv())
            .await
            .unwrap()
            .unwrap()
            .unwrap(),
        Event::Token(31)
    );
    drop(events_rx);
    let (result_tx, result_rx) = oneshot::channel();
    commands_tx
        .send(GenerationCommand {
            queue: None,
            activity: None,
            request: Generate {
                token_ids: vec![99],
                max_new: 1,
                ..Default::default()
            },
            result: GenerationResult::Buffered(result_tx),
        })
        .await
        .unwrap();
    let next = timeout(Duration::from_secs(5), result_rx)
        .await
        .unwrap()
        .unwrap()
        .unwrap();
    assert_eq!(next[0], Event::Token(42));
    let metrics = status.read().await.metrics;
    assert_eq!(
        (metrics.started, metrics.completed, metrics.cancelled),
        (2, 1, 1)
    );
    assert_eq!(metrics.failed_or_interrupted, 0);
    assert!(metrics.active_since.is_none());
    assert_eq!(status.read().await.state, WorkerState::Ready);
    stop_tx.send(true).unwrap();
    timeout(Duration::from_secs(5), task)
        .await
        .unwrap()
        .unwrap();
    std::fs::remove_file(marker).unwrap();
}

#[tokio::test]
async fn shutdown_interrupts_active_generation() {
    let marker =
        std::env::temp_dir().join(format!("strata-cancel-shutdown-{}", std::process::id()));
    let _ = std::fs::remove_file(&marker);
    let mut config = fixture_config("cancel", 5);
    config.args.push(marker.display().to_string());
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
    let (result_tx, result_rx) = oneshot::channel();
    commands_tx
        .send(GenerationCommand {
            queue: None,
            activity: None,
            request: Generate {
                token_ids: vec![10, 20],
                max_new: 3,
                ..Default::default()
            },
            result: GenerationResult::Buffered(result_tx),
        })
        .await
        .unwrap();
    timeout(Duration::from_secs(5), async {
        while !marker.exists() {
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    })
    .await
    .unwrap();
    stop_tx.send(true).unwrap();
    timeout(Duration::from_secs(5), task)
        .await
        .unwrap()
        .unwrap();
    assert_eq!(status.read().await.state, WorkerState::Stopping);
    assert!(result_rx.await.is_err());
    let metrics = status.read().await.metrics;
    assert_eq!(metrics.failed_or_interrupted, 1);
    assert!(metrics.active_since.is_none());
    std::fs::remove_file(marker).unwrap();
}

#[tokio::test]
async fn uncooperative_stop_revokes_readiness_and_releases_queued_request() {
    let marker = std::env::temp_dir().join(format!("strata-stalled-cancel-{}", std::process::id()));
    let _ = std::fs::remove_file(&marker);
    let mut config = fixture_config("cancel-stall", 5);
    config.args.push(marker.display().to_string());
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
    let (events_tx, mut events_rx) = mpsc::channel(1);
    commands_tx
        .send(GenerationCommand {
            queue: None,
            activity: None,
            request: Generate {
                token_ids: vec![10, 20],
                max_new: 3,
                ..Default::default()
            },
            result: GenerationResult::Streaming(events_tx),
        })
        .await
        .unwrap();
    assert_eq!(
        timeout(Duration::from_secs(5), events_rx.recv())
            .await
            .unwrap()
            .unwrap()
            .unwrap(),
        Event::Token(31)
    );
    let cancel_at = tokio::time::Instant::now();
    drop(events_rx);
    timeout(Duration::from_secs(5), async {
        while !marker.exists() {
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    })
    .await
    .unwrap();
    let (result_tx, result_rx) = oneshot::channel();
    commands_tx
        .send(GenerationCommand {
            queue: None,
            activity: None,
            request: Generate {
                token_ids: vec![99],
                max_new: 1,
                ..Default::default()
            },
            result: GenerationResult::Buffered(result_tx),
        })
        .await
        .unwrap();
    timeout(STOP_DRAIN_TIMEOUT + Duration::from_secs(5), task)
        .await
        .unwrap()
        .unwrap();
    assert!(cancel_at.elapsed() >= STOP_DRAIN_TIMEOUT);
    assert_eq!(status.read().await.state, WorkerState::Failed);
    assert_eq!(status.read().await.max_context, None);
    assert!(
        result_rx.await.is_err(),
        "must not reuse the unaligned worker"
    );
    assert!(commands_tx.is_closed());
    drop(stop_tx);
    std::fs::remove_file(marker).unwrap();
}
