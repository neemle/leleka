//! One generation through the supervisor: exchange, cancellation, shutdown and stop.

use super::{
    Duration, Event, GenerationResult, Rig, STOP_DRAIN_TIMEOUT, WorkerState, answer_within,
    assert_one_request_cancelled, assert_worker_is_ready, command, first_streamed_token, fixture_config,
    generate_command, join_within, marker_config, mpsc, oneshot, start_rig, wait_for_file,
};

/// A sampled generation of two prompt tokens: three events plus DONE, and the metrics that follow.
async fn exchange_sampled_generation(rig: &Rig) {
    let (result_tx, result_rx) = oneshot::channel();
    let mut generation = generate_command(vec![10, 20], 3, GenerationResult::Buffered(result_tx));
    generation.request.sampling = leleka_sampler_ref::RequestSampling {
        temperature: Some(0.5),
        top_p: Some(0.9),
        ..Default::default()
    };
    rig.send(generation).await;
    let events = answer_within(result_rx, 5).await.unwrap();
    assert_eq!(events.len(), 4);
    assert_eq!(events[1], Event::Token(31));
    assert_eq!(events[2], Event::Token(32));
    assert!(matches!(events[3], Event::Done(_)));
    let metrics = rig.status.read().await.metrics;
    assert_eq!(metrics.started, 1);
    assert_eq!(metrics.completed, 1);
    assert_eq!(metrics.done_generated_tokens, 2);
    assert_eq!(metrics.done_prompt_tokens, 2);
    assert_eq!(
        metrics.last_done.unwrap().decode_tokens_per_second,
        Some(1000.0)
    );
    assert!(metrics.active_since.is_none());
    assert_eq!(rig.status.read().await.state, WorkerState::Ready);
}

/// A request beyond the context is refused before it reaches the engine, and the worker keeps its counters.
async fn refuse_request_beyond_context(rig: &Rig) {
    let (result_tx, result_rx) = oneshot::channel();
    let oversized = generate_command(vec![10, 20], 300_000, GenerationResult::Buffered(result_tx));
    rig.send(oversized).await;
    assert!(
        result_rx
            .await
            .unwrap()
            .unwrap_err()
            .contains("exceed context")
    );
    assert_eq!(rig.status.read().await.metrics.started, 1);
}

/// The engine answers an unknown prompt with an error line: one failed request, still `Ready`.
async fn fail_request_the_engine_does_not_expect(rig: &Rig) {
    let (invalid, result) = command(vec![99], 1);
    rig.send(invalid).await;
    assert_eq!(result.await.unwrap().unwrap_err(), "unexpected request");
    let metrics = rig.status.read().await.metrics;
    assert_eq!(
        (
            metrics.started,
            metrics.completed,
            metrics.failed_or_interrupted
        ),
        (2, 1, 1)
    );
    assert!(metrics.active_since.is_none());
    assert_eq!(rig.status.read().await.state, WorkerState::Ready);
}

#[tokio::test]
async fn supervisor_exchanges_one_generation_and_stays_ready() {
    let rig = start_rig(fixture_config("exchange", 5), 1).await;
    exchange_sampled_generation(&rig).await;
    refuse_request_beyond_context(&rig).await;
    fail_request_the_engine_does_not_expect(&rig).await;
    rig.shut_down().await;
}

#[tokio::test]
async fn dropped_generation_receiver_sends_stop_and_preserves_worker() {
    let (config, marker) = marker_config("cancel", "strata-cancel-drop");
    let rig = start_rig(config, 1).await;
    let (result_tx, result_rx) = oneshot::channel();
    rig.send(generate_command(
        vec![10, 20],
        3,
        GenerationResult::Buffered(result_tx),
    ))
    .await;
    wait_for_file(&marker).await;
    assert!(rig.status.read().await.metrics.active_since.is_some());
    drop(result_rx);
    let events = rig.buffered_events(vec![99], 1).await;
    assert_eq!(events[0], Event::Token(42));
    assert_one_request_cancelled(&rig.status).await;
    assert_worker_is_ready(&rig.status).await;
    rig.shut_down().await;
    std::fs::remove_file(marker).unwrap();
}

#[tokio::test]
async fn dropped_stream_receiver_stops_generation_and_preserves_worker() {
    let (config, marker) = marker_config("cancel", "strata-stream-cancel");
    let rig = start_rig(config, 1).await;
    let (events_tx, mut events_rx) = mpsc::channel(2);
    rig.send(generate_command(
        vec![10, 20],
        3,
        GenerationResult::Streaming(events_tx),
    ))
    .await;
    first_streamed_token(&mut events_rx).await;
    drop(events_rx);
    let next = rig.buffered_events(vec![99], 1).await;
    assert_eq!(next[0], Event::Token(42));
    assert_one_request_cancelled(&rig.status).await;
    assert_worker_is_ready(&rig.status).await;
    rig.shut_down().await;
    std::fs::remove_file(marker).unwrap();
}

#[tokio::test]
async fn shutdown_interrupts_active_generation() {
    let (config, marker) = marker_config("cancel", "strata-cancel-shutdown");
    let rig = start_rig(config, 1).await;
    let (result_tx, result_rx) = oneshot::channel();
    rig.send(generate_command(
        vec![10, 20],
        3,
        GenerationResult::Buffered(result_tx),
    ))
    .await;
    wait_for_file(&marker).await;
    rig.stop.send(true).unwrap();
    join_within(rig.task, Duration::from_secs(5)).await;
    assert_eq!(rig.status.read().await.state, WorkerState::Stopping);
    assert!(result_rx.await.is_err());
    let metrics = rig.status.read().await.metrics;
    assert_eq!(metrics.failed_or_interrupted, 1);
    assert!(metrics.active_since.is_none());
    std::fs::remove_file(marker).unwrap();
}

#[tokio::test]
async fn uncooperative_stop_revokes_readiness_and_releases_queued_request() {
    let (config, marker) = marker_config("cancel-stall", "strata-stalled-cancel");
    let rig = start_rig(config, 1).await;
    let (events_tx, mut events_rx) = mpsc::channel(1);
    rig.send(generate_command(
        vec![10, 20],
        3,
        GenerationResult::Streaming(events_tx),
    ))
    .await;
    first_streamed_token(&mut events_rx).await;
    let cancel_at = tokio::time::Instant::now();
    drop(events_rx);
    wait_for_file(&marker).await;
    let (queued, result_rx) = command(vec![99], 1);
    rig.send(queued).await;
    join_within(rig.task, STOP_DRAIN_TIMEOUT + Duration::from_secs(5)).await;
    assert!(cancel_at.elapsed() >= STOP_DRAIN_TIMEOUT);
    assert_eq!(rig.status.read().await.state, WorkerState::Failed);
    assert_eq!(rig.status.read().await.max_context, None);
    assert!(
        result_rx.await.is_err(),
        "must not reuse the unaligned worker"
    );
    assert!(rig.commands.is_closed());
    drop(rig.stop);
    std::fs::remove_file(marker).unwrap();
}
