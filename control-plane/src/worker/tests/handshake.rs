//! The READY handshake, shutdown and readiness revocation.

use super::{
    Arc, Duration, RwLock, WorkerState, WorkerStatus, fixture_config, parse_ready, run, timeout, wait_for, watch,
};

#[tokio::test]
async fn ready_requires_handshake_and_shutdown_sends_quit() {
    let status = Arc::new(RwLock::new(WorkerStatus::default()));
    let (stop_tx, stop_rx) = watch::channel(false);
    let task = tokio::spawn(run(fixture_config("ready", 5), status.clone(), stop_rx));
    wait_for(&status, WorkerState::Ready).await;
    assert_eq!(status.read().await.max_context, Some(262144));
    stop_tx.send(true).unwrap();
    timeout(Duration::from_secs(5), task)
        .await
        .unwrap()
        .unwrap();
    assert_eq!(status.read().await.state, WorkerState::Stopping);
}

#[tokio::test]
async fn worker_exit_revokes_readiness() {
    let status = Arc::new(RwLock::new(WorkerStatus::default()));
    let (_stop_tx, stop_rx) = watch::channel(false);
    run(fixture_config("crash", 5), status.clone(), stop_rx).await;
    assert_eq!(status.read().await.state, WorkerState::Failed);
    assert_eq!(status.read().await.max_context, None);
}

#[test]
fn ready_line_requires_positive_context() {
    assert_eq!(parse_ready("READY 262144 stop"), Some(262144));
    assert_eq!(parse_ready("READY 0 stop"), None);
    assert_eq!(parse_ready("READY nope stop"), None);
}
