//! The HTTP side of `serve`: the server with its graceful shutdown, and the orderly stop of everything it started.

use std::sync::Arc;

use tokio::sync::watch;

use leleka_control_plane::{BoxError, app, config::Config};

use super::{Tasks, Vision};

/// What happens when a signal arrives: every watching page is told this service is going away, new requests
/// are refused, the admission grace is waited out, and only then do the tasks stop.
async fn drained(
    state: app::AppState,
    grace: std::time::Duration,
    stats: Arc<leleka_control_plane::status_page::StatusHub>,
    shutdown_tx: watch::Sender<bool>,
) {
    shutdown_signal().await;
    // Tell every watching page that this service is going away: its socket closes, it shows "service
    // down", and it reconnects to whatever answers next.
    stats.close_all();
    state.lifecycle.begin_shutdown();
    if !grace.is_zero() && !state.lifecycle.wait_drained(grace).await {
        leleka_control_plane::elog!("Shutdown admission grace expired; stopping worker");
    }
    let _ = shutdown_tx.send(true);
}

/// Serve until a signal arrives, then refuse new requests, wait the admission grace and tell the tasks to stop.
pub(super) async fn run_http(
    state: app::AppState,
    config: &Config,
    listener: tokio::net::TcpListener,
    shutdown_tx: &watch::Sender<bool>,
) -> std::io::Result<()> {
    leleka_control_plane::elog!("leleka-control-plane listening on {}", listener.local_addr()?);
    // TCP_NODELAY: SSE events and small responses must not wait for the peer's delayed ACK (Nagle's algorithm).
    use axum::serve::ListenerExt as _;
    let listener = listener.tap_io(|tcp| {
        let _ = tcp.set_nodelay(true);
    });
    // The status page is fed by a sampler task, not by the page asking: it takes one sample of the process a
    // second into the ring and pushes it to the open sockets.
    let sampler = tokio::spawn(leleka_control_plane::status_page::sampler_run(state.clone()));
    let stopping = drained(state.clone(), config.shutdown_grace, state.services.stats.clone(), shutdown_tx.clone());
    let result = axum::serve(listener, app::router(state)).with_graceful_shutdown(stopping).await;
    sampler.abort();
    result
}

/// Close the MCP hub and the vision encoder, then wait for the worker, pool and runtime tasks.
pub(super) async fn stop_services(
    hub: Option<leleka_control_plane::ports::SharedToolHub>,
    vision: Option<Arc<Vision>>,
    tasks: Tasks,
) -> Result<(), BoxError> {
    if let Some(hub) = &hub {
        hub.close().await;
    }
    if let Some(vision) = &vision {
        vision.close().await;
    }
    for task in tasks.workers {
        task.await?;
    }
    if let Some(dispatcher) = tasks.dispatcher {
        // its workers have stopped; requests still held by API handlers must not keep it waiting
        dispatcher.abort();
    }
    if let Some(task) = tasks.runtime {
        task.await?;
    }
    Ok(())
}

pub(super) async fn shutdown_signal() {
    #[cfg(unix)]
    {
        use tokio::signal::unix::{SignalKind, signal};
        let mut terminate = signal(SignalKind::terminate()).expect("install SIGTERM handler");
        tokio::select! {
            _ = tokio::signal::ctrl_c() => {},
            _ = terminate.recv() => {},
        }
    }
    #[cfg(windows)]
    {
        // Ctrl-Break is how `leleka run` stops its children on Windows (they run in their own process groups).
        let mut break_signal = tokio::signal::windows::ctrl_break().expect("install Ctrl-Break handler");
        tokio::select! {
            result = tokio::signal::ctrl_c() => { result.expect("install Ctrl-C handler"); },
            _ = break_signal.recv() => {},
        }
    }
    #[cfg(not(any(unix, windows)))]
    tokio::signal::ctrl_c().await.expect("install Ctrl-C handler");
}
