//! The worker entry point: wraps the backend in the shared engine handle and runs the attach loop. Also holds the
//! small engine-facing actions the loop and the serve path share: refreshing the prefix-cache and memory views the
//! status endpoint reads, cancelling a running request, and failing a queued one.

use super::{
    Arc, AttachLoop, BackendWorkerConfig, Engine, GenerationCommand, Mutex, RwLock, WorkerInbox, WorkerStatus, api,
    on_engine, send_failure, watch,
};

pub async fn run_backend_worker(
    backend: Box<dyn api::Backend>,
    config: BackendWorkerConfig,
    status: Arc<RwLock<WorkerStatus>>,
    shutdown: watch::Receiver<bool>,
    inbox: WorkerInbox,
) {
    let engine: Engine = Arc::new(Mutex::new(backend));
    AttachLoop::new(engine, config, status, shutdown, inbox)
        .run()
        .await
}
/// Copy the engine's prefix-cache summary into the view the status endpoint reads.
pub(super) async fn refresh_prefix_view(engine: &Engine, config: &BackendWorkerConfig) {
    if let Some(view) = &config.prefix_view {
        let summary = on_engine(engine, |backend| backend.prefix_cache_summary())
            .await
            .ok()
            .flatten();
        view.set(summary);
    }
    if let Some(view) = &config.memory_view {
        let report = on_engine(engine, |backend| backend.memory_report())
            .await
            .ok()
            .flatten();
        view.set(report);
        let telemetry = on_engine(engine, |backend| backend.telemetry_report())
            .await
            .ok()
            .flatten();
        view.set_telemetry(telemetry);
    }
}

pub(super) async fn trigger_cancel(engine: &Engine, request_id: &str) {
    let id = request_id.to_owned();
    // The engine may already have finished; "not active" is not an error here.
    let _ = on_engine(engine, move |backend| backend.cancel(&id)).await;
}

/// Fail a queued request: the client gets `message`, the request record gets its class.
pub(super) async fn fail_command(command: &mut GenerationCommand, message: String) {
    command.request.obs.error(&message);
    send_failure(command.result.take(), message).await;
}
