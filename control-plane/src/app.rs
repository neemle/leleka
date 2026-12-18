use axum::{
    Json, Router,
    extract::{DefaultBodyLimit, RawQuery, State},
    http::{HeaderMap, StatusCode},
    middleware,
    response::{IntoResponse, Response},
    routing::{get, post},
};
use serde::Serialize;

use crate::{
    responses,
    worker::{WorkerState, WorkerStatus},
};

#[derive(Serialize)]
struct HealthResponse {
    status: &'static str,
}

#[derive(Serialize)]
struct StatusResponse {
    service: &'static str,
    server_pid: u32,
    model: Option<String>,
    version: &'static str,
    worker: WorkerState,
    ready: bool,
    max_context: Option<usize>,
}

/// The generations this server runs at once. It is one for every deployment it serves, and the same figure
/// `/v1/status` answers as `concurrency.serving`.
pub(crate) const SERVING_SLOTS: u64 = 1;

/// The generations shown by default in `requests` (the Python Monitor shows twelve).
const RECENT_REQUESTS: usize = 12;

#[cfg(test)]
mod tests;

mod state;
pub use state::{AppState, EngineLink, HttpPolicy, ModelView, Services};
mod routes;
pub use routes::*;
mod admin_routes;
use admin_routes::*;
mod readiness;
pub(crate) use readiness::inference_ready;
use readiness::*;
mod metrics_document;
pub use metrics_document::*;
