use std::sync::Arc;

use axum::{
    Json, Router,
    extract::{DefaultBodyLimit, RawQuery, State},
    http::{HeaderMap, StatusCode},
    middleware,
    response::{IntoResponse, Response},
    routing::{get, post},
};
use serde::Serialize;
use tokio::sync::{RwLock, mpsc};

use crate::ports::{
    SharedClock, SharedEngine, SharedResponseStore, SharedToolHub, SharedVisionEncoder,
};

use crate::{
    adapters::ChannelEngine,
    codec::TextCodec,
    responses,
    worker::{GenerationCommand, WorkerState, WorkerStatus},
};

#[derive(Clone)]
pub struct AppState {
    pub queue_timeout: Option<std::time::Duration>,
    pub lifecycle: crate::lifecycle::Lifecycle,
    pub api_key: Option<Arc<crate::auth::ApiKey>>,
    pub model: Option<String>,
    pub worker: Arc<RwLock<WorkerStatus>>,
    /// With a worker pool, the status of every member (the first is `worker`); empty otherwise.
    pub pool: Vec<Arc<RwLock<WorkerStatus>>>,
    pub tokenizer: Option<Arc<dyn TextCodec>>,
    /// The engine the generation routes submit to; `None` until a worker is configured.
    pub engine: Option<SharedEngine>,
    /// Stored Responses (`store`, `previous_response_id`, `GET/DELETE /v1/responses/{id}`).
    pub responses: SharedResponseStore,
    /// Wall and monotonic time: queue deadlines, uptime, response timestamps.
    pub clock: SharedClock,
    pub settings: Arc<crate::settings::Settings>,
    /// Other names of the model (`aliases` in the config), answered like the model's own.
    pub aliases: Arc<Vec<String>>,
    /// Browser pages of these origins may call `/v1/*`.
    pub cors: Arc<leleka_serving_policy::cors::Cors>,
    /// Origins that count as this server's own page for `/settings` and `/v1/load|unload`.
    pub trusted_origins: Arc<Vec<String>>,
    /// Administrative channel to the worker supervisor (load/unload); `None` without a worker.
    pub control: Option<mpsc::Sender<crate::worker::Control>>,
    pub started_at: std::time::SystemTime,
    /// Source of the model's chat template, served by `/props`.
    pub chat_template: Option<Arc<str>>,
    /// The MCP servers configured for the operator (`GET /mcp`).
    pub mcp: Option<SharedToolHub>,
    /// The resident image encoder (`vision` in the config); `None`: this server cannot read images.
    pub vision: Option<SharedVisionEncoder>,
    /// The engine's prefix-cache summary for a pool router (`GET /v1/status`, `POST /v1/prefix_match`).
    pub prefix_cache: Arc<crate::prefix_view::PrefixView>,
    /// The engine's memory-governor report: the pressure gate and the numbers behind `GET /v1/status` `memory` (`docs/memory-safety.md`).
    pub memory: Arc<crate::memory_view::MemoryView>,
    /// The API request monitor (`api_monitor` in the config; off by default): `GET /api/requests`.
    pub monitor: Arc<crate::request_monitor::RequestMonitor>,
}

impl AppState {
    /// Give the state a command channel of `capacity` places as its engine; the worker side reads the receiver.
    pub fn attach_engine(&mut self, capacity: usize) -> mpsc::Receiver<GenerationCommand> {
        let (engine, receiver) = ChannelEngine::channel(capacity, self.clock.clone());
        self.engine = Some(engine);
        receiver
    }
}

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

/// The generations shown by default in `requests` (the Python Monitor shows twelve).
const RECENT_REQUESTS: usize = 12;

#[cfg(test)]
mod tests;

mod impl_default_for_appstate;
#[allow(unused_imports)]
pub use impl_default_for_appstate::*;
mod metrics_document;
#[allow(unused_imports)]
pub use metrics_document::*;
