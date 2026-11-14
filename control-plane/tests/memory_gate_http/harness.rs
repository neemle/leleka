//! The engine stack, reports and request builders of the memory gate tests.

use crate::common;
use leleka_backend_api::scripted::{ScriptedEngine, ScriptedHandle};
use leleka_backend_api::{InferenceMode, RuntimeConfig, Usage};
use serde_json::{Value, json};
use std::sync::Arc;
use std::time::Duration;
use leleka_control_plane::app::{AppState, EngineLink, ModelView, router};
use leleka_control_plane::backend_worker::{BackendWorkerConfig, WorkerInbox, run_backend_worker};
use leleka_control_plane::memory_view::MemoryView;
use leleka_control_plane::tokenizer::Tokenizer;
use leleka_control_plane::worker::{Control, GenerationCommand, WorkerState, WorkerStatus};
use tokio::sync::{RwLock, mpsc, watch};

pub(super) struct Stack {
    pub(super) base: String,
    pub(super) client: reqwest::Client,
    pub(super) engine: ScriptedHandle,
    pub(super) memory: Arc<MemoryView>,
    pub(super) status: Arc<RwLock<WorkerStatus>>,
    pub(super) stop: watch::Sender<bool>,
    pub(super) worker: tokio::task::JoinHandle<()>,
    pub(super) server: tokio::task::JoinHandle<()>,
}

const REASON: &str = "available 1024 MiB below the hard floor 2048 MiB";

pub(super) fn report(level: &str, retry_after: u64) -> String {
    json!({
        "version": 1,
        "gate": {"level": level, "retry_after_secs": retry_after, "reason": REASON, "available_bytes": 1u64 << 30},
        "counters": {"admitted": 0},
    })
    .to_string()
}

fn worker_config(tokenizer: Arc<Tokenizer>, memory: &Arc<MemoryView>) -> BackendWorkerConfig {
    BackendWorkerConfig {
        tokenizer,
        model: ScriptedEngine::fixture_descriptor(),
        runtime: RuntimeConfig {
            load_config_version: leleka_backend_api::LOAD_CONFIG_VERSION,
            inference_mode: InferenceMode::Native,
            gpu_memory_limit_bytes: None,
            allow_experimental: false,
        },
        max_context: 262_144,
        max_output_tokens: 4096,
        health_interval: Duration::from_millis(10),
        generation_timeout: None,
        stall_timeout: None,
        attach_retry: Duration::from_millis(20),
        cancel_drain_timeout: Duration::from_secs(5),
        prefix_view: None,
        memory_view: Some(memory.clone()),
    }
}

fn app_state(
    status: Arc<RwLock<WorkerStatus>>,
    (requests, control): (mpsc::Sender<GenerationCommand>, mpsc::Sender<Control>),
    (tokenizer, memory): (Arc<Tokenizer>, Arc<MemoryView>),
) -> AppState {
    AppState {
        engine: EngineLink {
            worker: status,
            client: Some(leleka_control_plane::adapters::ChannelEngine::shared(requests)),
            control: Some(control),
            ..Default::default()
        },
        model: ModelView {
            name: Some("fixture".into()),
            tokenizer: Some(Arc::new(leleka_control_plane::codec::qwen_codec_shared(
                tokenizer,
            ))),
            memory,
            ..Default::default()
        },
        ..Default::default()
    }
}

type SpawnedWorker = (
    watch::Sender<bool>,
    mpsc::Sender<GenerationCommand>,
    mpsc::Sender<Control>,
    tokio::task::JoinHandle<()>,
);

/// Runs the backend worker over `engine`; returns its stop switch, its two channels and the task.
fn spawn_worker(
    engine: ScriptedEngine,
    config: BackendWorkerConfig,
    status: Arc<RwLock<WorkerStatus>>,
) -> SpawnedWorker {
    let (stop, stop_rx) = watch::channel(false);
    let (requests, requests_rx) = mpsc::channel(8);
    let (control, control_rx) = mpsc::channel(8);
    let worker = tokio::spawn(run_backend_worker(
        Box::new(engine),
        config,
        status,
        stop_rx,
        WorkerInbox {
            requests: requests_rx,
            control: control_rx,
        },
    ));
    (stop, requests, control, worker)
}

async fn serve(state: AppState) -> (String, tokio::task::JoinHandle<()>) {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let base = format!("http://{}", listener.local_addr().unwrap());
    let app = router(state);
    let server = tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });
    (base, server)
}

impl Stack {
    pub(super) async fn start(name: &str) -> Self {
        let tokenizer = common::tokenizer(&common::scratch(name));
        let (engine, handle) = ScriptedEngine::new(ScriptedEngine::fixture_descriptor());
        let memory = Arc::new(MemoryView::default());
        let config = worker_config(tokenizer.clone(), &memory);
        let status = Arc::new(RwLock::new(WorkerStatus::default()));
        let (stop, requests, control, worker) = spawn_worker(engine, config, status.clone());
        let state = app_state(
            status.clone(),
            (requests, control),
            (tokenizer, memory.clone()),
        );
        let (base, server) = serve(state).await;
        let stack = Self {
            base,
            client: reqwest::Client::new(),
            engine: handle,
            memory,
            status,
            stop,
            worker,
            server,
        };
        stack.wait_ready().await;
        stack
    }

    async fn wait_ready(&self) {
        tokio::time::timeout(Duration::from_secs(10), async {
            while self.status.read().await.state != WorkerState::Ready {
                tokio::time::sleep(Duration::from_millis(5)).await;
            }
        })
        .await
        .expect("worker never became ready");
    }

    /// Publish a report as the engine would and wait until the control plane has copied it.
    pub(super) async fn set_level(&self, level: &str) {
        self.engine.set_memory_report(Some(report(level, 7)));
        tokio::time::timeout(Duration::from_secs(5), async {
            loop {
                if self.memory.status()["gate"]["level"] == level {
                    return;
                }
                tokio::time::sleep(Duration::from_millis(5)).await;
            }
        })
        .await
        .expect("the worker never copied the report");
    }

    pub(super) async fn post(&self, body: &Value) -> reqwest::Response {
        self.client
            .post(format!("{}/v1/responses", self.base))
            .header("content-type", "application/json")
            .body(body.to_string())
            .send()
            .await
            .unwrap()
    }

    pub(super) async fn finish(self) {
        let _ = self.stop.send(true);
        let _ = tokio::time::timeout(Duration::from_secs(10), self.worker).await;
        self.server.abort();
    }
}

pub(super) fn usage() -> Usage {
    Usage {
        input_tokens: 3,
        output_tokens: 1,
        reused_input_tokens: 0,
    }
}

pub(super) fn request(stream: bool) -> Value {
    json!({"model": "fixture", "input": "hi", "stream": stream, "reasoning": {"effort": "none"}})
}
