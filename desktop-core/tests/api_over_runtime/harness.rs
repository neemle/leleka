//! The gRPC runtime, the gateway stack and the SSE helpers of the API-over-runtime tests.

use leleka_backend_api::scripted::{ScriptedEngine, ScriptedHandle};
use leleka_backend_api::{InferenceMode, RuntimeConfig, Usage};
use leleka_runtime_client::client::RuntimeClient;
use leleka_runtime_client::convert::{config_to_proto, descriptor_to_proto};
use leleka_runtime_client::proto;
use serde_json::{Value, json};
use std::net::SocketAddr;
use std::sync::Arc;
use std::time::{Duration, Instant};
use leleka_control_plane::app::{AppState, EngineLink, ModelView, router};
use leleka_control_plane::backend_worker::{BackendWorkerConfig, WorkerInbox, run_backend_worker};
use leleka_control_plane::tokenizer::Tokenizer;
use leleka_control_plane::worker::{WorkerState, WorkerStatus};
use leleka_engine_host::runtime_rpc::RuntimeServer;
use tokio::sync::{RwLock, mpsc, watch};

pub(super) const TOKEN: &str = "synthetic-api-over-runtime-token-0000";

pub(super) const SPECIALS: [&str; 7] = [
    "<|im_start|>",
    "<|im_end|>",
    "<think>",
    "</think>",
    "<|vision_start|>",
    "<|image_pad|>",
    "<|vision_end|>",
];

pub(super) fn tokenizer(name: &str) -> Arc<Tokenizer> {
    let root = std::env::temp_dir().join(format!("api-over-runtime-{}-{name}", std::process::id()));
    let _ = std::fs::remove_dir_all(&root);
    std::fs::create_dir_all(&root).unwrap();
    write_byte_vocabulary(&root);
    let total = 256 + SPECIALS.len();
    std::fs::write(root.join("merges.txt"), "").unwrap();
    let mut types = vec![1u8; total];
    types[256..].fill(3);
    std::fs::write(
        root.join("token_type.json"),
        serde_json::to_vec(&types).unwrap(),
    )
    .unwrap();
    std::fs::write(
        root.join("tokenizer.json"),
        serde_json::to_vec(&json!({
            "model": "gpt2", "pre": "qwen35", "vocab_size": total, "n_merges": 0,
            "pre_pattern": leleka_tokenizer_pattern(),
            "special_ids": {"tokenizer.ggml.eos_token_id": 257}
        }))
        .unwrap(),
    )
    .unwrap();
    Arc::new(Tokenizer::from_assets(&root).unwrap())
}

fn write_byte_vocabulary(root: &std::path::Path) {
    let mut vocabulary = serde_json::Map::new();
    for (id, ch) in leleka_control_plane::tokenizer::byte_alphabet()
        .0
        .iter()
        .enumerate()
    {
        vocabulary.insert(ch.to_string(), json!(id));
    }
    for (offset, token) in SPECIALS.iter().enumerate() {
        vocabulary.insert((*token).into(), json!(256 + offset));
    }
    std::fs::write(
        root.join("vocab.json"),
        serde_json::to_vec(&vocabulary).unwrap(),
    )
    .unwrap();
}

pub(super) fn leleka_tokenizer_pattern() -> &'static str {
    leleka_control_plane::tokenizer::QWEN35_PATTERN
}

pub(super) fn runtime_config() -> RuntimeConfig {
    RuntimeConfig {
        load_config_version: leleka_backend_api::LOAD_CONFIG_VERSION,
        inference_mode: InferenceMode::Native,
        gpu_memory_limit_bytes: None,
        allow_experimental: false,
    }
}

/// A `RuntimeServer` over a scripted engine, listening on `address` (or a free port).
pub(super) struct Runtime {
    pub(super) address: SocketAddr,
    pub(super) engine: ScriptedHandle,
    pub(super) stop: Option<tokio::sync::oneshot::Sender<()>>,
    pub(super) task: tokio::task::JoinHandle<()>,
}

impl Runtime {
    pub(super) async fn start(address: Option<SocketAddr>) -> Self {
        let (start, handle) = leleka_engine_fake::FakeStart::fixture();
        let engine =
            leleka_engine_core::family::spawn::<leleka_engine_fake::EngineFake>(start).unwrap();
        let handle = handle.recv().unwrap();
        let server = RuntimeServer::new(engine, TOKEN.into()).unwrap();
        let listener =
            tokio::net::TcpListener::bind(address.unwrap_or("127.0.0.1:0".parse().unwrap()))
                .await
                .unwrap();
        let address = listener.local_addr().unwrap();
        let (stop, stopped) = tokio::sync::oneshot::channel::<()>();
        let task = tokio::spawn(async move {
            let _ = server
                .serve(listener, async {
                    let _ = stopped.await;
                })
                .await;
        });
        Self {
            address,
            engine: handle,
            stop: Some(stop),
            task,
        }
    }

    /// What `leleka-cli load` does: one Load RPC for the current epoch, then wait for readiness.
    pub(super) async fn operator_loads_the_model(&self) {
        let mut client = RuntimeClient::connect(self.address, TOKEN.into())
            .await
            .unwrap();
        let epoch = client.snapshot().await.unwrap().epoch;
        let operation = uuid::Uuid::new_v4().to_string();
        client
            .load(proto::LoadRequest {
                operation_id: operation.clone(),
                expected_epoch: epoch,
                model: Some(descriptor_to_proto(&ScriptedEngine::fixture_descriptor())),
                config: Some(config_to_proto(&runtime_config())),
            })
            .await
            .unwrap();
        let deadline = Instant::now() + Duration::from_secs(10);
        while !client.snapshot().await.unwrap().model_ready {
            assert!(Instant::now() < deadline, "the runtime never became ready");
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    }

    pub(super) async fn stop(mut self) {
        let _ = self.stop.take().unwrap().send(());
        let _ = tokio::time::timeout(Duration::from_secs(5), &mut self.task).await;
    }
}

pub(super) struct Stack {
    pub(super) base: String,
    pub(super) client: reqwest::Client,
    pub(super) status: Arc<RwLock<WorkerStatus>>,
    pub(super) stop: watch::Sender<bool>,
    pub(super) worker: tokio::task::JoinHandle<()>,
    pub(super) server: tokio::task::JoinHandle<()>,
}

impl Stack {
    pub(super) async fn start(name: &str, address: SocketAddr) -> Self {
        let tokenizer = tokenizer(name);
        let prefix_view = Arc::new(leleka_control_plane::prefix_view::PrefixView::default());
        let config = worker_config(tokenizer.clone(), prefix_view.clone());
        let status = Arc::new(RwLock::new(WorkerStatus::default()));
        let (stop, stop_rx) = watch::channel(false);
        let (requests, requests_rx) = mpsc::channel(8);
        let (control, control_rx) = mpsc::channel(8);
        let worker = tokio::spawn(run_backend_worker(
            Box::new(grpc_backend(address)),
            config,
            status.clone(),
            stop_rx,
            WorkerInbox {
                requests: requests_rx,
                control: control_rx,
            },
        ));
        let state = app_state(&status, requests, control, tokenizer, prefix_view);
        let (base, server) = serve_router(state).await;
        Self {
            base,
            client: reqwest::Client::new(),
            status,
            stop,
            worker,
            server,
        }
    }

    pub(super) async fn wait_state(&self, wanted: WorkerState) {
        tokio::time::timeout(Duration::from_secs(20), async {
            while self.status.read().await.state != wanted {
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
        })
        .await
        .unwrap_or_else(|_| panic!("worker never reached {wanted:?}"));
    }

    pub(super) async fn post(&self, path: &str, body: &Value) -> (u16, String) {
        let response = self
            .client
            .post(format!("{}{path}", self.base))
            .header("content-type", "application/json")
            .body(body.to_string())
            .send()
            .await
            .unwrap();
        (response.status().as_u16(), response.text().await.unwrap())
    }

    pub(super) async fn finish(self) {
        let _ = self.stop.send(true);
        let _ = tokio::time::timeout(Duration::from_secs(10), self.worker).await;
        self.server.abort();
    }
}

fn worker_config(
    tokenizer: Arc<Tokenizer>,
    prefix_view: Arc<leleka_control_plane::prefix_view::PrefixView>,
) -> BackendWorkerConfig {
    BackendWorkerConfig {
        tokenizer,
        model: ScriptedEngine::fixture_descriptor(),
        runtime: runtime_config(),
        max_context: 262_144,
        max_output_tokens: 4096,
        generation_timeout: None,
        stall_timeout: None,
        attach_retry: Duration::from_millis(50),
        health_interval: Duration::from_millis(50),
        cancel_drain_timeout: Duration::from_secs(5),
        prefix_view: Some(prefix_view),
        memory_view: None,
    }
}

fn app_state(
    status: &Arc<RwLock<WorkerStatus>>,
    requests: mpsc::Sender<leleka_control_plane::worker::GenerationCommand>,
    control: mpsc::Sender<leleka_control_plane::worker::Control>,
    tokenizer: Arc<Tokenizer>,
    prefix_view: Arc<leleka_control_plane::prefix_view::PrefixView>,
) -> AppState {
    AppState {
        engine: EngineLink {
            worker: status.clone(),
            client: Some(leleka_control_plane::adapters::ChannelEngine::shared(requests)),
            control: Some(control),
            ..Default::default()
        },
        model: ModelView {
            name: Some("fixture".into()),
            tokenizer: Some(Arc::new(leleka_control_plane::codec::qwen_codec_shared(
                tokenizer,
            ))),
            prefix_cache: prefix_view,
            ..Default::default()
        },
        ..Default::default()
    }
}

fn grpc_backend(address: SocketAddr) -> leleka_runtime_client::backend::GrpcBackend {
    leleka_runtime_client::backend::GrpcBackend::new(
        tokio::runtime::Handle::current(),
        address,
        TOKEN.into(),
    )
}

/// The HTTP router over `state` on a free loopback port: its base URL and server task.
async fn serve_router(state: AppState) -> (String, tokio::task::JoinHandle<()>) {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let base = format!("http://{}", listener.local_addr().unwrap());
    let app = router(state);
    let server = tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });
    (base, server)
}

/// A loaded runtime and a stack attached to it that has reached `Ready`.
pub(super) async fn ready(name: &str) -> (Runtime, Stack) {
    let runtime = Runtime::start(None).await;
    runtime.operator_loads_the_model().await;
    let stack = Stack::start(name, runtime.address).await;
    stack.wait_state(WorkerState::Ready).await;
    (runtime, stack)
}

pub(super) fn sse_events(body: &str) -> Vec<Value> {
    body.split("\n\n")
        .filter(|frame| !frame.trim().is_empty() && !frame.starts_with(':'))
        .filter_map(|frame| {
            let data = frame
                .lines()
                .filter_map(|line| line.strip_prefix("data:"))
                .map(str::trim_start)
                .collect::<Vec<_>>()
                .join("\n");
            (data != "[DONE]").then(|| serde_json::from_str(&data).unwrap())
        })
        .collect()
}

pub(super) fn body(extra: Value) -> Value {
    let mut value = json!({"model": "fixture", "input": "hi", "reasoning": {"effort": "none"}});
    for (key, item) in extra.as_object().unwrap() {
        value[key] = item.clone();
    }
    value
}

pub(super) fn usage(input: u64, output: u64) -> Usage {
    Usage {
        input_tokens: input,
        output_tokens: output,
        reused_input_tokens: 0,
    }
}

pub(super) fn assert_one_terminal(events: &[Value]) {
    for (index, event) in events.iter().enumerate() {
        assert_eq!(event["sequence_number"], json!(index));
    }
    let terminals = events
        .iter()
        .filter(|e| {
            matches!(
                e["type"].as_str().unwrap(),
                "response.completed" | "response.failed" | "response.incomplete"
            )
        })
        .count();
    assert_eq!(terminals, 1);
    assert!(
        matches!(
            events.last().unwrap()["type"].as_str().unwrap(),
            "response.completed" | "response.failed" | "response.incomplete"
        ),
        "the terminal event is last"
    );
}

pub(super) fn text_of(response: &Value) -> String {
    response["output"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|item| item["type"] == "message")
        .flat_map(|item| item["content"].as_array().unwrap().clone())
        .filter_map(|part| part["text"].as_str().map(str::to_owned))
        .collect()
}
