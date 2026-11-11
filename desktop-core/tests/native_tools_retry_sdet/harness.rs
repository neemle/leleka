//! The synthetic backend and the gateway fixture of the native tool retry tests.

use leleka_backend_api as api;
use serde_json::{Value, json};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;
use strata_desktop_core::runtime_gateway::{Config, Member, Registry};
use strata_desktop_core::runtime_rpc::RuntimeServer;
use tokio::task::JoinHandle;

pub(super) const TOKEN: &str = "synthetic-tools-retry170-token-000000000000";

pub(super) const ENV: &str = "LELEKA_SDET170_TOOLS_RETRY_TOKEN";

pub(super) const INVALID_RAW: &str =
    "NEVER_PUBLISH_INVALID_LITERAL\n<tool_call><function=absent></function></tool_call>";

pub(super) const VALID_RAW: &str =
    "<tool_call><function=read><parameter=path>fixture</parameter></function></tool_call>";

// Each credential is installed only in a child before its Tokio runtime starts.
// Never mutate process environment inside a multithreaded test runtime.
pub(super) fn credential_child(test: &str) -> bool {
    if std::env::var(ENV).as_deref() == Ok(TOKEN) {
        return false;
    }
    let output = std::process::Command::new(std::env::current_exe().unwrap())
        .args([test, "--exact", "--nocapture"])
        .env(ENV, TOKEN)
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "fixture child: {} {}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    true
}

#[derive(Clone, Copy)]
pub(super) enum Behavior {
    InvalidThenValid,
    TwiceInvalid,
    AcceptedFailure,
    MissingTerminal,
    ValidOnly,
    InvalidUsageCached,
    InvalidUsageTotal,
    AggregateOverflow,
}

#[derive(Default)]
pub(super) struct Facts {
    pub(super) ready: AtomicBool,
    pub(super) requests: Mutex<Vec<api::GenerationRequest>>,
    pub(super) threads: Mutex<Vec<std::thread::JoinHandle<()>>>,
}

pub(super) struct Synthetic {
    pub(super) facts: Arc<Facts>,
    pub(super) behavior: Behavior,
}

pub(super) fn descriptor() -> api::ModelDescriptor {
    api::ModelDescriptor {
        family: "qwen4exp".into(),
        architecture: "qwen4exp".into(),
        weight_format: "gguf:iq3_s".into(),
        artifact_digest: "sha256:80d5e3333801cedbca81a5c19c24ed6bb48fd56977acd190318f66b23a1766a3"
            .into(),
    }
}

impl api::Backend for Synthetic {
    fn identity(&self) -> api::BackendIdentity {
        api::BackendIdentity {
            name: "synthetic-tools-http2-sdet".into(),
            implementation_version: "1".into(),
            api_version: 2,
        }
    }
    fn capabilities(&self) -> api::BackendCapabilities {
        api::BackendCapabilities {
            supported_models: if self.facts.ready.load(Ordering::SeqCst) {
                vec![api::SupportedModelTuple {
                    family: "qwen4exp".into(),
                    architecture: "qwen4exp".into(),
                    weight_format: "gguf:iq3_s".into(),
                }]
            } else {
                Vec::new()
            },
            max_concurrent_generations: 1,
            supports_cancellation: true,
            supports_tool_call_streaming: false,
        }
    }
    fn load(
        &mut self,
        model: api::ModelDescriptor,
        config: api::RuntimeConfig,
    ) -> Result<api::LoadedModel, api::BackendError> {
        assert_eq!(model, descriptor());
        assert_eq!(config.inference_mode, api::InferenceMode::Native);
        self.facts.ready.store(true, Ordering::SeqCst);
        Ok(api::LoadedModel {
            handle: "synthetic-tool-handle".into(),
            descriptor: model,
            load_config_version: 1,
            effective_mode: api::InferenceMode::Native,
            mode_identity_digest: format!("sha256:{}", "b".repeat(64)),
        })
    }
    fn unload(&mut self, _: api::LoadedModel) -> Result<(), api::BackendError> {
        self.facts.ready.store(false, Ordering::SeqCst);
        Ok(())
    }
    fn cancel(&mut self, _: &str) -> Result<(), api::BackendError> {
        Ok(())
    }
    fn start_generation(
        &mut self,
        _: &api::LoadedModel,
        request: api::GenerationRequest,
    ) -> Result<api::GenerationStream, api::BackendError> {
        let attempt = {
            let mut observed = self.facts.requests.lock().unwrap();
            let attempt = observed.len();
            observed.push(request);
            attempt
        };
        let (sink, stream) = api::GenerationSink::bounded_channel(4).unwrap();
        let behavior = self.behavior;
        let worker = std::thread::spawn(move || script_attempt(sink, behavior, attempt));
        self.facts.threads.lock().unwrap().push(worker);
        Ok(stream)
    }
}

/// What the generation thread emits for the `attempt`-th request of one scripted behavior.
fn script_attempt(sink: api::GenerationSink, behavior: Behavior, attempt: usize) {
    // MissingTerminal deliberately drops an accepted producer without a terminal.
    if matches!(behavior, Behavior::MissingTerminal) {
        return;
    }
    sink.emit(api::GenerationEvent::TextDelta {
        text: scripted_raw(behavior, attempt).into(),
    })
    .unwrap();
    if matches!(behavior, Behavior::AcceptedFailure) {
        sink.fail(
            api::ErrorCode::BackendUnavailable,
            "NEVER_PUBLISH_PRIVATE_FAILURE",
            true,
        )
        .unwrap();
    } else {
        sink.complete(api::FinishReason::Stop, scripted_usage(behavior, attempt))
            .unwrap();
    }
}

fn scripted_raw(behavior: Behavior, attempt: usize) -> &'static str {
    if matches!(behavior, Behavior::ValidOnly)
        || (matches!(
            behavior,
            Behavior::InvalidThenValid | Behavior::AggregateOverflow
        ) && attempt > 0)
    {
        VALID_RAW
    } else {
        INVALID_RAW
    }
}

fn scripted_usage(behavior: Behavior, attempt: usize) -> api::Usage {
    match behavior {
        Behavior::InvalidUsageCached => api::Usage {
            input_tokens: 11,
            output_tokens: 7,
            reused_input_tokens: 12,
        },
        Behavior::InvalidUsageTotal => api::Usage {
            input_tokens: u64::MAX,
            output_tokens: 1,
            reused_input_tokens: 0,
        },
        Behavior::AggregateOverflow if attempt == 0 => api::Usage {
            input_tokens: u64::MAX,
            output_tokens: 0,
            reused_input_tokens: 0,
        },
        _ => api::Usage {
            input_tokens: 11,
            output_tokens: 7,
            reused_input_tokens: 0,
        },
    }
}

pub(super) struct Fixture {
    pub(super) base: String,
    pub(super) http: reqwest::Client,
    pub(super) facts: Arc<Facts>,
    pub(super) tasks: Vec<JoinHandle<()>>,
}

impl Drop for Fixture {
    fn drop(&mut self) {
        for task in &self.tasks {
            task.abort();
        }
        for worker in self.facts.threads.lock().unwrap().drain(..) {
            worker.join().unwrap();
        }
    }
}

impl Fixture {
    pub(super) async fn new(behavior: Behavior, experimental: bool) -> Self {
        assert_eq!(std::env::var(ENV).as_deref(), Ok(TOKEN));
        let facts = Arc::new(Facts::default());
        let rpc = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = rpc.local_addr().unwrap();
        let runtime = spawn_runtime_server(rpc, facts.clone(), behavior);
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let listen = listener.local_addr().unwrap();
        let registry = registry_for(listen, address, experimental);
        let daemon = serve_registry(listener, registry);
        let fixture = Self {
            base: format!("http://{listen}"),
            http: http_client(5),
            facts,
            tasks: vec![runtime, daemon],
        };
        fixture.load().await;
        fixture
    }
    pub(super) async fn post(&self, path: &str, body: Value) -> reqwest::Response {
        self.http
            .post(format!("{}{path}", self.base))
            .bearer_auth(TOKEN)
            .header("content-type", "application/json")
            .body(body.to_string())
            .send()
            .await
            .unwrap()
    }
    pub(super) async fn load(&self) {
        let snapshot: Value = self
            .http
            .get(format!("{}/runtime/status", self.base))
            .bearer_auth(TOKEN)
            .send()
            .await
            .unwrap()
            .text()
            .await
            .map(|text| serde_json::from_str(&text).unwrap())
            .unwrap();
        let command = json!({
            "model": "native_fixture",
            "operation_id": uuid::Uuid::new_v4().to_string(),
            "epoch": snapshot["runtimes"][0]["epoch"],
            "mode": "native",
        });
        assert_eq!(
            self.post("/runtime/load", command.clone())
                .await
                .status()
                .as_u16(),
            200
        );
        self.wait_for_loaded(&command).await;
    }
    async fn wait_for_loaded(&self, command: &Value) {
        let query = json!({
            "model": command["model"],
            "operation_id": command["operation_id"],
            "epoch": command["epoch"],
        });
        let deadline = tokio::time::Instant::now() + Duration::from_secs(2);
        loop {
            let outcome: Value = self
                .post("/runtime/operation", query.clone())
                .await
                .text()
                .await
                .map(|text| serde_json::from_str(&text).unwrap())
                .unwrap();
            if outcome["state"] != 1 {
                assert_eq!(outcome["state"], 2);
                break;
            }
            assert!(tokio::time::Instant::now() < deadline);
            tokio::time::sleep(Duration::from_millis(2)).await;
        }
    }
    pub(super) async fn response(&self, stream: bool) -> reqwest::Response {
        let read = json!({"type": "function", "name": "read", "parameters": {
            "type": "object", "properties": {"path": {"type": "string"}},
            "required": ["path"], "additionalProperties": false}});
        self.post(
            "/v1/responses",
            json!({"model": "native_fixture", "input": "synthetic read", "tools": [read],
                "tool_choice": "required", "max_output_tokens": 32, "stream": stream}),
        )
        .await
    }
}

fn spawn_runtime_server(
    rpc: tokio::net::TcpListener,
    facts: Arc<Facts>,
    behavior: Behavior,
) -> JoinHandle<()> {
    let server = RuntimeServer::new(Box::new(Synthetic { facts, behavior }), TOKEN.into()).unwrap();
    tokio::spawn(async move {
        server.serve(rpc, std::future::pending()).await.unwrap();
    })
}

fn registry_for(
    listen: std::net::SocketAddr,
    address: std::net::SocketAddr,
    experimental: bool,
) -> Registry {
    Registry::new(Config {
        schema_version: 1,
        listen,
        token_env: ENV.into(),
        http_pool: None,
        experimental_native_tools: experimental,
        runtimes: vec![Member {
            id: "native_fixture".into(),
            address,
            token_env: ENV.into(),
            artifact_digest: descriptor().artifact_digest,
        }],
    })
    .unwrap()
}

fn serve_registry(listener: tokio::net::TcpListener, registry: Registry) -> JoinHandle<()> {
    tokio::spawn(async move {
        axum::serve(listener, registry.router()).await.unwrap();
    })
}

fn http_client(seconds: u64) -> reqwest::Client {
    reqwest::Client::builder()
        .timeout(Duration::from_secs(seconds))
        .build()
        .unwrap()
}

pub(super) fn sse(text: &str) -> Vec<Value> {
    text.split("\n\n")
        .filter_map(|record| record.lines().find_map(|line| line.strip_prefix("data: ")))
        .map(|data| serde_json::from_str(data).unwrap())
        .collect()
}
