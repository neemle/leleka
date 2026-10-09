//! New tool retry fences across actual authenticated HTTP/2 and daemon HTTP.
//! Synthetic Backend events attest protocol behavior only, never model/GPU quality.
use leleka_backend_api as api;
use serde_json::{Value, json};
use std::{
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, Ordering},
    },
    time::Duration,
};
use strata_desktop_core::{
    runtime_gateway::{Config, Member, Registry},
    runtime_rpc::RuntimeServer,
};
use tokio::task::JoinHandle;

const TOKEN: &str = "synthetic-tools-retry170-token-000000000000";
const ENV: &str = "LELEKA_SDET170_TOOLS_RETRY_TOKEN";
const INVALID_RAW: &str =
    "NEVER_PUBLISH_INVALID_LITERAL\n<tool_call><function=absent></function></tool_call>";
const VALID_RAW: &str =
    "<tool_call><function=read><parameter=path>fixture</parameter></function></tool_call>";

// Each credential is installed only in a child before its Tokio runtime starts.
// Never mutate process environment inside a multithreaded test runtime.
fn credential_child(test: &str) -> bool {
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
enum Behavior {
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
struct Facts {
    ready: AtomicBool,
    requests: Mutex<Vec<api::GenerationRequest>>,
    threads: Mutex<Vec<std::thread::JoinHandle<()>>>,
}
struct Synthetic {
    facts: Arc<Facts>,
    behavior: Behavior,
}
fn descriptor() -> api::ModelDescriptor {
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
        let worker = std::thread::spawn(move || {
            // MissingTerminal deliberately drops an accepted producer without a terminal.
            if matches!(behavior, Behavior::MissingTerminal) {
                return;
            }
            let raw = if matches!(behavior, Behavior::ValidOnly)
                || (matches!(
                    behavior,
                    Behavior::InvalidThenValid | Behavior::AggregateOverflow
                ) && attempt > 0)
            {
                VALID_RAW
            } else {
                INVALID_RAW
            };
            sink.emit(api::GenerationEvent::TextDelta { text: raw.into() })
                .unwrap();
            if matches!(behavior, Behavior::AcceptedFailure) {
                sink.fail(
                    api::ErrorCode::BackendUnavailable,
                    "NEVER_PUBLISH_PRIVATE_FAILURE",
                    true,
                )
                .unwrap();
            } else {
                let usage = match behavior {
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
                };
                sink.complete(api::FinishReason::Stop, usage).unwrap();
            }
        });
        self.facts.threads.lock().unwrap().push(worker);
        Ok(stream)
    }
}

struct Fixture {
    base: String,
    http: reqwest::Client,
    facts: Arc<Facts>,
    tasks: Vec<JoinHandle<()>>,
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
    async fn new(behavior: Behavior, experimental: bool) -> Self {
        assert_eq!(std::env::var(ENV).as_deref(), Ok(TOKEN));
        let facts = Arc::new(Facts::default());
        let rpc = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = rpc.local_addr().unwrap();
        let server = RuntimeServer::new(
            Box::new(Synthetic {
                facts: facts.clone(),
                behavior,
            }),
            TOKEN.into(),
        )
        .unwrap();
        let runtime = tokio::spawn(async move {
            server.serve(rpc, std::future::pending()).await.unwrap();
        });
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let listen = listener.local_addr().unwrap();
        let registry = Registry::new(Config {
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
        .unwrap();
        let daemon = tokio::spawn(async move {
            axum::serve(listener, registry.router()).await.unwrap();
        });
        let fixture = Self {
            base: format!("http://{listen}"),
            http: reqwest::Client::builder()
                .timeout(Duration::from_secs(5))
                .build()
                .unwrap(),
            facts,
            tasks: vec![runtime, daemon],
        };
        fixture.load().await;
        fixture
    }
    async fn post(&self, path: &str, body: Value) -> reqwest::Response {
        self.http
            .post(format!("{}{path}", self.base))
            .bearer_auth(TOKEN)
            .header("content-type", "application/json")
            .body(body.to_string())
            .send()
            .await
            .unwrap()
    }
    async fn load(&self) {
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
        let command = json!({"model":"native_fixture","operation_id":uuid::Uuid::new_v4().to_string(),"epoch":snapshot["runtimes"][0]["epoch"],"mode":"native"});
        assert_eq!(
            self.post("/runtime/load", command.clone())
                .await
                .status()
                .as_u16(),
            200
        );
        let query = json!({"model":command["model"],"operation_id":command["operation_id"],"epoch":command["epoch"]});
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
    async fn response(&self, stream: bool) -> reqwest::Response {
        self.post("/v1/responses",json!({"model":"native_fixture","input":"synthetic read",
            "tools":[{"type":"function","name":"read","parameters":{"type":"object","properties":{"path":{"type":"string"}},"required":["path"],"additionalProperties":false}}],
            "tool_choice":"required","max_output_tokens":32,"stream":stream})).await
    }
}
fn sse(text: &str) -> Vec<Value> {
    text.split("\n\n")
        .filter_map(|record| record.lines().find_map(|line| line.strip_prefix("data: ")))
        .map(|data| serde_json::from_str(data).unwrap())
        .collect()
}
fn assert_public_sequence(events: &[Value], id: &str) {
    for (sequence, event) in events.iter().enumerate() {
        assert_eq!(event["sequence_number"], sequence);
        assert_eq!(event["response_id"], id);
    }
    assert_eq!(
        events
            .iter()
            .filter(|e| e["type"] == "response.created")
            .count(),
        1
    );
}

#[tokio::test]
async fn completed_invalid_then_valid_uses_two_fresh_ids_one_public_response() {
    if credential_child("completed_invalid_then_valid_uses_two_fresh_ids_one_public_response") {
        return;
    }
    let f = Fixture::new(Behavior::InvalidThenValid, true).await;
    let response = f.response(true).await;
    assert_eq!(response.status().as_u16(), 200);
    let raw = response.text().await.unwrap();
    assert!(!raw.contains("NEVER_PUBLISH_INVALID_LITERAL"));
    assert!(!raw.contains("absent"));
    assert!(!raw.contains("response.output_text.delta"));
    let events = sse(&raw);
    let observed = f.facts.requests.lock().unwrap();
    assert_eq!(observed.len(), 2);
    assert_ne!(observed[0].request_id, observed[1].request_id);
    for request in observed.iter() {
        uuid::Uuid::parse_str(&request.request_id).unwrap();
    }
    assert_eq!(observed[0].prompt, observed[1].prompt);
    assert_eq!(observed[0].max_output_tokens, observed[1].max_output_tokens);
    let id = format!("resp_{}", observed[0].request_id.replace('-', ""));
    assert_public_sequence(&events, &id);
    assert_eq!(
        events
            .iter()
            .filter(|e| e["type"] == "response.completed")
            .count(),
        1
    );
    assert_eq!(
        events
            .iter()
            .filter(|e| e["type"] == "response.failed")
            .count(),
        0
    );
    let terminal = &events.last().unwrap()["response"];
    assert_eq!(terminal["id"], id);
    assert_eq!(terminal["status"], "completed");
    assert_eq!(terminal["output"].as_array().unwrap().len(), 1);
    let call = &terminal["output"][0];
    assert_eq!(call["type"], "function_call");
    assert_eq!(call["name"], "read");
    assert_eq!(
        serde_json::from_str::<Value>(call["arguments"].as_str().unwrap()).unwrap(),
        json!({"path":"fixture"})
    );
    assert_eq!(
        events
            .iter()
            .filter(|e| e["type"] == "response.output_item.added")
            .count(),
        1
    );
    assert!(
        events
            .iter()
            .filter(|e| e["type"] == "response.output_item.added")
            .all(|e| e["item"]["call_id"] == call["call_id"])
    );
}

#[tokio::test]
async fn twice_completed_invalid_has_one_failure_and_no_third_attempt() {
    if credential_child("twice_completed_invalid_has_one_failure_and_no_third_attempt") {
        return;
    }
    let f = Fixture::new(Behavior::TwiceInvalid, true).await;
    let raw = f.response(true).await.text().await.unwrap();
    assert!(!raw.contains("NEVER_PUBLISH_INVALID_LITERAL"));
    let events = sse(&raw);
    assert_eq!(f.facts.requests.lock().unwrap().len(), 2);
    assert_eq!(
        events
            .iter()
            .filter(|e| e["type"] == "response.failed")
            .count(),
        1
    );
    assert_eq!(
        events
            .iter()
            .filter(|e| e["type"] == "response.output_item.added")
            .count(),
        0
    );
    assert_eq!(
        events.last().unwrap()["response"]["error"]["code"],
        "tool_retry_exhausted"
    );
    assert_eq!(events.last().unwrap()["response"]["output"], json!([]));
}

#[tokio::test]
async fn accepted_backend_failure_never_regenerates_or_publishes_buffered_text() {
    if credential_child("accepted_backend_failure_never_regenerates_or_publishes_buffered_text") {
        return;
    }
    let f = Fixture::new(Behavior::AcceptedFailure, true).await;
    let raw = f.response(true).await.text().await.unwrap();
    assert!(!raw.contains("NEVER_PUBLISH_INVALID_LITERAL"));
    assert!(!raw.contains("NEVER_PUBLISH_PRIVATE_FAILURE"));
    let events = sse(&raw);
    assert_eq!(f.facts.requests.lock().unwrap().len(), 1);
    assert_eq!(
        events
            .iter()
            .filter(|e| e["type"] == "response.failed")
            .count(),
        1
    );
    assert_eq!(
        events
            .iter()
            .filter(|e| e["type"] == "response.output_item.added")
            .count(),
        0
    );
    assert_eq!(events.last().unwrap()["response"]["output"], json!([]));
}

#[tokio::test]
async fn accepted_producer_eof_without_terminal_never_retries() {
    if credential_child("accepted_producer_eof_without_terminal_never_retries") {
        return;
    }
    let f = Fixture::new(Behavior::MissingTerminal, true).await;
    let response = f.response(false).await;
    assert_eq!(response.status().as_u16(), 502);
    let body: Value = serde_json::from_str(&response.text().await.unwrap()).unwrap();
    assert_eq!(body["status"], "failed");
    assert_eq!(body["output"], json!([]));
    assert_eq!(f.facts.requests.lock().unwrap().len(), 1);
}

#[tokio::test]
async fn default_off_tool_adapter_refuses_before_backend_generation() {
    if credential_child("default_off_tool_adapter_refuses_before_backend_generation") {
        return;
    }
    let f = Fixture::new(Behavior::InvalidThenValid, false).await;
    let response = f.response(false).await;
    assert_eq!(response.status().as_u16(), 400);
    assert!(f.facts.requests.lock().unwrap().is_empty());
}

#[tokio::test]
async fn usage_accounting_sums_both_completed_attempts_before_publication() {
    if credential_child("usage_accounting_sums_both_completed_attempts_before_publication") {
        return;
    }
    let f = Fixture::new(Behavior::InvalidThenValid, true).await;
    let response = f.response(true).await;
    assert_eq!(response.status().as_u16(), 200);
    let raw = response.text().await.unwrap();
    assert!(!raw.contains("NEVER_PUBLISH_INVALID_LITERAL"));
    let events = sse(&raw);
    assert_eq!(f.facts.requests.lock().unwrap().len(), 2);
    assert_eq!(
        events.last().unwrap()["response"]["usage"],
        json!({"input_tokens":22,"output_tokens":14,"total_tokens":36,"input_tokens_details":{"cached_tokens":0}})
    );
    assert_eq!(events.last().unwrap()["type"], "response.completed");
}

#[tokio::test]
async fn usage_accounting_single_completed_attempt_is_unchanged() {
    if credential_child("usage_accounting_single_completed_attempt_is_unchanged") {
        return;
    }
    let f = Fixture::new(Behavior::ValidOnly, true).await;
    let response = f.response(false).await;
    assert_eq!(response.status().as_u16(), 200);
    let body: Value = serde_json::from_str(&response.text().await.unwrap()).unwrap();
    assert_eq!(f.facts.requests.lock().unwrap().len(), 1);
    assert_eq!(
        body["usage"],
        json!({"input_tokens":11,"output_tokens":7,"total_tokens":18,"input_tokens_details":{"cached_tokens":0}})
    );
    assert_eq!(body["status"], "completed");
}

async fn malformed_usage_refuses_without_regeneration(behavior: Behavior) {
    let f = Fixture::new(behavior, true).await;
    let response = f.response(false).await;
    assert_eq!(response.status().as_u16(), 502);
    let body: Value = serde_json::from_str(&response.text().await.unwrap()).unwrap();
    assert_eq!(body["status"], "failed");
    assert_eq!(body["output"], json!([]));
    assert_eq!(body["usage"], Value::Null);
    assert_eq!(f.facts.requests.lock().unwrap().len(), 1);
}

#[tokio::test]
async fn usage_accounting_cached_greater_than_input_fences_retry() {
    if credential_child("usage_accounting_cached_greater_than_input_fences_retry") {
        return;
    }
    malformed_usage_refuses_without_regeneration(Behavior::InvalidUsageCached).await;
}

#[tokio::test]
async fn usage_accounting_individual_total_overflow_fences_retry() {
    if credential_child("usage_accounting_individual_total_overflow_fences_retry") {
        return;
    }
    malformed_usage_refuses_without_regeneration(Behavior::InvalidUsageTotal).await;
}

#[tokio::test]
async fn usage_accounting_aggregate_overflow_refuses_after_two_known_attempts() {
    if credential_child("usage_accounting_aggregate_overflow_refuses_after_two_known_attempts") {
        return;
    }
    let f = Fixture::new(Behavior::AggregateOverflow, true).await;
    let response = f.response(false).await;
    assert_eq!(response.status().as_u16(), 502);
    let body: Value = serde_json::from_str(&response.text().await.unwrap()).unwrap();
    assert_eq!(body["status"], "failed");
    assert_eq!(body["output"], json!([]));
    assert_eq!(body["usage"], Value::Null);
    assert_eq!(f.facts.requests.lock().unwrap().len(), 2);
}
