//! The literal backend and the gateway fixture of the runtime gateway tests.

use leleka_backend_api as api;
use serde_json::{Value, json};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};
use strata_desktop_core::runtime_gateway::{Config, Member, Registry};
use strata_desktop_core::runtime_rpc::RuntimeServer;
use tokio::task::JoinHandle;

pub(super) const TOKEN: &str = "synthetic-sdet170-token-0000000000000000";

pub(super) const ENV: &str = "LELEKA_SDET170_TOKEN";

pub(super) const PRIVATE_ERROR: &str = "synthetic-private-backend-detail";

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
        "exact fixture child failed: {} {}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    true
}

#[derive(Clone, Copy)]
pub(super) enum Behavior {
    Complete,
    CapacityTwice,
    Uncertain,
    AcceptedFailure,
    WaitForCancel,
    MissingTerminal,
    ToolReason,
    DelayedAck,
}

#[derive(Default)]
pub(super) struct Facts {
    pub(super) ready: AtomicBool,
    pub(super) starts: AtomicUsize,
    pub(super) unloads: AtomicUsize,
    pub(super) cancelled: AtomicBool,
    pub(super) loads: Mutex<Vec<api::RuntimeConfig>>,
    pub(super) request_ids: Mutex<Vec<String>>,
}

pub(super) struct LiteralBackend {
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

pub(super) fn failure(code: api::ErrorCode) -> api::BackendError {
    api::BackendError {
        code,
        message: PRIVATE_ERROR.into(),
        retryable: true,
    }
}

impl api::Backend for LiteralBackend {
    fn identity(&self) -> api::BackendIdentity {
        api::BackendIdentity {
            name: "independent-literal-fixture".into(),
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
        self.facts.loads.lock().unwrap().push(config.clone());
        if model != descriptor() || config.inference_mode != api::InferenceMode::Native {
            return Err(failure(api::ErrorCode::UnsupportedModel));
        }
        self.facts.ready.store(true, Ordering::SeqCst);
        Ok(api::LoadedModel {
            handle: "literal-native-handle".into(),
            descriptor: model,
            load_config_version: 1,
            effective_mode: api::InferenceMode::Native,
            mode_identity_digest: format!("sha256:{}", "b".repeat(64)),
        })
    }
    fn unload(&mut self, _: api::LoadedModel) -> Result<(), api::BackendError> {
        self.facts.unloads.fetch_add(1, Ordering::SeqCst);
        self.facts.ready.store(false, Ordering::SeqCst);
        Ok(())
    }
    fn cancel(&mut self, _: &str) -> Result<(), api::BackendError> {
        self.facts.cancelled.store(true, Ordering::SeqCst);
        Ok(())
    }
    fn start_generation(
        &mut self,
        _: &api::LoadedModel,
        request: api::GenerationRequest,
    ) -> Result<api::GenerationStream, api::BackendError> {
        let attempt = self.facts.starts.fetch_add(1, Ordering::SeqCst);
        self.facts
            .request_ids
            .lock()
            .unwrap()
            .push(request.request_id);
        if matches!(self.behavior, Behavior::CapacityTwice) && attempt < 2 {
            return Err(failure(api::ErrorCode::ResourceExhausted));
        }
        if matches!(self.behavior, Behavior::Uncertain) {
            return Err(failure(api::ErrorCode::BackendUnavailable));
        }
        if matches!(self.behavior, Behavior::DelayedAck) {
            // Exceed the daemon's two-second dispatch budget. Its HTTP/2
            // observation disappears before a backend acceptance reply exists.
            std::thread::sleep(Duration::from_millis(2500));
        }
        let (sink, stream) = api::GenerationSink::bounded_channel(4).unwrap();
        let facts = self.facts.clone();
        let behavior = self.behavior;
        std::thread::spawn(move || {
            if matches!(behavior, Behavior::MissingTerminal) {
                return;
            }
            let _ = sink.emit(api::GenerationEvent::TextDelta {
                text: "Літерал".into(),
            });
            if matches!(behavior, Behavior::WaitForCancel) {
                let end = Instant::now() + Duration::from_secs(5);
                while !facts.cancelled.load(Ordering::SeqCst) && Instant::now() < end {
                    std::thread::sleep(Duration::from_millis(2));
                }
                let _ = sink.cancel();
            } else if matches!(behavior, Behavior::AcceptedFailure) {
                let _ = sink.fail(api::ErrorCode::BackendUnavailable, PRIVATE_ERROR, true);
            } else {
                let usage = api::Usage {
                    input_tokens: 7,
                    output_tokens: 1,
                    reused_input_tokens: 0,
                };
                let _ = sink.emit(api::GenerationEvent::Usage(usage.clone()));
                let reason = if matches!(behavior, Behavior::ToolReason) {
                    api::FinishReason::ToolCalls
                } else {
                    api::FinishReason::Stop
                };
                let _ = sink.complete(reason, usage);
            }
        });
        Ok(stream)
    }
}

pub(super) struct Fixture {
    pub(super) base: String,
    pub(super) http: reqwest::Client,
    pub(super) facts: Vec<Arc<Facts>>,
    pub(super) tasks: Vec<JoinHandle<()>>,
}

impl Drop for Fixture {
    fn drop(&mut self) {
        for facts in &self.facts {
            facts.cancelled.store(true, Ordering::SeqCst);
        }
        for task in &self.tasks {
            task.abort();
        }
    }
}

impl Fixture {
    pub(super) async fn new(behaviors: &[Behavior]) -> Self {
        assert_eq!(
            std::env::var(ENV).as_deref(),
            Ok(TOKEN),
            "supply the documented synthetic fixture credential to this test executable"
        );
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let listen = listener.local_addr().unwrap();
        let mut facts = Vec::new();
        let mut tasks = Vec::new();
        let mut runtimes = Vec::new();
        for (index, behavior) in behaviors.iter().copied().enumerate() {
            let observed = Arc::new(Facts::default());
            let server = RuntimeServer::new(
                Box::new(LiteralBackend {
                    facts: observed.clone(),
                    behavior,
                }),
                TOKEN.into(),
            )
            .unwrap();
            let rpc = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
            let address = rpc.local_addr().unwrap();
            tasks.push(tokio::spawn(async move {
                server.serve(rpc, std::future::pending()).await.unwrap();
            }));
            runtimes.push(Member {
                id: format!("native{index}"),
                address,
                token_env: ENV.into(),
                artifact_digest: descriptor().artifact_digest,
            });
            facts.push(observed);
        }
        let registry = Registry::new(Config {
            schema_version: 1,
            listen,
            token_env: ENV.into(),
            runtimes,
            http_pool: None,
            experimental_native_tools: false,
        })
        .unwrap();
        tasks.push(tokio::spawn(async move {
            axum::serve(listener, registry.router()).await.unwrap();
        }));
        Self {
            base: format!("http://{listen}"),
            http: reqwest::Client::builder()
                .timeout(Duration::from_secs(4))
                .build()
                .unwrap(),
            facts,
            tasks,
        }
    }
    pub(super) async fn get(&self, route: &str, authorized: bool) -> (u16, Value) {
        let mut request = self.http.get(format!("{}{route}", self.base));
        if authorized {
            request = request.bearer_auth(TOKEN);
        }
        decode(request.send().await.unwrap()).await
    }
    pub(super) async fn post(&self, route: &str, body: Value) -> (u16, Value) {
        decode(
            self.http
                .post(format!("{}{route}", self.base))
                .bearer_auth(TOKEN)
                .header("content-type", "application/json")
                .body(body.to_string())
                .send()
                .await
                .unwrap(),
        )
        .await
    }
    pub(super) async fn epoch(&self, model: &str) -> String {
        let (status, value) = self.get("/runtime/status", true).await;
        assert_eq!(status, 200);
        value["runtimes"]
            .as_array()
            .unwrap()
            .iter()
            .find(|v| v["id"] == model)
            .unwrap()["epoch"]
            .as_str()
            .unwrap()
            .into()
    }
    pub(super) async fn outcome(&self, command: &Value) -> Value {
        let query = json!({"model":command["model"],"operation_id":command["operation_id"],"epoch":command["epoch"]});
        let end = tokio::time::Instant::now() + Duration::from_secs(2);
        loop {
            let (status, value) = self.post("/runtime/operation", query.clone()).await;
            assert_eq!(status, 200);
            if value["state"] != 1 {
                return value;
            }
            assert!(
                tokio::time::Instant::now() < end,
                "operation did not finish"
            );
            tokio::time::sleep(Duration::from_millis(2)).await;
        }
    }
    pub(super) async fn native(&self, model: &str) -> Value {
        let command = json!({"model":model,"operation_id":uuid::Uuid::new_v4().to_string(),"epoch":self.epoch(model).await,"mode":"native"});
        let (status, _) = self.post("/runtime/load", command.clone()).await;
        assert_eq!(status, 200);
        assert_eq!(self.outcome(&command).await["state"], 2);
        command
    }
    pub(super) async fn response(&self, stream: bool) -> reqwest::Response {
        self.http.post(format!("{}/v1/responses", self.base)).bearer_auth(TOKEN).header("content-type", "application/json").body(json!({"model":"native0","input":"synthetic question","max_output_tokens":1,"stream":stream}).to_string()).send().await.unwrap()
    }
}

pub(super) async fn decode(response: reqwest::Response) -> (u16, Value) {
    let code = response.status().as_u16();
    let text = response.text().await.unwrap();
    assert!(!text.contains(PRIVATE_ERROR));
    (code, serde_json::from_str(&text).unwrap())
}

pub(super) fn sse(text: &str) -> Vec<Value> {
    text.split("\n\n")
        .filter(|v| !v.is_empty())
        .map(|record| {
            let data = record
                .lines()
                .find_map(|line| line.strip_prefix("data: "))
                .unwrap();
            serde_json::from_str(data).unwrap()
        })
        .collect()
}
