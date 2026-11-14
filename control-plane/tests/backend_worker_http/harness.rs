//! The scripted engine stack, the tokenizer and the SSE helpers of the backend worker tests.

use crate::common;
use leleka_backend_api::scripted::{Script, ScriptedEngine, ScriptedHandle};
use leleka_backend_api::{InferenceMode, RuntimeConfig, Usage};
use serde_json::{Value, json};
use std::sync::Arc;
use std::time::Duration;
use leleka_control_plane::app::{AppState, EngineLink, ModelView, Services, router};
use leleka_control_plane::backend_worker::{BackendWorkerConfig, WorkerInbox, run_backend_worker};
use leleka_control_plane::tokenizer::Tokenizer;
use leleka_control_plane::worker::{Control, GenerationCommand, WorkerState, WorkerStatus};
use tokio::sync::{RwLock, mpsc, watch};

/// The byte alphabet, the specials and the merged tokens, with the vocabulary size.
fn merging_vocabulary() -> (serde_json::Map<String, Value>, usize) {
    let mut vocabulary = serde_json::Map::new();
    for (id, ch) in leleka_control_plane::tokenizer::byte_alphabet()
        .0
        .iter()
        .enumerate()
    {
        vocabulary.insert(ch.to_string(), json!(id));
    }
    let mut next = 256;
    for token in common::SPECIALS {
        vocabulary.insert(token.into(), json!(next));
        next += 1;
    }
    let merged = ["he", "ll", "hell", "ok", "to", "too", "tool"];
    for token in merged {
        vocabulary.insert(token.into(), json!(next));
        next += 1;
    }
    (vocabulary, next)
}

/// Writes the vocabulary and the merges; returns the vocabulary size.
fn write_merging_vocabulary(root: &std::path::Path) -> usize {
    let (vocabulary, next) = merging_vocabulary();
    std::fs::write(
        root.join("vocab.json"),
        serde_json::to_vec(&vocabulary).unwrap(),
    )
    .unwrap();
    std::fs::write(
        root.join("merges.txt"),
        "h e\nl l\nhe ll\no k\nt o\nto o\ntoo l",
    )
    .unwrap();
    next
}

fn write_merging_metadata(root: &std::path::Path, next: usize) {
    let mut types = vec![1u8; next];
    for t in types[256..256 + common::SPECIALS.len()].iter_mut() {
        *t = 3;
    }
    std::fs::write(
        root.join("token_type.json"),
        serde_json::to_vec(&types).unwrap(),
    )
    .unwrap();
    std::fs::write(
        root.join("tokenizer.json"),
        serde_json::to_vec(&json!({
            "model": "gpt2", "pre": "qwen35", "vocab_size": next, "n_merges": 7,
            "pre_pattern": leleka_tokenizer::QWEN35_PATTERN,
            "special_ids": {"tokenizer.ggml.eos_token_id": 257}
        }))
        .unwrap(),
    )
    .unwrap();
}

/// A tokenizer with a few merges, so that re-tokenizing a piece of text does not give the ids the
/// whole text has (the engine never reports ids; only bytes must survive).
pub(super) fn merging_tokenizer(dir: &std::path::Path) -> Arc<Tokenizer> {
    let root = dir.join("tokenizer");
    std::fs::create_dir(&root).unwrap();
    let next = write_merging_vocabulary(&root);
    write_merging_metadata(&root, next);
    Arc::new(Tokenizer::from_assets(&root).unwrap())
}

pub(super) struct Stack {
    pub(super) base: String,
    pub(super) client: reqwest::Client,
    pub(super) engine: ScriptedHandle,
    pub(super) status: Arc<RwLock<WorkerStatus>>,
    pub(super) stop: watch::Sender<bool>,
    pub(super) worker: tokio::task::JoinHandle<()>,
    pub(super) server: tokio::task::JoinHandle<()>,
    pub(super) tokenizer: Arc<Tokenizer>,
    pub(super) state: AppState,
}

pub(super) fn runtime_config() -> RuntimeConfig {
    RuntimeConfig {
        load_config_version: leleka_backend_api::LOAD_CONFIG_VERSION,
        inference_mode: InferenceMode::Native,
        gpu_memory_limit_bytes: None,
        allow_experimental: false,
    }
}

fn default_worker_config(tokenizer: Arc<Tokenizer>) -> BackendWorkerConfig {
    BackendWorkerConfig {
        tokenizer,
        model: ScriptedEngine::fixture_descriptor(),
        runtime: runtime_config(),
        max_context: 262_144,
        max_output_tokens: 4096,
        health_interval: Duration::from_millis(20),
        generation_timeout: None,
        stall_timeout: None,
        attach_retry: Duration::from_millis(20),
        cancel_drain_timeout: Duration::from_secs(5),
        prefix_view: None,
        memory_view: None,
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

fn app_state(
    status: Arc<RwLock<WorkerStatus>>,
    (requests, control): (mpsc::Sender<GenerationCommand>, mpsc::Sender<Control>),
    (tokenizer, monitor): (Arc<Tokenizer>, bool),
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
            ..Default::default()
        },
        services: Services {
            monitor: Arc::new(leleka_control_plane::request_monitor::RequestMonitor::new(
                monitor,
            )),
            ..Default::default()
        },
        ..Default::default()
    }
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
        Self::start_with(name, |_| {}).await
    }

    pub(super) async fn start_with(
        name: &str,
        tune: impl FnOnce(&mut BackendWorkerConfig),
    ) -> Self {
        Self::start_full(name, tune, false).await
    }

    /// The same stack with the API request monitor (`api_monitor`) on.
    pub(super) async fn start_monitored(name: &str) -> Self {
        Self::start_full(name, |_| {}, true).await
    }

    pub(super) async fn start_full(
        name: &str,
        tune: impl FnOnce(&mut BackendWorkerConfig),
        monitor: bool,
    ) -> Self {
        let tokenizer = merging_tokenizer(&common::scratch(name));
        let (engine, handle) = ScriptedEngine::new(ScriptedEngine::fixture_descriptor());
        let mut config = default_worker_config(tokenizer.clone());
        tune(&mut config);
        let status = Arc::new(RwLock::new(WorkerStatus::default()));
        let (stop, requests, control, worker) = spawn_worker(engine, config, status.clone());
        let channels = (requests, control);
        let state = app_state(status.clone(), channels, (tokenizer.clone(), monitor));
        let (base, server) = serve(state.clone()).await;
        let stack = Self {
            base,
            client: reqwest::Client::new(),
            engine: handle,
            status,
            stop,
            worker,
            server,
            tokenizer,
            state,
        };
        stack.wait_state(WorkerState::Ready).await;
        stack
    }

    pub(super) async fn wait_state(&self, wanted: WorkerState) {
        tokio::time::timeout(Duration::from_secs(10), async {
            while self.status.read().await.state != wanted {
                tokio::time::sleep(Duration::from_millis(5)).await;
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
        let status = response.status().as_u16();
        (status, response.text().await.unwrap())
    }

    pub(super) async fn get(&self, path: &str) -> (u16, String) {
        let response = self
            .client
            .get(format!("{}{path}", self.base))
            .send()
            .await
            .unwrap();
        let status = response.status().as_u16();
        (status, response.text().await.unwrap())
    }

    pub(super) async fn finish(self) {
        let _ = self.stop.send(true);
        let _ = tokio::time::timeout(Duration::from_secs(10), self.worker).await;
        self.server.abort();
    }
}

/// The JSON `data:` frames of an SSE body, in order (comments and `[DONE]` skipped).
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

pub(super) fn types(events: &[Value]) -> Vec<&str> {
    events
        .iter()
        .map(|event| event["type"].as_str().unwrap())
        .collect()
}

/// The protocol invariants every Responses stream must keep.
pub(super) fn assert_stream_invariants(events: &[Value]) {
    assert!(!events.is_empty());
    for (index, event) in events.iter().enumerate() {
        assert_eq!(event["sequence_number"], json!(index), "{event}");
    }
    let terminal = [
        "response.completed",
        "response.failed",
        "response.incomplete",
    ];
    let terminals: Vec<_> = types(events)
        .into_iter()
        .filter(|kind| terminal.contains(kind))
        .collect();
    assert_eq!(
        terminals.len(),
        1,
        "exactly one terminal event: {terminals:?}"
    );
    assert!(
        terminal.contains(&events.last().unwrap()["type"].as_str().unwrap()),
        "the terminal event is last"
    );
    assert_eq!(events[0]["type"], "response.created");
}

pub(super) fn usage(input: u64, output: u64, reused: u64) -> Usage {
    Usage {
        input_tokens: input,
        output_tokens: output,
        reused_input_tokens: reused,
    }
}

pub(super) fn body(extra: Value) -> Value {
    let mut value = json!({"model": "fixture", "input": "hi", "reasoning": {"effort": "none"}});
    for (key, item) in extra.as_object().unwrap() {
        value[key] = item.clone();
    }
    value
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

pub(super) fn tool_markup(name: &str, arguments: &Value) -> String {
    let mut out = format!("<tool_call>\n<function={name}>\n");
    for (key, value) in arguments.as_object().unwrap() {
        let rendered = value
            .as_str()
            .map_or_else(|| value.to_string(), str::to_owned);
        out.push_str(&format!("<parameter={key}>\n{rendered}\n</parameter>\n"));
    }
    out.push_str("</function>\n</tool_call>");
    out
}

pub(super) fn chunks(text: &str, size: usize) -> Vec<String> {
    let chars: Vec<char> = text.chars().collect();
    chars
        .chunks(size)
        .map(|part| part.iter().collect())
        .collect()
}

pub(super) fn scripted_text(engine: &ScriptedHandle, text: &str, size: usize) {
    let owned = chunks(text, size);
    let refs: Vec<&str> = owned.iter().map(String::as_str).collect();
    engine.push(Script::stop_with(&refs, usage(10, owned.len() as u64, 0)));
}
