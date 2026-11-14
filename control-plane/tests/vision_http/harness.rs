//! The fake encoder, the harness stack and the picture builders of the vision tests.

use crate::common::{scratch, tokenizer};
use serde_json::{Value, json};
use std::fs;
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;
use leleka_control_plane::app::{AppState, EngineLink, ModelView, router};
use leleka_control_plane::tokenizer::Tokenizer;
use leleka_control_plane::vision::{Vision, VisionConfig};
use leleka_control_plane::worker::{
    Control, GenerationCommand, WorkerConfig, WorkerState, WorkerStatus, run_supervised,
};
use tokio::sync::{RwLock, mpsc, watch};

pub(super) fn png(tag: u8) -> Vec<u8> {
    let mut data = b"\x89PNG\r\n\x1a\n".to_vec();
    data.push(tag);
    data
}

pub(super) fn base64(bytes: &[u8]) -> String {
    const ALPHABET: &[u8] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::new();
    for chunk in bytes.chunks(3) {
        let n = chunk
            .iter()
            .enumerate()
            .fold(0u32, |n, (i, b)| n | (u32::from(*b) << (16 - 8 * i)));
        for i in 0..4 {
            out.push(if i <= chunk.len() {
                ALPHABET[((n >> (18 - 6 * i)) & 63) as usize] as char
            } else {
                '='
            });
        }
    }
    out
}

pub(super) fn data_url(tag: u8) -> String {
    format!("data:image/png;base64,{}", base64(&png(tag)))
}

pub(super) fn fake_encoder(dir: &Path, mode: &str) -> VisionConfig {
    let fixtures = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures");
    let wrapper = dir.join("strata-vision.sh");
    fs::write(
        &wrapper,
        format!(
            "#!/bin/sh\nexec '{}' {mode} '{}' \"$@\"\n",
            fixtures.join("fake_vision.sh").display(),
            dir.display()
        ),
    )
    .unwrap();
    fs::set_permissions(&wrapper, fs::Permissions::from_mode(0o755)).unwrap();
    serde_json::from_value(
        json!({"exe": wrapper, "mmproj": "/m/mmproj.gguf", "model": "/m/model.gguf"}),
    )
    .unwrap()
}

pub(super) struct Harness {
    pub(super) base: String,
    pub(super) dir: PathBuf,
    pub(super) vision: Option<Arc<Vision>>, // concrete; the state holds it as a port
    pub(super) stop: watch::Sender<bool>,
    pub(super) worker: tokio::task::JoinHandle<()>,
    pub(super) server: tokio::task::JoinHandle<()>,
    pub(super) client: reqwest::Client,
}

fn worker_config(dir: &Path, vision: Option<Arc<Vision>>) -> WorkerConfig {
    let engine = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/mock_engine.sh");
    WorkerConfig {
        executable: engine.into_os_string(),
        args: vec![
            "images".into(),
            dir.to_string_lossy().into_owned(),
            "x".into(),
        ],
        startup_timeout: Duration::from_secs(10),
        vision,
        ..Default::default()
    }
}

type SpawnedWorker = (
    watch::Sender<bool>,
    mpsc::Sender<GenerationCommand>,
    mpsc::Sender<Control>,
    tokio::task::JoinHandle<()>,
);

/// Runs the supervised worker; returns its stop switch, its two channels and the task.
fn spawn_worker(config: WorkerConfig, status: Arc<RwLock<WorkerStatus>>) -> SpawnedWorker {
    let (stop, stop_rx) = watch::channel(false);
    let (requests, requests_rx) = mpsc::channel(4);
    let (control, control_rx) = mpsc::channel(4);
    let worker = tokio::spawn(run_supervised(
        config,
        status,
        stop_rx,
        requests_rx,
        control_rx,
    ));
    (stop, requests, control, worker)
}

fn app_state(
    status: Arc<RwLock<WorkerStatus>>,
    requests: mpsc::Sender<GenerationCommand>,
    control: mpsc::Sender<Control>,
    (tokenizer, vision): (Arc<Tokenizer>, Option<Arc<Vision>>),
) -> AppState {
    AppState {
        engine: EngineLink {
            worker: status,
            client: Some(leleka_control_plane::adapters::ChannelEngine::shared(requests)),
            control: Some(control),
            ..Default::default()
        },
        model: ModelView {
            name: Some("strata-test".into()),
            tokenizer: Some(Arc::new(leleka_control_plane::codec::qwen_codec_shared(
                tokenizer,
            ))),
            vision: vision.map(|v| v as _),
            ..Default::default()
        },
        ..Default::default()
    }
}

/// Serves `state` on a loopback port and waits for the worker to be ready; returns the base URL and the server task.
async fn serve_ready(state: AppState) -> (String, tokio::task::JoinHandle<()>) {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let base = format!("http://{}", listener.local_addr().unwrap());
    let app = router(state.clone());
    let server = tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });
    tokio::time::timeout(Duration::from_secs(10), async {
        while state.engine.worker.read().await.state != WorkerState::Ready {
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    })
    .await
    .expect("worker ready");
    (base, server)
}

impl Harness {
    pub(super) async fn start(name: &str, encoder: Option<&str>) -> Self {
        let dir = scratch(name);
        let tokenizer = tokenizer(&dir);
        let vision = match encoder {
            Some(mode) => Some(Vision::start(fake_encoder(&dir, mode)).await.unwrap()),
            None => None,
        };
        let config = worker_config(&dir, vision.clone());
        let status = Arc::new(RwLock::new(WorkerStatus::default()));
        let (stop, requests, control, worker) = spawn_worker(config, status.clone());
        let state = app_state(status, requests, control, (tokenizer, vision.clone()));
        let (base, server) = serve_ready(state).await;
        Self {
            base,
            dir,
            vision,
            stop,
            worker,
            server,
            client: reqwest::Client::new(),
        }
    }

    pub(super) async fn post(&self, path: &str, body: Value) -> (u16, Value) {
        let response = self
            .client
            .post(format!("{}{path}", self.base))
            .header("content-type", "application/json")
            .header("anthropic-version", "2023-06-01")
            .body(body.to_string())
            .send()
            .await
            .unwrap();
        let status = response.status().as_u16();
        (
            status,
            serde_json::from_str(&response.text().await.unwrap()).unwrap_or(Value::Null),
        )
    }

    pub(super) async fn get(&self, path: &str) -> Value {
        serde_json::from_str(
            &self
                .client
                .get(format!("{}{path}", self.base))
                .send()
                .await
                .unwrap()
                .text()
                .await
                .unwrap(),
        )
        .unwrap()
    }

    pub(super) fn lines(&self, file: &str) -> Vec<String> {
        fs::read_to_string(self.dir.join(file))
            .unwrap_or_default()
            .lines()
            .map(str::to_owned)
            .collect()
    }

    /// The engine lines of this run: what the mock logged for each GEN / GENI.
    pub(super) fn engine_lines(&self) -> Vec<String> {
        self.lines("requests")
    }

    pub(super) async fn finish(self) {
        self.server.abort();
        self.stop.send(true).unwrap();
        let _ = tokio::time::timeout(Duration::from_secs(25), self.worker).await;
        if let Some(vision) = &self.vision {
            vision.close().await;
        }
        let _ = fs::remove_dir_all(self.dir);
    }
}

/// `(max_new, embeddings path, ids)` of a `GENI` line.
pub(super) fn geni_line(line: &str) -> (u32, String, Vec<u32>) {
    let fields: Vec<&str> = line.split(' ').collect();
    assert_eq!(fields[0], "GENI", "{line}");
    let ids = fields
        .last()
        .unwrap()
        .split(',')
        .map(|n| n.parse().unwrap())
        .collect();
    (
        fields[1].parse().unwrap(),
        fields[fields.len() - 2].to_owned(),
        ids,
    )
}
