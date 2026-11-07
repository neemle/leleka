//! Supervisor tests against the mock engine script. Shared fixtures are here; the tests are grouped by topic
//! in the child modules (moved out of worker.rs, STRA-338 S7).

use super::*;
use std::path::Path;

fn fixture_config(mode: &str, timeout_s: u64) -> WorkerConfig {
    let script = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/mock_engine.sh")
        .into_os_string();
    WorkerConfig {
        cuda_memory: None,
        executable: script,
        args: vec![mode.to_owned()],
        startup_timeout: Duration::from_secs(timeout_s),
        generation_timeout: None,
        max_restarts: 0,
        ..Default::default()
    }
}

async fn wait_for(status: &RwLock<WorkerStatus>, wanted: WorkerState) {
    timeout(Duration::from_secs(5), async {
        loop {
            if status.read().await.state == wanted {
                return;
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    })
    .await
    .expect("worker state transition");
}

fn restart_fixture(
    mode: &str,
    label: &str,
    max_restarts: u32,
) -> (WorkerConfig, std::path::PathBuf) {
    let root = std::env::temp_dir().join(format!("strata-restart-{label}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&root);
    std::fs::create_dir(&root).unwrap();
    let mut config = fixture_config(mode, 5);
    config.max_restarts = max_restarts;
    config.args.push(root.display().to_string());
    (config, root)
}

fn command(
    token_ids: Vec<u32>,
    max_new: u32,
) -> (
    GenerationCommand,
    oneshot::Receiver<Result<Vec<Event>, String>>,
) {
    let (sender, receiver) = oneshot::channel();
    (
        GenerationCommand {
            queue: None,
            activity: None,
            request: Generate {
                token_ids,
                max_new,
                ..Default::default()
            },
            result: GenerationResult::Buffered(sender),
        },
        receiver,
    )
}

// ---- load, unload, lazy start, reload gate, reasoning budget, stall watchdog -----------------

fn scratch(name: &str) -> std::path::PathBuf {
    let dir = std::env::temp_dir().join(format!("strata-worker-{}-{name}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn lines_of(path: &Path) -> usize {
    std::fs::read_to_string(path).map_or(0, |text| text.lines().count())
}

struct Supervised {
    status: Arc<RwLock<WorkerStatus>>,
    requests: mpsc::Sender<GenerationCommand>,
    control: mpsc::Sender<Control>,
    stop: watch::Sender<bool>,
    task: tokio::task::JoinHandle<()>,
}

fn supervise(config: WorkerConfig) -> Supervised {
    let status = Arc::new(RwLock::new(WorkerStatus::default()));
    let (stop, stop_rx) = watch::channel(false);
    let (requests, requests_rx) = mpsc::channel(4);
    let (control, control_rx) = mpsc::channel(4);
    let task = tokio::spawn(run_supervised(
        config,
        status.clone(),
        stop_rx,
        requests_rx,
        control_rx,
    ));
    Supervised {
        status,
        requests,
        control,
        stop,
        task,
    }
}

impl Supervised {
    async fn unload(&self, idle_for: Option<Duration>) -> leleka_serving_policy::idle::Outcome {
        let (reply, answer) = oneshot::channel();
        self.control
            .send(Control::Unload { idle_for, reply })
            .await
            .unwrap();
        timeout(Duration::from_secs(10), answer)
            .await
            .unwrap()
            .unwrap()
    }

    async fn load(&self) -> Result<(), LoadError> {
        let (reply, answer) = oneshot::channel();
        self.control.send(Control::Load { reply }).await.unwrap();
        timeout(Duration::from_secs(10), answer)
            .await
            .unwrap()
            .unwrap()
    }

    async fn generate(&self, request: Generate) -> Result<Vec<Event>, String> {
        let (result, received) = oneshot::channel();
        self.requests
            .send(GenerationCommand {
                queue: None,
                activity: None,
                request,
                result: GenerationResult::Buffered(result),
            })
            .await
            .unwrap();
        timeout(Duration::from_secs(10), received)
            .await
            .expect("generation answer")
            .unwrap()
    }

    async fn shutdown(self) {
        self.stop.send(true).unwrap();
        timeout(Duration::from_secs(25), self.task)
            .await
            .unwrap()
            .unwrap();
    }
}

fn lifecycle_request() -> Generate {
    Generate {
        token_ids: vec![1, 2],
        max_new: 2,
        ..Default::default()
    }
}

fn budget_request(max_new: u32) -> Generate {
    Generate {
        token_ids: vec![10, 20],
        max_new,
        sampling: leleka_sampler_ref::RequestSampling {
            temperature: Some(0.7),
            ..Default::default()
        },
        reasoning: Some(crate::wire::ReasoningPlan {
            budget: 3,
            wrap_up: vec![90, 91],
            stop_ids: vec![248046],
            token_bytes: Arc::new(|id| vec![b'a' + (id % 26) as u8]),
        }),
        ..Default::default()
    }
}

mod deadlines;
mod generation;
mod handshake;
mod harness;
mod lifecycle;
mod reasoning;
mod restart;

use harness::{
    Rig, answer_within, assert_one_request_cancelled, assert_worker_is_ready, first_streamed_token, generate_command,
    join_within, marker_config, start_rig, wait_for_file,
};
