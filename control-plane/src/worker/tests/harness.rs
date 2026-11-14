//! The rig the supervisor tests share: a worker task on the mock engine with a request channel, and small waits.

use super::{
    Arc, Duration, Event, Generate, GenerationCommand, GenerationResult, Path, RwLock, WorkerConfig, WorkerState,
    WorkerStatus, command, fixture_config, mpsc, oneshot, run_with_requests, timeout, wait_for, watch,
};

type Buffered = oneshot::Receiver<Result<Vec<Event>, String>>;

/// A supervisor task running `run_with_requests` against the mock engine, already `Ready`.
pub(super) struct Rig {
    pub(super) status: Arc<RwLock<WorkerStatus>>,
    pub(super) stop: watch::Sender<bool>,
    pub(super) commands: mpsc::Sender<GenerationCommand>,
    pub(super) task: tokio::task::JoinHandle<()>,
}

pub(super) async fn start_rig(config: WorkerConfig, capacity: usize) -> Rig {
    let status = Arc::new(RwLock::new(WorkerStatus::default()));
    let (stop, stop_rx) = watch::channel(false);
    let (commands, commands_rx) = mpsc::channel(capacity);
    let task = tokio::spawn(run_with_requests(
        config,
        status.clone(),
        stop_rx,
        commands_rx,
    ));
    wait_for(&status, WorkerState::Ready).await;
    Rig {
        status,
        stop,
        commands,
        task,
    }
}

impl Rig {
    /// Ask the supervisor to stop and wait for its task.
    pub(super) async fn shut_down(self) {
        self.stop.send(true).unwrap();
        join_within(self.task, Duration::from_secs(5)).await;
    }

    pub(super) async fn send(&self, command: GenerationCommand) {
        self.commands.send(command).await.unwrap();
    }

    /// Send one buffered generation and return its events.
    pub(super) async fn buffered_events(&self, token_ids: Vec<u32>, max_new: u32) -> Vec<Event> {
        let (generation, result) = command(token_ids, max_new);
        self.send(generation).await;
        answer_within(result, 5).await.unwrap()
    }
}

pub(super) async fn join_within(task: tokio::task::JoinHandle<()>, limit: Duration) {
    timeout(limit, task).await.unwrap().unwrap();
}

pub(super) async fn answer_within(result: Buffered, secs: u64) -> Result<Vec<Event>, String> {
    timeout(Duration::from_secs(secs), result)
        .await
        .unwrap()
        .unwrap()
}

/// A command without queue ticket or activity guard.
pub(super) fn generate_command(
    token_ids: Vec<u32>,
    max_new: u32,
    result: GenerationResult,
) -> GenerationCommand {
    GenerationCommand {
        queue: None,
        activity: None,
        request: Generate {
            token_ids,
            max_new,
            ..Default::default()
        },
        result,
    }
}

/// Wait up to five seconds for the engine to create `path`.
pub(super) async fn wait_for_file(path: &Path) {
    timeout(Duration::from_secs(5), async {
        while !path.exists() {
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    })
    .await
    .unwrap();
}

/// The mock engine's marker file for one test, plus a config that hands it the path.
pub(super) fn marker_config(mode: &str, marker_name: &str) -> (WorkerConfig, std::path::PathBuf) {
    let marker = std::env::temp_dir().join(format!("{marker_name}-{}", std::process::id()));
    let _ = std::fs::remove_file(&marker);
    let mut config = fixture_config(mode, 5);
    config.args.push(marker.display().to_string());
    (config, marker)
}

/// The next streamed event, which must be the first token of the cancel fixture.
pub(super) async fn first_streamed_token(events: &mut mpsc::Receiver<Result<Event, String>>) {
    let first = timeout(Duration::from_secs(5), events.recv())
        .await
        .unwrap()
        .unwrap()
        .unwrap();
    assert_eq!(first, Event::Token(31));
}

/// One generation was cancelled, none failed, and the worker is idle and `Ready` after the second request.
pub(super) async fn assert_one_request_cancelled(status: &RwLock<WorkerStatus>) {
    let metrics = status.read().await.metrics;
    assert_eq!(
        (metrics.started, metrics.completed, metrics.cancelled),
        (2, 1, 1)
    );
    assert_eq!(metrics.failed_or_interrupted, 0);
    assert!(metrics.active_since.is_none());
}

pub(super) async fn assert_worker_is_ready(status: &RwLock<WorkerStatus>) {
    assert_eq!(status.read().await.state, WorkerState::Ready);
}
