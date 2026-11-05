use std::{ffi::OsString, process::Stdio, sync::Arc, time::Duration};

use serde::Serialize;
use tokio::{
    io::{AsyncBufReadExt, AsyncWriteExt, BufReader},
    process::{Child, ChildStdin, Command},
    sync::{RwLock, mpsc, oneshot, watch},
    time::timeout,
};

use crate::wire::{self, Done, Event, Generate};

const STOP_DRAIN_TIMEOUT: Duration = Duration::from_secs(20);
/// Start of the error a stalled request ends with; the client is told, not just disconnected.
const STALL_PREFIX: &str = "engine made no progress";

pub struct GenerationCommand {
    pub queue: Option<crate::queue::Ticket>,
    pub activity: Option<crate::lifecycle::Guard>,
    pub request: Generate,
    pub result: GenerationResult,
}

pub enum GenerationResult {
    Buffered(oneshot::Sender<Result<Vec<Event>, String>>),
    Streaming(mpsc::Sender<Result<Event, String>>),
    Finished,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum WorkerState {
    Unconfigured,
    Starting,
    Restarting,
    Ready,
    /// The engine process was stopped on request (`/unload`, idle unload) or never started
    /// (`lazy`); the next request or `/load` starts it again.
    Unloaded,
    Stopping,
    Failed,
}

#[derive(Clone, Copy)]
pub struct WorkerStatus {
    pub state: WorkerState,
    pub max_context: Option<usize>,
    /// The last context the engine reported; kept while unloaded (`/props`, `/slots`).
    pub known_max_context: Option<usize>,
    /// When a request last started or finished, or the engine became ready.
    pub last_activity: Option<tokio::time::Instant>,
    pub metrics: crate::metrics::GenerationMetrics,
    /// The most output tokens this engine accepts for one request, when it has its own limit (the
    /// runtime gRPC facade does). A default output budget never exceeds it; an explicit request above
    /// it is refused by the worker, not truncated.
    pub output_cap: Option<u32>,
    /// The engine speaks the text-level contract (a runtime backend): per-request token-level features it cannot carry
    /// (`reasoning_budget_tokens`, `strata_tune`, `experimental_speed_projection`) are refused with a 400 by the HTTP layer.
    pub text_level_engine: bool,
}

/// How to run the command before a reload.
#[derive(Clone, Debug, PartialEq, Eq, serde::Deserialize)]
#[serde(untagged)]
pub enum BeforeLoad {
    /// Run through `sh -c`.
    Shell(String),
    Argv(Vec<String>),
}

pub struct WorkerConfig {
    pub cuda_memory: Option<crate::cuda_memory::Selection>,
    pub executable: OsString,
    pub args: Vec<String>,
    pub startup_timeout: Duration,
    pub generation_timeout: Option<Duration>,
    pub max_restarts: u32,
    /// Start unloaded: the first request (or `POST /load`) starts the engine.
    pub lazy: bool,
    /// No line from the engine for this long during a request ends it (the stall watchdog seen
    /// from outside; see `leleka_serving_policy::watchdog`). `None` = off.
    pub stall_timeout: Option<Duration>,
    /// Run before every reload and restart (not the first start): e.g. unload another server's model.
    pub before_load: Option<BeforeLoad>,
    /// Reload only when this much VRAM is free (MiB); 0 = always.
    pub min_free_vram_mib: u64,
    /// The image encoder: stopped with the engine, started again before it, and never on the GPU at the same
    /// time as a generation.
    pub vision: Option<Arc<crate::vision::Vision>>,
}

/// Why a load did not happen.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum LoadError {
    /// `min_free_vram_mib` is not free: the model stays unloaded until it is.
    GpuBusy(String),
    Failed(String),
}

pub type LoadReply = oneshot::Sender<Result<(), LoadError>>;

/// Administrative commands to the supervisor.
pub enum Control {
    /// `idle_for`: only if no request ran within that long (the idle thread); `None` is `/unload`.
    Unload {
        idle_for: Option<Duration>,
        reply: oneshot::Sender<leleka_serving_policy::idle::Outcome>,
    },
    /// Start the engine now if it is unloaded; answers when it is ready.
    Load { reply: LoadReply },
    /// Change the inference settings of the running engine (a JSON document); the answer is the effective settings, or
    /// the HTTP status and message of the refusal.
    Reconfigure {
        settings: String,
        reply: oneshot::Sender<Result<String, (u16, String)>>,
    },
}

enum Wake {
    Shutdown,
    Load,
    Command(Box<GenerationCommand>),
}

enum SessionExit {
    Stopped,
    StartupFailed,
    RuntimeFailed,
    Unloaded,
}

#[cfg(all(test, unix))]
mod tests {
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

    #[tokio::test]
    async fn execution_deadline_covers_blocked_engine_stdin() {
        let mut config = fixture_config("blocked-input", 5);
        config.generation_timeout = Some(Duration::from_millis(100));
        let status = Arc::new(RwLock::new(WorkerStatus::default()));
        let (_stop, stop_rx) = watch::channel(false);
        let (requests, requests_rx) = mpsc::channel(1);
        let task = tokio::spawn(run_with_requests(
            config,
            status.clone(),
            stop_rx,
            requests_rx,
        ));
        wait_for(&status, WorkerState::Ready).await;
        let (result, received) = oneshot::channel();
        requests
            .send(GenerationCommand {
                queue: None,
                activity: None,
                request: Generate {
                    token_ids: vec![10000; 200000],
                    max_new: 1,
                    ..Default::default()
                },
                result: GenerationResult::Buffered(result),
            })
            .await
            .unwrap();
        let error = timeout(Duration::from_secs(5), received)
            .await
            .unwrap()
            .unwrap()
            .unwrap_err();
        assert_eq!(error, "generation exceeded configured execution deadline");
        timeout(Duration::from_secs(5), task)
            .await
            .unwrap()
            .unwrap();
        assert_eq!(status.read().await.state, WorkerState::Failed);
        assert_eq!(status.read().await.metrics.failed_or_interrupted, 1);
    }

    #[tokio::test]
    async fn execution_deadline_covers_full_stream_channel_and_releases_activity() {
        let mut config = fixture_config("flood", 5);
        config.generation_timeout = Some(Duration::from_millis(100));
        let status = Arc::new(RwLock::new(WorkerStatus::default()));
        let (_stop, stop_rx) = watch::channel(false);
        let (requests, requests_rx) = mpsc::channel(2);
        let task = tokio::spawn(run_with_requests(
            config,
            status.clone(),
            stop_rx,
            requests_rx,
        ));
        wait_for(&status, WorkerState::Ready).await;
        let lifecycle = crate::lifecycle::Lifecycle::default();
        let (events, mut received) = mpsc::channel(1);
        requests
            .send(GenerationCommand {
                queue: None,
                activity: Some(lifecycle.generation()),
                request: Generate {
                    token_ids: vec![10],
                    max_new: 100,
                    ..Default::default()
                },
                result: GenerationResult::Streaming(events),
            })
            .await
            .unwrap();
        // Do not read until the worker exits: channel backpressure must not mask timeout.
        timeout(Duration::from_secs(5), task)
            .await
            .unwrap()
            .unwrap();
        assert_eq!(status.read().await.state, WorkerState::Failed);
        assert_eq!(status.read().await.metrics.failed_or_interrupted, 1);
        assert_eq!(status.read().await.metrics.completed, 0);
        assert_eq!(lifecycle.snapshot().generation_jobs, 0);
        assert!(matches!(received.recv().await, Some(Ok(Event::Token(31)))));
        assert!(received.recv().await.is_none());
    }

    #[tokio::test]
    async fn ready_requires_handshake_and_shutdown_sends_quit() {
        let status = Arc::new(RwLock::new(WorkerStatus::default()));
        let (stop_tx, stop_rx) = watch::channel(false);
        let task = tokio::spawn(run(fixture_config("ready", 5), status.clone(), stop_rx));
        wait_for(&status, WorkerState::Ready).await;
        assert_eq!(status.read().await.max_context, Some(262144));
        stop_tx.send(true).unwrap();
        timeout(Duration::from_secs(5), task)
            .await
            .unwrap()
            .unwrap();
        assert_eq!(status.read().await.state, WorkerState::Stopping);
    }

    #[tokio::test]
    async fn worker_exit_revokes_readiness() {
        let status = Arc::new(RwLock::new(WorkerStatus::default()));
        let (_stop_tx, stop_rx) = watch::channel(false);
        run(fixture_config("crash", 5), status.clone(), stop_rx).await;
        assert_eq!(status.read().await.state, WorkerState::Failed);
        assert_eq!(status.read().await.max_context, None);
    }

    #[tokio::test]
    async fn startup_timeout_never_sets_ready() {
        let status = Arc::new(RwLock::new(WorkerStatus::default()));
        let (_stop_tx, stop_rx) = watch::channel(false);
        run(fixture_config("slow", 1), status.clone(), stop_rx).await;
        assert_eq!(status.read().await.state, WorkerState::Failed);
    }

    #[test]
    fn ready_line_requires_positive_context() {
        assert_eq!(parse_ready("READY 262144 stop"), Some(262144));
        assert_eq!(parse_ready("READY 0 stop"), None);
        assert_eq!(parse_ready("READY nope stop"), None);
    }

    #[tokio::test]
    async fn supervisor_exchanges_one_generation_and_stays_ready() {
        let status = Arc::new(RwLock::new(WorkerStatus::default()));
        let (stop_tx, stop_rx) = watch::channel(false);
        let (commands_tx, commands_rx) = mpsc::channel(1);
        let task = tokio::spawn(run_with_requests(
            fixture_config("exchange", 5),
            status.clone(),
            stop_rx,
            commands_rx,
        ));
        wait_for(&status, WorkerState::Ready).await;
        let (result_tx, result_rx) = oneshot::channel();
        commands_tx
            .send(GenerationCommand {
                queue: None,
                activity: None,
                request: Generate {
                    token_ids: vec![10, 20],
                    max_new: 3,
                    sampling: leleka_sampler_ref::RequestSampling {
                        temperature: Some(0.5),
                        top_p: Some(0.9),
                        ..Default::default()
                    },
                    ..Default::default()
                },
                result: GenerationResult::Buffered(result_tx),
            })
            .await
            .unwrap();
        let events = timeout(Duration::from_secs(5), result_rx)
            .await
            .unwrap()
            .unwrap()
            .unwrap();
        assert_eq!(events.len(), 4);
        assert_eq!(events[1], Event::Token(31));
        assert_eq!(events[2], Event::Token(32));
        assert!(matches!(events[3], Event::Done(_)));
        let metrics = status.read().await.metrics;
        assert_eq!(metrics.started, 1);
        assert_eq!(metrics.completed, 1);
        assert_eq!(metrics.done_generated_tokens, 2);
        assert_eq!(metrics.done_prompt_tokens, 2);
        assert_eq!(
            metrics.last_done.unwrap().decode_tokens_per_second,
            Some(1000.0)
        );
        assert!(metrics.active_since.is_none());
        assert_eq!(status.read().await.state, WorkerState::Ready);
        let (result_tx, result_rx) = oneshot::channel();
        commands_tx
            .send(GenerationCommand {
                queue: None,
                activity: None,
                request: Generate {
                    token_ids: vec![10, 20],
                    max_new: 300_000,
                    ..Default::default()
                },
                result: GenerationResult::Buffered(result_tx),
            })
            .await
            .unwrap();
        assert!(
            result_rx
                .await
                .unwrap()
                .unwrap_err()
                .contains("exceed context")
        );
        assert_eq!(status.read().await.metrics.started, 1);
        let (invalid, result) = command(vec![99], 1);
        commands_tx.send(invalid).await.unwrap();
        assert_eq!(result.await.unwrap().unwrap_err(), "unexpected request");
        let metrics = status.read().await.metrics;
        assert_eq!(
            (
                metrics.started,
                metrics.completed,
                metrics.failed_or_interrupted
            ),
            (2, 1, 1)
        );
        assert!(metrics.active_since.is_none());
        assert_eq!(status.read().await.state, WorkerState::Ready);
        stop_tx.send(true).unwrap();
        timeout(Duration::from_secs(5), task)
            .await
            .unwrap()
            .unwrap();
    }

    #[tokio::test]
    async fn dropped_generation_receiver_sends_stop_and_preserves_worker() {
        let marker =
            std::env::temp_dir().join(format!("strata-cancel-drop-{}", std::process::id()));
        let _ = std::fs::remove_file(&marker);
        let mut config = fixture_config("cancel", 5);
        config.args.push(marker.display().to_string());
        let status = Arc::new(RwLock::new(WorkerStatus::default()));
        let (stop_tx, stop_rx) = watch::channel(false);
        let (commands_tx, commands_rx) = mpsc::channel(1);
        let task = tokio::spawn(run_with_requests(
            config,
            status.clone(),
            stop_rx,
            commands_rx,
        ));
        wait_for(&status, WorkerState::Ready).await;
        let (result_tx, result_rx) = oneshot::channel();
        commands_tx
            .send(GenerationCommand {
                queue: None,
                activity: None,
                request: Generate {
                    token_ids: vec![10, 20],
                    max_new: 3,
                    ..Default::default()
                },
                result: GenerationResult::Buffered(result_tx),
            })
            .await
            .unwrap();
        timeout(Duration::from_secs(5), async {
            while !marker.exists() {
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
        })
        .await
        .unwrap();
        assert!(status.read().await.metrics.active_since.is_some());
        drop(result_rx);
        let (result_tx, result_rx) = oneshot::channel();
        commands_tx
            .send(GenerationCommand {
                queue: None,
                activity: None,
                request: Generate {
                    token_ids: vec![99],
                    max_new: 1,
                    ..Default::default()
                },
                result: GenerationResult::Buffered(result_tx),
            })
            .await
            .unwrap();
        let events = timeout(Duration::from_secs(5), result_rx)
            .await
            .unwrap()
            .unwrap()
            .unwrap();
        assert_eq!(events[0], Event::Token(42));
        let metrics = status.read().await.metrics;
        assert_eq!(
            (metrics.started, metrics.completed, metrics.cancelled),
            (2, 1, 1)
        );
        assert_eq!(metrics.failed_or_interrupted, 0);
        assert!(metrics.active_since.is_none());
        assert_eq!(status.read().await.state, WorkerState::Ready);
        stop_tx.send(true).unwrap();
        timeout(Duration::from_secs(5), task)
            .await
            .unwrap()
            .unwrap();
        std::fs::remove_file(marker).unwrap();
    }

    #[tokio::test]
    async fn dropped_stream_receiver_stops_generation_and_preserves_worker() {
        let marker =
            std::env::temp_dir().join(format!("strata-stream-cancel-{}", std::process::id()));
        let mut config = fixture_config("cancel", 5);
        config.args.push(marker.display().to_string());
        let status = Arc::new(RwLock::new(WorkerStatus::default()));
        let (stop_tx, stop_rx) = watch::channel(false);
        let (commands_tx, commands_rx) = mpsc::channel(1);
        let task = tokio::spawn(run_with_requests(
            config,
            status.clone(),
            stop_rx,
            commands_rx,
        ));
        wait_for(&status, WorkerState::Ready).await;
        let (events_tx, mut events_rx) = mpsc::channel(2);
        commands_tx
            .send(GenerationCommand {
                queue: None,
                activity: None,
                request: Generate {
                    token_ids: vec![10, 20],
                    max_new: 3,
                    ..Default::default()
                },
                result: GenerationResult::Streaming(events_tx),
            })
            .await
            .unwrap();
        assert_eq!(
            timeout(Duration::from_secs(5), events_rx.recv())
                .await
                .unwrap()
                .unwrap()
                .unwrap(),
            Event::Token(31)
        );
        drop(events_rx);
        let (result_tx, result_rx) = oneshot::channel();
        commands_tx
            .send(GenerationCommand {
                queue: None,
                activity: None,
                request: Generate {
                    token_ids: vec![99],
                    max_new: 1,
                    ..Default::default()
                },
                result: GenerationResult::Buffered(result_tx),
            })
            .await
            .unwrap();
        let next = timeout(Duration::from_secs(5), result_rx)
            .await
            .unwrap()
            .unwrap()
            .unwrap();
        assert_eq!(next[0], Event::Token(42));
        let metrics = status.read().await.metrics;
        assert_eq!(
            (metrics.started, metrics.completed, metrics.cancelled),
            (2, 1, 1)
        );
        assert_eq!(metrics.failed_or_interrupted, 0);
        assert!(metrics.active_since.is_none());
        assert_eq!(status.read().await.state, WorkerState::Ready);
        stop_tx.send(true).unwrap();
        timeout(Duration::from_secs(5), task)
            .await
            .unwrap()
            .unwrap();
        std::fs::remove_file(marker).unwrap();
    }

    #[tokio::test]
    async fn shutdown_interrupts_active_generation() {
        let marker =
            std::env::temp_dir().join(format!("strata-cancel-shutdown-{}", std::process::id()));
        let _ = std::fs::remove_file(&marker);
        let mut config = fixture_config("cancel", 5);
        config.args.push(marker.display().to_string());
        let status = Arc::new(RwLock::new(WorkerStatus::default()));
        let (stop_tx, stop_rx) = watch::channel(false);
        let (commands_tx, commands_rx) = mpsc::channel(1);
        let task = tokio::spawn(run_with_requests(
            config,
            status.clone(),
            stop_rx,
            commands_rx,
        ));
        wait_for(&status, WorkerState::Ready).await;
        let (result_tx, result_rx) = oneshot::channel();
        commands_tx
            .send(GenerationCommand {
                queue: None,
                activity: None,
                request: Generate {
                    token_ids: vec![10, 20],
                    max_new: 3,
                    ..Default::default()
                },
                result: GenerationResult::Buffered(result_tx),
            })
            .await
            .unwrap();
        timeout(Duration::from_secs(5), async {
            while !marker.exists() {
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
        })
        .await
        .unwrap();
        stop_tx.send(true).unwrap();
        timeout(Duration::from_secs(5), task)
            .await
            .unwrap()
            .unwrap();
        assert_eq!(status.read().await.state, WorkerState::Stopping);
        assert!(result_rx.await.is_err());
        let metrics = status.read().await.metrics;
        assert_eq!(metrics.failed_or_interrupted, 1);
        assert!(metrics.active_since.is_none());
        std::fs::remove_file(marker).unwrap();
    }

    #[tokio::test]
    async fn uncooperative_stop_revokes_readiness_and_releases_queued_request() {
        let marker =
            std::env::temp_dir().join(format!("strata-stalled-cancel-{}", std::process::id()));
        let _ = std::fs::remove_file(&marker);
        let mut config = fixture_config("cancel-stall", 5);
        config.args.push(marker.display().to_string());
        let status = Arc::new(RwLock::new(WorkerStatus::default()));
        let (stop_tx, stop_rx) = watch::channel(false);
        let (commands_tx, commands_rx) = mpsc::channel(1);
        let task = tokio::spawn(run_with_requests(
            config,
            status.clone(),
            stop_rx,
            commands_rx,
        ));
        wait_for(&status, WorkerState::Ready).await;
        let (events_tx, mut events_rx) = mpsc::channel(1);
        commands_tx
            .send(GenerationCommand {
                queue: None,
                activity: None,
                request: Generate {
                    token_ids: vec![10, 20],
                    max_new: 3,
                    ..Default::default()
                },
                result: GenerationResult::Streaming(events_tx),
            })
            .await
            .unwrap();
        assert_eq!(
            timeout(Duration::from_secs(5), events_rx.recv())
                .await
                .unwrap()
                .unwrap()
                .unwrap(),
            Event::Token(31)
        );
        let cancel_at = tokio::time::Instant::now();
        drop(events_rx);
        timeout(Duration::from_secs(5), async {
            while !marker.exists() {
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
        })
        .await
        .unwrap();
        let (result_tx, result_rx) = oneshot::channel();
        commands_tx
            .send(GenerationCommand {
                queue: None,
                activity: None,
                request: Generate {
                    token_ids: vec![99],
                    max_new: 1,
                    ..Default::default()
                },
                result: GenerationResult::Buffered(result_tx),
            })
            .await
            .unwrap();
        timeout(STOP_DRAIN_TIMEOUT + Duration::from_secs(5), task)
            .await
            .unwrap()
            .unwrap();
        assert!(cancel_at.elapsed() >= STOP_DRAIN_TIMEOUT);
        assert_eq!(status.read().await.state, WorkerState::Failed);
        assert_eq!(status.read().await.max_context, None);
        assert!(
            result_rx.await.is_err(),
            "must not reuse the unaligned worker"
        );
        assert!(commands_tx.is_closed());
        drop(stop_tx);
        std::fs::remove_file(marker).unwrap();
    }

    fn restart_fixture(
        mode: &str,
        label: &str,
        max_restarts: u32,
    ) -> (WorkerConfig, std::path::PathBuf) {
        let root =
            std::env::temp_dir().join(format!("strata-restart-{label}-{}", std::process::id()));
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

    #[tokio::test]
    async fn crash_restarts_worker_without_replaying_active_or_queued_requests() {
        let (config, root) = restart_fixture("restart-once", "once", 1);
        let status = Arc::new(RwLock::new(WorkerStatus::default()));
        let (stop_tx, stop_rx) = watch::channel(false);
        let (commands_tx, commands_rx) = mpsc::channel(1);
        let task = tokio::spawn(run_with_requests(
            config,
            status.clone(),
            stop_rx,
            commands_rx,
        ));
        wait_for(&status, WorkerState::Ready).await;
        let (first, failed) = command(vec![10, 20], 3);
        commands_tx.send(first).await.unwrap();
        timeout(Duration::from_secs(5), async {
            while !root.join("active").exists() {
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
        })
        .await
        .unwrap();
        let (queued, rejected) = command(vec![99], 1);
        commands_tx.send(queued).await.unwrap();
        std::fs::write(root.join("release"), "").unwrap();
        assert!(
            timeout(Duration::from_secs(5), failed)
                .await
                .unwrap()
                .is_err()
        );
        assert!(
            timeout(Duration::from_secs(5), rejected)
                .await
                .unwrap()
                .unwrap()
                .unwrap_err()
                .contains("not replayed")
        );
        wait_for(&status, WorkerState::Restarting).await;
        let (during_backoff, rejected) = command(vec![99], 1);
        commands_tx.send(during_backoff).await.unwrap();
        assert!(
            timeout(Duration::from_secs(1), rejected)
                .await
                .unwrap()
                .unwrap()
                .unwrap_err()
                .contains("restarting")
        );
        wait_for(&status, WorkerState::Starting).await;
        assert_eq!(status.read().await.max_context, None);
        let (during_startup, rejected) = command(vec![99], 1);
        commands_tx.send(during_startup).await.unwrap();
        assert!(
            timeout(Duration::from_secs(1), rejected)
                .await
                .unwrap()
                .unwrap()
                .unwrap_err()
                .contains("starting")
        );
        wait_for(&status, WorkerState::Ready).await;
        let (fresh, result) = command(vec![99], 1);
        commands_tx.send(fresh).await.unwrap();
        let events = timeout(Duration::from_secs(5), result)
            .await
            .unwrap()
            .unwrap()
            .unwrap();
        assert_eq!(events[0], Event::Token(42));
        let metrics = status.read().await.metrics;
        assert_eq!(
            (
                metrics.started,
                metrics.completed,
                metrics.failed_or_interrupted
            ),
            (2, 1, 1)
        );
        assert_eq!(metrics.cancelled, 0);
        assert!(metrics.active_since.is_none());
        assert_eq!(
            std::fs::read_to_string(root.join("boots"))
                .unwrap()
                .lines()
                .count(),
            2
        );
        assert_eq!(
            std::fs::read_to_string(root.join("requests")).unwrap(),
            "GEN 3 10,20\nGEN 1 99\n"
        );
        stop_tx.send(true).unwrap();
        timeout(Duration::from_secs(5), task)
            .await
            .unwrap()
            .unwrap();
        std::fs::remove_dir_all(root).unwrap();
    }

    #[tokio::test]
    async fn cancelled_command_keeps_drain_guard_until_stop_terminal() {
        let (config, root) = restart_fixture("cancel-drain", "drain", 0);
        let lifecycle = crate::lifecycle::Lifecycle::default();
        let status = Arc::new(RwLock::new(WorkerStatus::default()));
        let (stop_tx, stop_rx) = watch::channel(false);
        let (commands_tx, commands_rx) = mpsc::channel(1);
        let task = tokio::spawn(run_with_requests(
            config,
            status.clone(),
            stop_rx,
            commands_rx,
        ));
        wait_for(&status, WorkerState::Ready).await;
        let (events_tx, mut events_rx) = mpsc::channel(2);
        commands_tx
            .send(GenerationCommand {
                queue: None,
                activity: Some(lifecycle.generation()),
                request: Generate {
                    token_ids: vec![10, 20],
                    max_new: 3,
                    ..Default::default()
                },
                result: GenerationResult::Streaming(events_tx),
            })
            .await
            .unwrap();
        assert_eq!(events_rx.recv().await.unwrap().unwrap(), Event::Token(31));
        lifecycle.set_draining(true);
        drop(events_rx);
        timeout(Duration::from_secs(5), async {
            while !root.join("stopped").exists() {
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
        })
        .await
        .unwrap();
        assert_eq!(lifecycle.snapshot().generation_jobs, 1);
        assert!(status.read().await.metrics.active_since.is_some());
        std::fs::write(root.join("release"), "").unwrap();
        timeout(Duration::from_secs(5), async {
            while lifecycle.snapshot().generation_jobs != 0 {
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
        })
        .await
        .unwrap();
        assert_eq!(status.read().await.metrics.cancelled, 1);
        stop_tx.send(true).unwrap();
        timeout(Duration::from_secs(5), task)
            .await
            .unwrap()
            .unwrap();
        std::fs::remove_dir_all(root).unwrap();
    }

    #[tokio::test]
    async fn repeated_crashes_exhaust_lifetime_restart_budget() {
        let (config, root) = restart_fixture("restart-loop", "loop", 2);
        let status = Arc::new(RwLock::new(WorkerStatus::default()));
        let (_stop_tx, stop_rx) = watch::channel(false);
        timeout(
            Duration::from_secs(10),
            run(config, status.clone(), stop_rx),
        )
        .await
        .unwrap();
        assert_eq!(status.read().await.state, WorkerState::Failed);
        assert_eq!(status.read().await.max_context, None);
        assert_eq!(
            std::fs::read_to_string(root.join("boots"))
                .unwrap()
                .lines()
                .count(),
            3
        );
        std::fs::remove_dir_all(root).unwrap();
    }

    #[tokio::test]
    async fn shutdown_during_backoff_prevents_respawn() {
        let (config, root) = restart_fixture("restart-loop", "shutdown", 3);
        let status = Arc::new(RwLock::new(WorkerStatus::default()));
        let (stop_tx, stop_rx) = watch::channel(false);
        let task = tokio::spawn(run(config, status.clone(), stop_rx));
        wait_for(&status, WorkerState::Restarting).await;
        stop_tx.send(true).unwrap();
        timeout(Duration::from_secs(1), task)
            .await
            .unwrap()
            .unwrap();
        assert_eq!(status.read().await.state, WorkerState::Stopping);
        assert_eq!(
            std::fs::read_to_string(root.join("boots"))
                .unwrap()
                .lines()
                .count(),
            1
        );
        std::fs::remove_dir_all(root).unwrap();
    }

    #[tokio::test]
    async fn startup_failure_is_not_restarted() {
        let (config, root) = restart_fixture("restart-bad", "startup", 3);
        let status = Arc::new(RwLock::new(WorkerStatus::default()));
        let (_stop_tx, stop_rx) = watch::channel(false);
        timeout(Duration::from_secs(5), run(config, status.clone(), stop_rx))
            .await
            .unwrap();
        assert_eq!(status.read().await.state, WorkerState::Failed);
        assert_eq!(
            std::fs::read_to_string(root.join("boots"))
                .unwrap()
                .lines()
                .count(),
            1
        );
        std::fs::remove_dir_all(root).unwrap();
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

    #[tokio::test]
    async fn unload_stops_the_engine_and_the_next_command_loads_it_again() {
        use leleka_serving_policy::idle::Outcome;
        let dir = scratch("unload");
        let mut config = fixture_config("lifecycle", 5);
        config.args.push(dir.to_string_lossy().into_owned());
        let worker = supervise(config);
        wait_for(&worker.status, WorkerState::Ready).await;
        assert_eq!(worker.status.read().await.known_max_context, Some(4096));
        assert_eq!(worker.unload(None).await, Outcome::Unloaded);
        wait_for(&worker.status, WorkerState::Unloaded).await;
        {
            let status = worker.status.read().await;
            assert_eq!(status.max_context, None);
            assert_eq!(
                status.known_max_context,
                Some(4096),
                "the last context survives an unload"
            );
        }
        assert_eq!(
            lines_of(&dir.join("quits")),
            1,
            "the engine is asked to QUIT, not killed"
        );
        assert_eq!(worker.unload(None).await, Outcome::NotLoaded);
        // A command that arrives while unloaded starts the engine and is served.
        let events = worker.generate(lifecycle_request()).await.unwrap();
        assert_eq!(events[..2], [Event::Token(31), Event::Token(32)]);
        assert_eq!(worker.status.read().await.state, WorkerState::Ready);
        assert_eq!(lines_of(&dir.join("boots")), 2);
        worker.shutdown().await;
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[tokio::test]
    async fn lazy_start_waits_for_load_and_load_is_idempotent() {
        let dir = scratch("lazy");
        let mut config = fixture_config("lifecycle", 5);
        config.args.push(dir.to_string_lossy().into_owned());
        config.lazy = true;
        let worker = supervise(config);
        wait_for(&worker.status, WorkerState::Unloaded).await;
        tokio::time::sleep(Duration::from_millis(200)).await;
        assert_eq!(
            lines_of(&dir.join("boots")),
            0,
            "no process before the first load"
        );
        worker.load().await.unwrap();
        assert_eq!(worker.status.read().await.state, WorkerState::Ready);
        worker.load().await.unwrap();
        assert_eq!(lines_of(&dir.join("boots")), 1);
        worker.shutdown().await;
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[tokio::test]
    async fn idle_unload_waits_for_the_idle_period_and_for_queued_work() {
        use leleka_serving_policy::idle::Outcome;
        let dir = scratch("idle");
        let mut config = fixture_config("lifecycle", 5);
        config.args.push(dir.to_string_lossy().into_owned());
        let worker = supervise(config);
        wait_for(&worker.status, WorkerState::Ready).await;
        assert_eq!(
            worker.unload(Some(Duration::from_secs(3600))).await,
            Outcome::Busy
        );
        assert_eq!(worker.status.read().await.state, WorkerState::Ready);
        tokio::time::sleep(Duration::from_millis(1100)).await;
        assert_eq!(
            worker.unload(Some(Duration::from_secs(1))).await,
            Outcome::Unloaded
        );
        wait_for(&worker.status, WorkerState::Unloaded).await;
        worker.shutdown().await;
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[tokio::test]
    async fn the_before_load_command_runs_on_reload_but_not_on_the_first_start() {
        let dir = scratch("gate");
        let marker = dir.join("before");
        let mut config = fixture_config("lifecycle", 5);
        config.args.push(dir.to_string_lossy().into_owned());
        config.before_load = Some(BeforeLoad::Shell(format!(
            "echo hook >> {}",
            marker.display()
        )));
        let worker = supervise(config);
        wait_for(&worker.status, WorkerState::Ready).await;
        assert_eq!(lines_of(&marker), 0);
        worker.unload(None).await;
        worker.load().await.unwrap();
        assert_eq!(lines_of(&marker), 1);
        worker.unload(None).await;
        worker.load().await.unwrap();
        assert_eq!(lines_of(&marker), 2);
        worker.shutdown().await;
        std::fs::remove_dir_all(dir).unwrap();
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

    #[tokio::test]
    async fn reasoning_budget_wraps_up_and_continues_from_the_prefix() {
        let dir = scratch("budget");
        let mut config = fixture_config("budget", 5);
        config.args.push(dir.to_string_lossy().into_owned());
        let worker = supervise(config);
        wait_for(&worker.status, WorkerState::Ready).await;
        let events = worker.generate(budget_request(40)).await.unwrap();
        let tokens: Vec<u32> = events
            .iter()
            .filter_map(|e| match e {
                Event::Token(id) => Some(*id),
                _ => None,
            })
            .collect();
        // Tokens 34 and 35 came after the budget point and are discarded; the wrap-up text is
        // delivered as generated tokens, then the continuation.
        assert_eq!(tokens, vec![31, 32, 33, 90, 91, 40, 41]);
        let progress: Vec<_> = events
            .iter()
            .filter(|e| matches!(e, Event::PromptProgress { .. }))
            .collect();
        assert_eq!(
            progress.len(),
            1,
            "only the first pass reports prompt progress"
        );
        let Some(Event::Done(done)) = events.last() else {
            panic!("expected DONE")
        };
        assert_eq!(done.generated, 7);
        assert_eq!(
            done.prompt_tokens, 2,
            "the caller's prompt, not the re-read prefix"
        );
        assert_eq!(done.reused, Some(0));
        assert_eq!(done.finish, wire::Finish::Stop);
        assert_eq!((done.prompt_ms, done.decode_ms), (4.0, 6.0));
        assert_eq!((done.expert_hits, done.expert_lookups), (Some(5), Some(10)));
        assert_eq!(
            std::fs::read_to_string(dir.join("requests"))
                .unwrap()
                .lines()
                .count(),
            2
        );
        let metrics = worker.status.read().await.metrics;
        assert_eq!((metrics.started, metrics.completed), (1, 1));
        assert_eq!(metrics.done_generated_tokens, 7);
        worker.shutdown().await;
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[tokio::test]
    async fn reasoning_budget_without_room_to_answer_ends_as_length() {
        let dir = scratch("budget-length");
        let mut config = fixture_config("budget", 5);
        config.args.push(dir.to_string_lossy().into_owned());
        let worker = supervise(config);
        wait_for(&worker.status, WorkerState::Ready).await;
        let events = worker.generate(budget_request(5)).await.unwrap();
        let tokens: Vec<u32> = events
            .iter()
            .filter_map(|e| match e {
                Event::Token(id) => Some(*id),
                _ => None,
            })
            .collect();
        assert_eq!(
            tokens,
            vec![31, 32, 33],
            "no wrap-up fits: nothing is appended"
        );
        let Some(Event::Done(done)) = events.last() else {
            panic!("expected DONE")
        };
        assert_eq!((done.generated, done.finish), (3, wire::Finish::Length));
        assert_eq!(
            std::fs::read_to_string(dir.join("requests"))
                .unwrap()
                .lines()
                .count(),
            1
        );
        worker.shutdown().await;
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[tokio::test]
    async fn the_stall_watchdog_ends_a_request_that_makes_no_progress() {
        let mut config = fixture_config("stall", 5);
        config.stall_timeout = Some(Duration::from_secs(1));
        let worker = supervise(config);
        wait_for(&worker.status, WorkerState::Ready).await;
        let started = std::time::Instant::now();
        let error = worker
            .generate(Generate {
                token_ids: vec![1],
                max_new: 1,
                ..Default::default()
            })
            .await;
        assert!(started.elapsed() < Duration::from_secs(8));
        let message = error.unwrap_err();
        assert!(
            message.starts_with("engine made no progress for"),
            "{message}"
        );
        // The engine is ended and marked failed (no restarts are configured here).
        wait_for(&worker.status, WorkerState::Failed).await;
        let _ = worker.stop.send(true);
        let _ = timeout(Duration::from_secs(25), worker.task).await;
    }
}

mod impl_generationresult;
#[allow(unused_imports)]
pub use impl_generationresult::*;
mod run_supervised;
#[allow(unused_imports)]
pub use run_supervised::*;
mod run_session;
#[allow(unused_imports)]
pub use run_session::*;
mod combine_done;
#[allow(unused_imports)]
pub use combine_done::*;
mod finish;
#[allow(unused_imports)]
pub use finish::*;
