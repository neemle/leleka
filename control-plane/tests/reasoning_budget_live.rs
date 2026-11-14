//! The reasoning-budget wrap-up on the LIVE worker path against the Python server's `Service.run` (#123).
//!
//! `tests/fixtures/offline/reasoning_budget_oracle.json` holds 400 generations of the unmodified `Service.run` over
//! a scripted engine. Here the same scripts are played by a scripted engine process (`fixtures/scripted_engine.rs`,
//! compiled with `rustc` at test time) behind the real worker supervisor, with the `ReasoningPlan` the Responses
//! path builds, and compared on what the Python run recorded: every request the engine received (prompt tail and
//! `max_new`), the finish reason, the completion tokens and the text the client was sent.
//!
//! Not replayed here: the 34 cases that cancel before the first token (the live path cancels by dropping the
//! client, which `worker::tests` and `scripts/smoke-worker-cancel.py` cover) and the cases with an empty prompt
//! (the engine protocol refuses `GEN` without prompt tokens). The pure port in `reasoning_budget.rs` replays all
//! 400 (`reasoning_budget_oracle.rs`).

use std::{
    collections::HashSet,
    path::{Path, PathBuf},
    process::Command,
    sync::{Arc, OnceLock},
    time::Duration,
};

mod common;

use serde::Deserialize;
use serde_json::Value;
use leleka_control_plane::{
    reasoning_budget::{Utf8Stream, reasoning_budget},
    wire::{Event, Finish, Generate, ReasoningPlan},
    worker::{
        GenerationCommand, GenerationResult, WorkerConfig, WorkerState, WorkerStatus,
        run_with_requests,
    },
};
use tokio::sync::{RwLock, mpsc, oneshot, watch};

#[derive(Deserialize)]
struct Expect {
    calls: Vec<(Vec<u32>, usize)>,
    finish: String,
    completion_tokens: usize,
    text: String,
}

#[derive(Deserialize)]
struct RunCase {
    prompt: Vec<u32>,
    thinking: bool,
    sampling: Value,
    default: Value,
    max_new: usize,
    cancel: bool,
    streams: Vec<Vec<u32>>,
    expect: Expect,
}

#[derive(Deserialize)]
struct Golden {
    vocab: Vec<String>,
    wrap_up_ids: Vec<u32>,
    stop_ids: Vec<u32>,
    run: Vec<RunCase>,
}

fn decode_hex(hex: &str) -> Vec<u8> {
    (0..hex.len() / 2)
        .map(|i| u8::from_str_radix(&hex[2 * i..2 * i + 2], 16).unwrap())
        .collect()
}

fn engine() -> &'static Path {
    static ENGINE: OnceLock<PathBuf> = OnceLock::new();
    ENGINE.get_or_init(|| {
        let dir =
            std::env::temp_dir().join(format!("strata-scripted-engine-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let out = dir.join("scripted_engine");
        let source =
            Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/scripted_engine.rs");
        let status = Command::new(std::env::var_os("RUSTC").unwrap_or_else(|| "rustc".into()))
            .args(["--edition", "2021", "-O", "-o"])
            .arg(&out)
            .arg(source)
            .status()
            .expect("rustc");
        assert!(status.success());
        out
    })
}

/// Starts the supervised scripted engine; returns the status, the stop switch, the request channel and the task.
fn spawn_worker(
    config: WorkerConfig,
    capacity: usize,
) -> (
    Arc<RwLock<WorkerStatus>>,
    watch::Sender<bool>,
    mpsc::Sender<GenerationCommand>,
    tokio::task::JoinHandle<()>,
) {
    let status = Arc::new(RwLock::new(WorkerStatus::default()));
    let (stop, stop_rx) = watch::channel(false);
    let (requests, requests_rx) = mpsc::channel(capacity);
    let worker = tokio::spawn(run_with_requests(
        config,
        status.clone(),
        stop_rx,
        requests_rx,
    ));
    (status, stop, requests, worker)
}

async fn wait_ready(status: &Arc<RwLock<WorkerStatus>>, poll_ms: u64) {
    while status.read().await.state != WorkerState::Ready {
        tokio::time::sleep(Duration::from_millis(poll_ms)).await;
    }
}

/// The engine script of a case: one line of token ids per generation pass.
fn write_script(dir: &Path, case: &RunCase) {
    let script: String = case
        .streams
        .iter()
        .map(|stream| {
            stream
                .iter()
                .map(u32::to_string)
                .collect::<Vec<_>>()
                .join(",")
                + "\n"
        })
        .collect();
    std::fs::write(dir.join("script"), script).unwrap();
}

/// The `ReasoningPlan` the Responses path builds for the case (none when it does not think).
fn reasoning_plan(case: &RunCase, golden: &Golden) -> Option<ReasoningPlan> {
    let pieces: Vec<Vec<u8>> = golden.vocab.iter().map(|hex| decode_hex(hex)).collect();
    let budget = if case.thinking {
        reasoning_budget(Some(&case.sampling), &case.default).unwrap()
    } else {
        None
    };
    budget.map(|budget| ReasoningPlan {
        budget,
        wrap_up: golden.wrap_up_ids.clone(),
        stop_ids: golden.stop_ids.clone(),
        token_bytes: Arc::new(move |id| pieces[id as usize].clone()),
    })
}

async fn submit_case(
    requests: &mpsc::Sender<GenerationCommand>,
    case: &RunCase,
    reasoning: Option<ReasoningPlan>,
) -> Vec<Event> {
    let (result, received) = oneshot::channel();
    requests
        .send(GenerationCommand {
            queue: None,
            activity: None,
            request: Generate {
                token_ids: case.prompt.clone(),
                max_new: case.max_new as u32,
                reasoning,
                ..Default::default()
            },
            result: GenerationResult::Buffered(result),
        })
        .await
        .map_err(|_| "worker gone")
        .unwrap();
    tokio::time::timeout(Duration::from_secs(20), received)
        .await
        .expect("the request finishes")
        .unwrap()
        .expect("the request succeeds")
}

fn read_request_log(dir: &Path) -> Vec<String> {
    std::fs::read_to_string(dir.join("requests"))
        .unwrap_or_default()
        .lines()
        .map(str::to_owned)
        .collect()
}

async fn play(case: &RunCase, golden: &Golden, index: usize) -> (Vec<Event>, Vec<String>) {
    let dir =
        std::env::temp_dir().join(format!("strata-budget-live-{}-{index}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    write_script(&dir, case);
    let stops = golden
        .stop_ids
        .iter()
        .map(u32::to_string)
        .collect::<Vec<_>>()
        .join(",");
    let config = WorkerConfig {
        executable: engine().as_os_str().to_owned(),
        args: vec![dir.to_string_lossy().into_owned(), stops],
        startup_timeout: Duration::from_secs(20),
        ..Default::default()
    };
    let (status, stop, requests, worker) = spawn_worker(config, 1);
    wait_ready(&status, 2).await;
    let events = submit_case(&requests, case, reasoning_plan(case, golden)).await;
    stop.send(true).unwrap();
    let _ = tokio::time::timeout(Duration::from_secs(10), worker).await;
    let log = read_request_log(&dir);
    let _ = std::fs::remove_dir_all(dir);
    (events, log)
}

/// What the engine was asked: `(prompt ids, max_new)` per request line.
fn engine_calls(log: &[String]) -> Vec<(Vec<u32>, usize)> {
    log.iter()
        .map(|line| {
            let (max_new, ids) = line.split_once(' ').unwrap();
            (
                ids.split(',')
                    .filter(|s| !s.is_empty())
                    .map(|s| s.parse().unwrap())
                    .collect(),
                max_new.parse().unwrap(),
            )
        })
        .collect()
}

fn finish_name(finish: &Finish) -> &'static str {
    match finish {
        Finish::Length => "length",
        Finish::Stop => "stop",
        Finish::Cancel => "cancel",
    }
}

/// The tokens delivered to the client and the text they spell (stop tokens are not text).
fn delivered_text(events: &[Event], golden: &Golden) -> (usize, String) {
    let pieces: Vec<Vec<u8>> = golden.vocab.iter().map(|hex| decode_hex(hex)).collect();
    let stops: HashSet<u32> = golden.stop_ids.iter().copied().collect();
    let mut stream = Utf8Stream::default();
    let mut text = String::new();
    let mut delivered = 0;
    for event in events {
        if let Event::Token(id) = event {
            delivered += 1;
            if !stops.contains(id) {
                text.push_str(&stream.push(&pieces[*id as usize]));
            }
        }
    }
    (delivered, text)
}

/// What the client received: the finish, the completion tokens and the text.
fn assert_client_received(events: &[Event], case: &RunCase, golden: &Golden, index: usize) {
    let Some(Event::Done(done)) = events.last() else {
        panic!("case {index}: no DONE")
    };
    assert_eq!(
        finish_name(&done.finish),
        case.expect.finish,
        "case {index}: finish"
    );
    assert_eq!(
        done.generated as usize, case.expect.completion_tokens,
        "case {index}: completion tokens"
    );
    let (delivered, text) = delivered_text(events, golden);
    assert_eq!(
        delivered, case.expect.completion_tokens,
        "case {index}: delivered tokens"
    );
    assert_eq!(text, case.expect.text, "case {index}: text");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn the_live_worker_matches_python_service_run() {
    let golden: Golden = serde_json::from_str(include_str!(
        "fixtures/offline/reasoning_budget_oracle.json"
    ))
    .unwrap();
    let (mut played, mut wrapped) = (0, 0);
    for (index, case) in golden.run.iter().enumerate() {
        if case.cancel || case.prompt.is_empty() {
            continue;
        }
        played += 1;
        let (events, log) = play(case, &golden, index).await;
        let calls = engine_calls(&log);
        assert_eq!(calls, case.expect.calls, "case {index}: engine calls");
        wrapped += usize::from(calls.len() > 1);
        assert_client_received(&events, case, &golden, index);
    }
    assert!(played >= 250, "played {played}");
    assert!(
        wrapped >= 30,
        "the golden should exercise the wrap-up often, saw {wrapped}"
    );
}

/// The whole HTTP path with a budget: `/v1/responses` (streamed and not) over the real tokenizer, template, router
/// and worker, with the scripted engine. The model "thinks" `abcde`; the budget of 3 stops it after `abc`, the
/// wrap-up closes the thinking, and the second pass answers `Yes`.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn the_budget_applies_on_the_responses_http_path() {
    mod_common::run().await;
}

#[path = "reasoning_budget_live/mod_common.rs"]
mod mod_common;
