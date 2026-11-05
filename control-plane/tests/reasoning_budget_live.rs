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
use strata_control::app::{EngineLink, ModelView};

mod common;

use serde::Deserialize;
use serde_json::Value;
use strata_control::{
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

async fn play(case: &RunCase, golden: &Golden, index: usize) -> (Vec<Event>, Vec<String>) {
    let dir =
        std::env::temp_dir().join(format!("strata-budget-live-{}-{index}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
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
    let status = Arc::new(RwLock::new(WorkerStatus::default()));
    let (stop, stop_rx) = watch::channel(false);
    let (requests, requests_rx) = mpsc::channel(1);
    let worker = tokio::spawn(run_with_requests(
        config,
        status.clone(),
        stop_rx,
        requests_rx,
    ));
    while status.read().await.state != WorkerState::Ready {
        tokio::time::sleep(Duration::from_millis(2)).await;
    }
    let pieces: Vec<Vec<u8>> = golden.vocab.iter().map(|hex| decode_hex(hex)).collect();
    let budget = if case.thinking {
        reasoning_budget(Some(&case.sampling), &case.default).unwrap()
    } else {
        None
    };
    let reasoning = budget.map(|budget| ReasoningPlan {
        budget,
        wrap_up: golden.wrap_up_ids.clone(),
        stop_ids: golden.stop_ids.clone(),
        token_bytes: Arc::new(move |id| pieces[id as usize].clone()),
    });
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
    let events = tokio::time::timeout(Duration::from_secs(20), received)
        .await
        .expect("the request finishes")
        .unwrap()
        .expect("the request succeeds");
    stop.send(true).unwrap();
    let _ = tokio::time::timeout(Duration::from_secs(10), worker).await;
    let log = std::fs::read_to_string(dir.join("requests"))
        .unwrap_or_default()
        .lines()
        .map(str::to_owned)
        .collect();
    let _ = std::fs::remove_dir_all(dir);
    (events, log)
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn the_live_worker_matches_python_service_run() {
    let golden: Golden = serde_json::from_str(include_str!(
        "fixtures/offline/reasoning_budget_oracle.json"
    ))
    .unwrap();
    let pieces: Vec<Vec<u8>> = golden.vocab.iter().map(|hex| decode_hex(hex)).collect();
    let stops: HashSet<u32> = golden.stop_ids.iter().copied().collect();
    let (mut played, mut wrapped) = (0, 0);
    for (index, case) in golden.run.iter().enumerate() {
        if case.cancel || case.prompt.is_empty() {
            continue;
        }
        played += 1;
        let (events, log) = play(case, &golden, index).await;
        // what the engine was asked
        let calls: Vec<(Vec<u32>, usize)> = log
            .iter()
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
            .collect();
        assert_eq!(calls, case.expect.calls, "case {index}: engine calls");
        wrapped += usize::from(calls.len() > 1);
        // what the client received
        let Some(Event::Done(done)) = events.last() else {
            panic!("case {index}: no DONE")
        };
        let finish = match done.finish {
            Finish::Length => "length",
            Finish::Stop => "stop",
            Finish::Cancel => "cancel",
        };
        assert_eq!(finish, case.expect.finish, "case {index}: finish");
        assert_eq!(
            done.generated as usize, case.expect.completion_tokens,
            "case {index}: completion tokens"
        );
        let mut stream = Utf8Stream::default();
        let mut text = String::new();
        let mut delivered = 0;
        for event in &events {
            if let Event::Token(id) = event {
                delivered += 1;
                if !stops.contains(id) {
                    text.push_str(&stream.push(&pieces[*id as usize]));
                }
            }
        }
        assert_eq!(
            delivered, case.expect.completion_tokens,
            "case {index}: delivered tokens"
        );
        assert_eq!(text, case.expect.text, "case {index}: text");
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

mod mod_common {
    use super::*;
    use crate::common::{scratch, tokenizer};
    use serde_json::json;
    use strata_control::app::{AppState, router};

    pub async fn run() {
        let dir = scratch("budget-http");
        let tokenizer = tokenizer(&dir);
        let wrap_up = tokenizer
            .encode(leleka_serving_policy::reasoning::WRAP_UP, true)
            .unwrap();
        let ids = |text: &str| {
            text.bytes()
                .map(|b| b.to_string())
                .collect::<Vec<_>>()
                .join(",")
        };
        // pass 1: abcde (stopped after c); pass 2: Yes then <|im_end|>
        std::fs::write(
            dir.join("script"),
            format!("{0}\n{1},257\n{0}\n{1},257\n", ids("abcde"), ids("Yes")),
        )
        .unwrap();
        let config = WorkerConfig {
            executable: engine().as_os_str().to_owned(),
            args: vec![dir.to_string_lossy().into_owned(), "257".into()],
            startup_timeout: Duration::from_secs(20),
            ..Default::default()
        };
        let status = Arc::new(RwLock::new(WorkerStatus::default()));
        let (stop, stop_rx) = watch::channel(false);
        let (requests, requests_rx) = mpsc::channel(4);
        let worker = tokio::spawn(run_with_requests(
            config,
            status.clone(),
            stop_rx,
            requests_rx,
        ));
        let state = AppState {
            engine: EngineLink {
                worker: status.clone(),
                client: Some(strata_control::adapters::ChannelEngine::shared(requests)),
                ..Default::default()
            },
            model: ModelView {
                name: Some("strata-test".into()),
                tokenizer: Some(Arc::new(strata_control::codec::qwen_codec_shared(
                    tokenizer.clone(),
                ))),
                ..Default::default()
            },
            ..Default::default()
        };
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let base = format!("http://{}", listener.local_addr().unwrap());
        let server = tokio::spawn(async move {
            let _ = axum::serve(listener, router(state)).await;
        });
        while status.read().await.state != WorkerState::Ready {
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
        let client = reqwest::Client::new();
        for stream in [false, true] {
            let _ = std::fs::remove_file(dir.join("requests"));
            let body = json!({"model": "strata-test", "input": "hi", "store": false, "max_output_tokens": 200,
                              "reasoning_budget_tokens": 3, "stream": stream});
            let response = client
                .post(format!("{base}/v1/responses"))
                .header("content-type", "application/json")
                .body(body.to_string())
                .send()
                .await
                .unwrap();
            assert_eq!(response.status(), 200);
            let text = response.text().await.unwrap();
            let completed: Value = if stream {
                let frame = text
                    .split("\n\n")
                    .find(|frame| frame.starts_with("event: response.completed"))
                    .unwrap_or_else(|| panic!("no completed event in {text}"));
                let data = frame.split_once("data: ").unwrap().1;
                serde_json::from_str::<Value>(data).unwrap()["response"].clone()
            } else {
                serde_json::from_str(&text).unwrap()
            };
            let output = completed["output"].as_array().unwrap();
            let reasoning = &output[0];
            assert_eq!(reasoning["type"], "reasoning", "{completed}");
            let thought = reasoning["content"][0]["text"].as_str().unwrap();
            assert_eq!(
                thought,
                format!(
                    "abc{}",
                    leleka_serving_policy::reasoning::WRAP_UP.trim_end_matches("</think>\n\n")
                )
            );
            assert_eq!(output[1]["content"][0]["text"], "Yes");
            let usage = &completed["usage"];
            assert_eq!(usage["output_tokens"], 3 + wrap_up.len() + 4, "{completed}");
            // the engine saw two requests: the prompt, then prompt + abc + wrap-up with the remaining budget
            let log = std::fs::read_to_string(dir.join("requests")).unwrap();
            let lines: Vec<&str> = log.lines().collect();
            assert_eq!(lines.len(), 2, "{log}");
            let first: Vec<&str> = lines[0].split(' ').collect();
            let second: Vec<&str> = lines[1].split(' ').collect();
            assert_eq!(first[0], "200");
            assert_eq!(second[0], (200 - 3 - wrap_up.len()).to_string());
            let tail = format!(
                "{},{}",
                ids("abc"),
                wrap_up
                    .iter()
                    .map(u32::to_string)
                    .collect::<Vec<_>>()
                    .join(",")
            );
            assert!(second[1].ends_with(&tail), "{}", second[1]);
            assert!(second[1].starts_with(first[1]));
        }
        server.abort();
        stop.send(true).unwrap();
        let _ = tokio::time::timeout(Duration::from_secs(10), worker).await;
        let _ = std::fs::remove_dir_all(dir);
    }
}
