//! The HTTP half of the live reasoning-budget test: the router over the real tokenizer and the scripted engine.

use super::*;
use crate::common::{scratch, tokenizer};
use serde_json::json;
use leleka_control_plane::app::{AppState, EngineLink, ModelView, router};
use leleka_control_plane::tokenizer::Tokenizer;

fn ids(text: &str) -> String {
    text.bytes()
        .map(|b| b.to_string())
        .collect::<Vec<_>>()
        .join(",")
}

fn app_state(
    status: Arc<RwLock<WorkerStatus>>,
    requests: mpsc::Sender<GenerationCommand>,
    tokenizer: Arc<Tokenizer>,
) -> AppState {
    AppState {
        engine: EngineLink {
            worker: status,
            client: Some(leleka_control_plane::adapters::ChannelEngine::shared(requests)),
            ..Default::default()
        },
        model: ModelView {
            name: Some("strata-test".into()),
            tokenizer: Some(Arc::new(leleka_control_plane::codec::qwen_codec_shared(
                tokenizer,
            ))),
            ..Default::default()
        },
        ..Default::default()
    }
}

/// One budgeted `/v1/responses` call; returns the completed response object.
async fn post_with_budget(client: &reqwest::Client, base: &str, stream: bool) -> Value {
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
    if stream {
        let frame = text
            .split("\n\n")
            .find(|frame| frame.starts_with("event: response.completed"))
            .unwrap_or_else(|| panic!("no completed event in {text}"));
        let data = frame.split_once("data: ").unwrap().1;
        serde_json::from_str::<Value>(data).unwrap()["response"].clone()
    } else {
        serde_json::from_str(&text).unwrap()
    }
}

fn assert_thought_and_answer_text(completed: &Value) {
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
}

fn assert_output_token_count(completed: &Value, wrap_up_len: usize) {
    let usage = &completed["usage"];
    assert_eq!(usage["output_tokens"], 3 + wrap_up_len + 4, "{completed}");
}

/// the engine saw two requests: the prompt, then prompt + abc + wrap-up with the remaining budget
fn assert_engine_requests(dir: &Path, wrap_up: &[u32]) {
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

/// The scripted worker: pass 1 thinks abcde (stopped after c); pass 2 answers Yes, then <|im_end|>.
fn budget_worker_config(dir: &Path) -> WorkerConfig {
    std::fs::write(
        dir.join("script"),
        format!("{0}\n{1},257\n{0}\n{1},257\n", ids("abcde"), ids("Yes")),
    )
    .unwrap();
    WorkerConfig {
        executable: engine().as_os_str().to_owned(),
        args: vec![dir.to_string_lossy().into_owned(), "257".into()],
        startup_timeout: Duration::from_secs(20),
        ..Default::default()
    }
}

async fn serve(state: AppState) -> (String, tokio::task::JoinHandle<()>) {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let base = format!("http://{}", listener.local_addr().unwrap());
    let server = tokio::spawn(async move {
        let _ = axum::serve(listener, router(state)).await;
    });
    (base, server)
}

pub async fn run() {
    let dir = scratch("budget-http");
    let tokenizer = tokenizer(&dir);
    let wrap_up = tokenizer
        .encode(leleka_serving_policy::reasoning::WRAP_UP, true)
        .unwrap();
    let config = budget_worker_config(&dir);
    let (status, stop, requests, worker) = spawn_worker(config, 4);
    let (base, server) = serve(app_state(status.clone(), requests, tokenizer)).await;
    wait_ready(&status, 5).await;
    let client = reqwest::Client::new();
    for stream in [false, true] {
        let _ = std::fs::remove_file(dir.join("requests"));
        let completed = post_with_budget(&client, &base, stream).await;
        assert_thought_and_answer_text(&completed);
        assert_output_token_count(&completed, wrap_up.len());
        assert_engine_requests(&dir, &wrap_up);
    }
    server.abort();
    stop.send(true).unwrap();
    let _ = tokio::time::timeout(Duration::from_secs(10), worker).await;
    let _ = std::fs::remove_dir_all(dir);
}
