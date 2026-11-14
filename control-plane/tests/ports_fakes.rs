//! The gateway handlers driven through the in-memory port adapters (STRA-338 S16): no engine process, no disk, no
//! real clock and no MCP server. Each test names the port it covers.

use std::{collections::BTreeMap, sync::Arc, time::Duration};
use leleka_control_plane::app::Services;

use axum::{
    Json,
    body::to_bytes,
    extract::{Path, RawQuery, State},
    http::StatusCode,
    response::Response,
};
use serde_json::{Value, json};
use leleka_control_plane::{
    app::{AppState, metrics_document},
    mcp::{Hub, Settings},
    ports::{
        Clock, ToolHub,
        fakes::{
            FakeToolHub, FakeVisionEncoder, ManualClock, MemoryResponseStore, Script,
            ScriptedEngine,
        },
    },
    queue::Error as QueueError,
    responses::{create, delete, retrieve},
    server_api::mcp_status,
    worker::WorkerState,
};

mod common;

/// A state with a byte-level tokenizer and a ready worker; the caller plugs in the ports under test.
async fn state_with_tokenizer(name: &str) -> AppState {
    let dir = common::scratch(name);
    let tokenizer = common::tokenizer(&dir);
    let mut state = AppState::default();
    state.engine.worker.write().await.state = WorkerState::Ready;
    state.model.tokenizer = Some(Arc::new(leleka_control_plane::codec::qwen_codec_shared(
        tokenizer,
    )));
    state
}

async fn json_body(response: Response) -> (StatusCode, Value) {
    let status = response.status();
    let bytes = to_bytes(response.into_body(), usize::MAX).await.unwrap();
    let value = serde_json::from_slice(&bytes)
        .unwrap_or_else(|_| json!({"raw": String::from_utf8_lossy(&bytes)}));
    (status, value)
}

async fn post(state: &AppState, body: Value) -> (StatusCode, Value) {
    json_body(create(State(state.clone()), Ok(Json(body))).await).await
}

fn hello() -> Value {
    json!({"model": "strata-local", "input": "Hello", "reasoning": {"effort": "none"}})
}

fn code(body: &Value) -> Option<&str> {
    body["error"]["code"].as_str()
}

// ---------------------------------------------------------------------------------------------- EngineClient

#[tokio::test]
async fn engine_port_answers_a_buffered_create_and_sees_the_prompt() {
    let engine = ScriptedEngine::new(vec![Script::tokens(&[79, 75])]);
    let mut state = state_with_tokenizer("engine-buffered").await;
    state.engine.client = Some(engine.clone());
    state.engine.queue_timeout = Some(Duration::from_secs(7));
    let (status, body) = post(&state, hello()).await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert_eq!(body["output"][0]["content"][0]["text"], "OK");
    let seen = engine.requests();
    assert_eq!(seen.len(), 1);
    assert!(!seen[0].token_ids.is_empty());
    assert_eq!(engine.budgets(), vec![Some(Duration::from_secs(7))]);
}

#[tokio::test]
async fn engine_port_streams_events_to_the_sse_body() {
    let engine = ScriptedEngine::new(vec![Script::tokens(&[79, 75])]);
    let mut state = state_with_tokenizer("engine-stream").await;
    state.engine.client = Some(engine);
    let mut request = hello();
    request["stream"] = json!(true);
    let response = create(State(state), Ok(Json(request))).await;
    assert_eq!(response.status(), StatusCode::OK);
    let bytes = to_bytes(response.into_body(), usize::MAX).await.unwrap();
    let text = String::from_utf8(bytes.to_vec()).unwrap();
    assert!(text.contains("response.output_text.delta"), "{text}");
    assert!(text.contains("response.completed"), "{text}");
}

#[tokio::test]
async fn engine_port_refusals_and_failures_keep_their_http_mapping() {
    let engine = ScriptedEngine::new(vec![
        Script::Refuse(QueueError::Expired),
        Script::Refuse(QueueError::Closed),
        Script::Fail("boom".into()),
    ]);
    let mut state = state_with_tokenizer("engine-errors").await;
    state.engine.client = Some(engine);
    let (status, body) = post(&state, hello()).await;
    assert_eq!(status, StatusCode::GATEWAY_TIMEOUT);
    assert_eq!(code(&body), Some("queue_timeout"));
    let (status, body) = post(&state, hello()).await;
    assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE);
    assert_eq!(code(&body), Some("worker_not_ready"));
    let (status, body) = post(&state, hello()).await;
    assert_eq!(status, StatusCode::BAD_GATEWAY);
    assert_eq!(code(&body), Some("generation_failed"));
}

#[tokio::test]
async fn without_an_engine_the_create_route_says_the_adapter_is_missing() {
    let state = state_with_tokenizer("engine-missing").await;
    let (status, body) = post(&state, hello()).await;
    assert_eq!(status, StatusCode::NOT_IMPLEMENTED);
    assert_eq!(code(&body), Some("inference_adapter_missing"));
}

// ---------------------------------------------------------------------------------------------- ResponseStore

#[tokio::test]
async fn store_port_keeps_a_response_and_feeds_the_follow_up_prompt() {
    let engine = ScriptedEngine::new(vec![Script::tokens(&[79, 75]), Script::tokens(&[79, 75])]);
    let store = Arc::new(MemoryResponseStore::default());
    let mut state = state_with_tokenizer("store-follow-up").await;
    state.engine.client = Some(engine.clone());
    state.services.responses = store.clone();
    let (_, first) = post(&state, hello()).await;
    let id = first["id"].as_str().unwrap().to_owned();
    assert_eq!(store.inserted(), vec![id.clone()]);

    let mut follow_up =
        json!({"model": "strata-local", "input": "Again", "reasoning": {"effort": "none"}});
    follow_up["previous_response_id"] = json!(id);
    let (status, _) = post(&state, follow_up).await;
    assert_eq!(status, StatusCode::OK);
    let codec = state.model.tokenizer.clone().unwrap();
    let ids = &engine.requests()[1].token_ids;
    let prompt = codec.qwen().unwrap().decode(ids).unwrap();
    assert!(
        prompt.contains("Hello") && prompt.contains("Again"),
        "{prompt}"
    );
    assert_eq!(state.services.responses.count().await, 2);
}

#[tokio::test]
async fn store_port_serves_retrieve_and_delete_and_honours_store_false() {
    let engine = ScriptedEngine::new(vec![Script::tokens(&[79, 75]), Script::tokens(&[79, 75])]);
    let store = Arc::new(MemoryResponseStore::default());
    let mut state = state_with_tokenizer("store-routes").await;
    state.engine.client = Some(engine);
    state.services.responses = store.clone();
    let (_, kept) = post(&state, hello()).await;
    let id = kept["id"].as_str().unwrap().to_owned();
    let mut unstored = hello();
    unstored["store"] = json!(false);
    post(&state, unstored).await;
    assert_eq!(
        store.inserted(),
        vec![id.clone()],
        "store:false must not be stored"
    );

    let found = retrieve(State(state.clone()), Path(id.clone()), RawQuery(None)).await;
    let (status, body) = json_body(found).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(body["id"].as_str(), Some(id.as_str()));
    let gone = delete(State(state.clone()), Path(id.clone()), RawQuery(None)).await;
    assert_eq!(json_body(gone).await.1["deleted"], true);
    let missing = retrieve(State(state), Path(id), RawQuery(None)).await;
    assert_eq!(missing.status(), StatusCode::NOT_FOUND);
}

#[tokio::test]
async fn store_port_failure_is_a_507_not_a_lost_response() {
    let engine = ScriptedEngine::new(vec![Script::tokens(&[79, 75])]);
    let store = Arc::new(MemoryResponseStore::default());
    store.fail_inserts();
    let mut state = state_with_tokenizer("store-failure").await;
    state.engine.client = Some(engine);
    state.services.responses = store;
    let (status, body) = post(&state, hello()).await;
    assert_eq!(status, StatusCode::INSUFFICIENT_STORAGE);
    assert_eq!(code(&body), Some("response_storage_failed"));
}

// ---------------------------------------------------------------------------------------------- Clock

#[tokio::test]
async fn clock_port_stamps_the_response_and_the_uptime() {
    let clock = ManualClock::new(1_700_000_000);
    let engine = ScriptedEngine::new(vec![Script::tokens(&[79, 75])]);
    let mut state = state_with_tokenizer("clock").await;
    state.engine.client = Some(engine);
    state.services.clock = clock.clone();
    state.services.started_at = clock.system_time();
    let (_, body) = post(&state, hello()).await;
    assert_eq!(body["created_at"], 1_700_000_000);
    let prefix = format!("resp_{:x}_", 1_700_000_000u128 * 1_000_000_000);
    assert!(body["id"].as_str().unwrap().starts_with(&prefix), "{body}");

    clock.advance(Duration::from_secs(90));
    let metrics = metrics_document(&state, false).await;
    assert_eq!(metrics["api_uptime_s"], 90);
    assert_eq!(metrics["time"], 1_700_000_090.0);
}

// ---------------------------------------------------------------------------------------------- ToolHub

#[tokio::test]
async fn tool_hub_port_backs_the_mcp_status_route() {
    let hub = Arc::new(FakeToolHub::new(&["search", "fetch"]));
    let state = AppState {
        services: Services {
            mcp: Some(hub.clone()),
            ..Default::default()
        },
        ..Default::default()
    };
    let (status, body) = json_body(mcp_status(State(state)).await).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(body["tools"], 2);
    assert_eq!(body["servers"][0]["name"], "fake");
    let output = hub.call("search", json!({"q": "x"}), None).await.unwrap();
    assert!(output.ok);
    assert_eq!(hub.calls().len(), 1);
}

#[tokio::test]
async fn the_real_hub_is_a_tool_hub_and_reports_an_unknown_tool_as_text() {
    let hub: Arc<dyn ToolHub> = Arc::new(Hub::new(BTreeMap::new(), Settings::default()));
    let output = hub.call("nothing", json!({}), None).await.unwrap();
    assert!(!output.ok);
    assert!(
        output.text.starts_with("error: there is no tool named"),
        "{}",
        output.text
    );
    assert_eq!(hub.status().await["tools"], 0);
    assert!(hub.template_tools(&[]).await.is_empty());
}

// ---------------------------------------------------------------------------------------------- VisionEncoder

const PICTURE: &str = "data:image/png;base64,AAAA";

fn picture_request() -> Value {
    json!({"model": "strata-local", "store": false, "reasoning": {"effort": "none"},
        "input": [{"role": "user", "content": [
            {"type": "input_text", "text": "look"},
            {"type": "input_image", "image_url": PICTURE}]}]})
}

#[tokio::test]
async fn vision_port_expands_the_pictures_into_the_prompt() {
    let engine = ScriptedEngine::new(vec![Script::tokens(&[79, 75])]);
    let vision = Arc::new(FakeVisionEncoder::new(3));
    let mut state = state_with_tokenizer("vision").await;
    state.engine.client = Some(engine.clone());
    state.model.vision = Some(vision.clone());
    let (status, body) = post(&state, picture_request()).await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert_eq!(vision.encoded(), vec![PICTURE.to_owned()]);
    assert_eq!(vision.combined(), 1);
    let seen = &engine.requests()[0];
    assert_eq!(
        seen.token_ids
            .iter()
            .filter(|id| **id == common::PAD)
            .count(),
        3
    );
    assert_eq!(seen.embeddings.as_deref(), Some("fake-request-0.sve"));
}

#[tokio::test]
async fn without_a_vision_port_a_picture_is_refused() {
    let mut state = state_with_tokenizer("vision-missing").await;
    state.engine.client = Some(ScriptedEngine::new(vec![]));
    let (status, body) = post(&state, picture_request()).await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert_eq!(code(&body), Some("images_unsupported"));
}
