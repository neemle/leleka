//! Structured output on live routes.

use super::super::*;
use super::fixtures::{make_request, test_tokenizer};
use super::live::{
    assert_sequence, done, finish_stream, lookup_city_tool, read_json, read_sse, ready_state,
    spawn_worker, status_for,
};
use crate::responses::StreamEnv as Env;
use axum::extract::State;
use http_body_util::BodyExt;
use std::fs;
use tokio::sync::mpsc;

const TOOL_XML: &str = concat!(
    "<tool_call>\n<function=lookup>\n<parameter=city>\nOslo\n</parameter>\n</function>\n",
    "</tool_call>"
);

/// (model output, finish, final status) of every structured route case.
const STRUCTURED_CASES: [(&str, Finish, &str); 5] = [
    ("{\"ok\":true}", Finish::Stop, "completed"),
    ("{\"ok\":1}", Finish::Stop, "failed"),
    ("not JSON", Finish::Stop, "failed"),
    ("{\"ok\":", Finish::Length, "incomplete"),
    (TOOL_XML, Finish::Stop, "completed"),
];

fn structured_payload(stream: bool) -> Value {
    let schema = json!({
        "type":"object","properties":{"ok":{"type":"boolean"}},
        "required":["ok"],"additionalProperties":false
    });
    json!({
        "model":"strata-local", "input":"Provide the result", "stream":stream,
        "reasoning":{"effort":"none"},
        "text":{"format":{"type":"json_schema","name":"result","strict":true,"schema":schema}},
        "tools":[lookup_city_tool()]
    })
}

async fn read_structured_stream(response: Response, expected: &str) -> Value {
    assert_eq!(response.status(), StatusCode::OK);
    let events = read_sse(response).await;
    assert_sequence(&events);
    assert_eq!(
        events.last().unwrap()["type"],
        format!("response.{expected}")
    );
    if expected == "failed" {
        assert_eq!(
            events.len(),
            3,
            "invalid output must not publish text or tools"
        );
    }
    events.last().unwrap()["response"].clone()
}

async fn check_published_structured_response(
    state: &AppState,
    final_response: &Value,
    expected: &str,
    output: &str,
) {
    assert_eq!(final_response["status"], expected);
    if output == TOOL_XML {
        assert_eq!(final_response["output"][0]["type"], "function_call");
        assert_eq!(
            serde_json::from_str::<Value>(
                final_response["output"][0]["arguments"].as_str().unwrap()
            )
            .unwrap(),
            json!({"city":"Oslo"})
        );
    } else {
        assert_eq!(final_response["output"][0]["content"][0]["text"], output);
    }
    let id = final_response["id"].as_str().unwrap();
    assert!(
        state
            .services
            .responses
            .transcript(id, "strata-local")
            .await
            .is_some()
    );
}

async fn run_structured_case(stream: bool, output: &str, finish: Finish, expected: &str) {
    let (tokenizer, root) = test_tokenizer();
    let (state, received) = ready_state(&tokenizer).await;
    let worker = spawn_worker(received, tokenizer, output.to_owned(), finish, |prompt| {
        assert!(prompt.contains("JSON Schema:"));
        assert!(prompt.contains("\"required\":[\"ok\"]"));
    });
    let response = create(State(state.clone()), Ok(Json(structured_payload(stream)))).await;
    let final_response = if stream {
        read_structured_stream(response, expected).await
    } else {
        assert_eq!(response.status(), status_for(expected));
        read_json(response).await
    };
    if expected != "failed" {
        check_published_structured_response(&state, &final_response, expected, output).await;
    } else {
        assert!(state.services.responses.count().await == 0);
    }
    worker.await.unwrap();
    fs::remove_dir_all(root).unwrap();
}

#[tokio::test]
async fn structured_live_routes_validate_text_and_preserve_tools_and_length() {
    for stream in [false, true] {
        for (output, finish, expected) in STRUCTURED_CASES {
            run_structured_case(stream, output, finish, expected).await;
        }
    }
}

#[tokio::test]
async fn structured_stream_waits_for_done_before_publishing_json() {
    let (tokenizer, root) = test_tokenizer();
    let (sender, source) = mpsc::channel(32);
    let request = make_request(
        json!({"reasoning":{"effort":"none"},"text":{"format":{"type":"json_object"}}}),
    );
    assert!(
        render_request_prompt(&request)
            .unwrap()
            .contains("exactly one JSON object")
    );
    let mut body = stream_live_text(request, tokenizer.clone(), source, Env::none()).into_body();
    for _ in 0..2 {
        body.frame().await.unwrap().unwrap();
    }
    for id in tokenizer.encode("{\"ok\":true}", false).unwrap() {
        sender.send(Ok(Event::Token(id))).await.unwrap();
    }
    assert!(
        tokio::time::timeout(std::time::Duration::from_millis(25), body.frame())
            .await
            .is_err()
    );
    let events = finish_stream(sender, &mut body, done(11, 8, Finish::Stop)).await;
    assert_eq!(events.last().unwrap()["type"], "response.completed");
    fs::remove_dir_all(root).unwrap();
}

fn invalid_schemas() -> [Value; 2] {
    [
        json!({"type":"object","$ref":"https://example.invalid/schema"}),
        json!({"type":"object","properties":{"x":{"type":"invalid"}}}),
    ]
}

fn schema_body(schema: Value) -> Value {
    let format = json!({"type":"json_schema","name":"result","schema":schema});
    json!({"model":"strata-local","input":"Hello","text":{"format":format}})
}

#[tokio::test]
async fn invalid_structured_schema_is_rejected_before_worker_admission() {
    for schema in invalid_schemas() {
        let response = create(State(AppState::default()), Ok(Json(schema_body(schema)))).await;
        assert_eq!(response.status(), StatusCode::BAD_REQUEST);
    }
}
