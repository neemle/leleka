//! Live reasoning routes and the replay of reasoning with tool context.

use super::super::*;
use super::fixtures::{make_request, test_tokenizer};
use super::live::{
    assert_sequence, done, finish_stream, next_event, read_json, read_sse, ready_state,
    spawn_worker, status_for, terminal_count,
};
use crate::responses::StreamEnv as Env;
use axum::extract::State;
use http_body_util::BodyExt;
use std::fs;
use tokio::sync::mpsc;

const TOOL_ANSWER: &str = concat!(
    "Tool.</think>\n\n<tool_call>\n<function=lookup>\n<parameter=city>\nOslo\n</parameter>\n",
    "</function>\n</tool_call>"
);
const CUSTOM_ANSWER: &str = concat!(
    "Custom.</think>\n\n<tool_call>\n<function=lookup>\n<parameter=input>\nOslo\n</parameter>\n",
    "</function>\n</tool_call>"
);

/// (answer, finish, final status, structured output) of every route case.
const REASONING_CASES: [(&str, Finish, &str, bool); 6] = [
    ("Сума.</think>\n\n4", Finish::Stop, "completed", false),
    (
        "Сума.</think>\n\n{\"answer\":4}",
        Finish::Stop,
        "completed",
        true,
    ),
    (TOOL_ANSWER, Finish::Stop, "completed", false),
    (CUSTOM_ANSWER, Finish::Stop, "completed", false),
    ("Not finished</th", Finish::Length, "incomplete", true),
    ("Missing boundary", Finish::Stop, "failed", false),
];

fn reasoning_payload(stream: bool, answer: &str, structured: bool) -> Value {
    let mut payload = json!({
        "model": "strata-local", "input": "Compute", "stream": stream,
        "reasoning": {"effort": "low", "summary": "auto"},
        "tools": [super::live::lookup_city_tool()]
    });
    if answer.starts_with("Custom") {
        payload["tools"] = json!([{"type":"custom","name":"lookup"}]);
    }
    if structured {
        payload["text"] = json!({"format":{"type":"json_object"}});
    }
    payload
}

/// The final response of a streamed answer and the reasoning deltas that were published on the way.
async fn read_reasoning_stream(response: Response, expected: &str) -> (Value, String) {
    assert_eq!(response.status(), StatusCode::OK);
    let events = read_sse(response).await;
    let deltas = events
        .iter()
        .filter(|event| event["type"] == "response.reasoning_text.delta")
        .map(|event| event["delta"].as_str().unwrap())
        .collect::<String>();
    assert_sequence(&events);
    assert_eq!(
        events.last().unwrap()["type"],
        format!("response.{expected}")
    );
    assert_eq!(terminal_count(&events), 1);
    (events.last().unwrap()["response"].clone(), deltas)
}

fn check_reasoning_usage(final_response: &Value, answer: &str, thought: &str, finish: Finish) {
    let count = final_response["usage"]["output_tokens_details"]["reasoning_tokens"]
        .as_u64()
        .unwrap();
    assert_eq!(
        count,
        if finish == Finish::Length {
            answer.len()
        } else {
            thought.len() + 8
        } as u64
    );
    assert!(count <= final_response["usage"]["output_tokens"].as_u64().unwrap());
}

fn check_output_after_reasoning(final_response: &Value, answer: &str, finish: Finish) {
    if finish == Finish::Length {
        assert_eq!(final_response["output"].as_array().unwrap().len(), 1);
        assert_eq!(final_response["output"][0]["status"], "incomplete");
    } else if answer.starts_with("Custom") {
        assert_eq!(final_response["output"][1]["type"], "custom_tool_call");
        assert_eq!(final_response["output"][1]["input"], "Oslo");
    } else if answer.starts_with("Tool") {
        assert_eq!(final_response["output"][1]["type"], "function_call");
    } else {
        assert_eq!(
            final_response["output"][1]["content"][0]["text"],
            answer.split("</think>\n\n").nth(1).unwrap()
        );
    }
}

fn check_reasoning_response(
    final_response: &Value,
    deltas: &str,
    stream: bool,
    answer: &str,
    finish: Finish,
) {
    let reasoning = &final_response["output"][0];
    assert_eq!(reasoning["type"], "reasoning");
    assert_eq!(reasoning["summary"], json!([]));
    let thought = answer.split("</think>").next().unwrap();
    assert_eq!(reasoning["content"][0]["text"], thought);
    if stream {
        assert_eq!(deltas, thought);
    }
    check_reasoning_usage(final_response, answer, thought, finish);
    check_output_after_reasoning(final_response, answer, finish);
}

async fn run_reasoning_case(
    stream: bool,
    answer: &str,
    finish: Finish,
    expected: &str,
    structured: bool,
) {
    let (tokenizer, root) = test_tokenizer();
    let (state, received) = ready_state(&tokenizer).await;
    let worker = spawn_worker(received, tokenizer, answer.to_owned(), finish, |prompt| {
        assert!(prompt.ends_with("<think>\n"));
    });
    let payload = reasoning_payload(stream, answer, structured);
    let response = create(State(state.clone()), Ok(Json(payload))).await;
    let (final_response, deltas) = if stream {
        read_reasoning_stream(response, expected).await
    } else {
        assert_eq!(response.status(), status_for(expected));
        (read_json(response).await, String::new())
    };
    if expected != "failed" {
        check_reasoning_response(&final_response, &deltas, stream, answer, finish);
    } else {
        assert!(state.services.responses.count().await == 0);
    }
    worker.await.unwrap();
    fs::remove_dir_all(root).unwrap();
}

#[tokio::test]
async fn live_reasoning_routes_separate_content_usage_tools_and_structured_output() {
    for stream in [false, true] {
        for (answer, finish, expected, structured) in REASONING_CASES {
            run_reasoning_case(stream, answer, finish, expected, structured).await;
        }
    }
}

#[tokio::test]
async fn reasoning_stream_publishes_thought_before_done_and_keeps_final_separate() {
    let (tokenizer, root) = test_tokenizer();
    let (sender, source) = mpsc::channel(128);
    let request = make_request(json!({"reasoning":{"effort":"low"}}));
    let mut body = stream_live_text(request, tokenizer.clone(), source, Env::none()).into_body();
    for _ in 0..4 {
        body.frame().await.unwrap().unwrap();
    }
    sender.send(Ok(Event::Token(65))).await.unwrap();
    let event = next_event(&mut body, 1).await;
    assert_eq!(event["type"], "response.reasoning_text.delta");
    assert_eq!(event["delta"], "A");
    for id in tokenizer.encode("</think>\n\n4", false).unwrap() {
        sender.send(Ok(Event::Token(id))).await.unwrap();
    }
    assert!(
        tokio::time::timeout(std::time::Duration::from_millis(25), body.frame())
            .await
            .is_err()
    );
    let events = finish_stream(sender, &mut body, done(12, 4, Finish::Stop)).await;
    assert_eq!(
        events.last().unwrap()["response"]["output"][1]["content"][0]["text"],
        "4"
    );
    fs::remove_dir_all(root).unwrap();
}

/// A stored response whose reasoning led to a function call, followed by the call's output.
fn stored_tool_transcript() -> Vec<Value> {
    let output = json!([
        {"type":"reasoning","summary":[],"content":[{"type":"reasoning_text","text":"Need the checked code."}]},
        {"type":"function_call","call_id":"call_1","name":"lookup","arguments":"{}"}
    ]);
    let mut history = ResponseHistory::default();
    history
        .insert(
            "resp_checked",
            "strata-local",
            &json!("Check the code"),
            &json!({"id":"resp_checked","model":"strata-local","output":output}),
        )
        .unwrap();
    let mut transcript = history
        .get("resp_checked", "strata-local")
        .unwrap()
        .to_vec();
    transcript.push(json!({"type":"function_call_output","call_id":"call_1","output":"731"}));
    transcript
}

fn assert_opaque_reasoning_is_refused(request: &CreateRequest) {
    let mut invalid = request.clone();
    invalid.input[1] =
        json!({"type":"reasoning","summary":[{"type":"summary_text","text":"short"}]});
    assert!(render_request_prompt(&invalid).is_err());
    invalid.input[1] = json!({"type":"reasoning","content":[],"encrypted_content":"opaque"});
    assert!(render_request_prompt(&invalid).is_err());
}

fn assert_unfinished_reasoning_is_not_replayed() {
    let truncated = make_request(json!({"input":[
        {"role":"user","content":"Check"},
        {"type":"reasoning","content":[{"type":"reasoning_text","text":"Unfinished"}]},
        {"role":"user","content":"Continue"}
    ]}));
    // Strata 0.1.50 `ChatTemplate.render` (#843) does not render a completed empty assistant turn, and a reasoning
    // content does not keep one: the unfinished thinking between the two user turns is not part of the prompt. (It
    // was, before the sync to 41cf05a0; `STRATA_KEEP_EMPTY_TURNS=1` restores it in the Original and here.)
    let prompt = render_request_prompt(&truncated).unwrap();
    assert!(!prompt.contains("Unfinished"), "{prompt}");
    assert!(
        prompt
            .contains("<|im_start|>user\nCheck<|im_end|>\n<|im_start|>user\nContinue<|im_end|>\n")
    );
}

#[test]
fn reasoning_replay_preserves_tool_context_and_rejects_opaque_substitution() {
    let request =
        make_request(json!({"input":stored_tool_transcript(),"reasoning":{"effort":"low"}}));
    let prompt = render_request_prompt(&request).unwrap();
    assert!(prompt.contains("<think>\nNeed the checked code.\n</think>\n\n<tool_call>"));
    assert!(prompt.contains("<tool_response>\n731\n</tool_response>"));
    assert_opaque_reasoning_is_refused(&request);
    assert_unfinished_reasoning_is_not_replayed();
}
