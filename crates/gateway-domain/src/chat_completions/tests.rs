//! Tests of the Chat Completions to Responses translation (new in STRA-338 S21; the HTTP behaviour is covered by the
//! gateway's own tests).

use super::*;

fn translate(body: Value) -> Result<(Value, bool, bool), Invalid> {
    serde_json::from_value::<Request>(body)
        .expect("a well-formed chat request")
        .into_responses()
}

#[test]
fn a_plain_chat_becomes_a_stateless_responses_request_without_reasoning() {
    let (request, stream, usage) = translate(json!({
        "model": "m",
        "messages": [{"role": "system", "content": "be brief"}, {"role": "user", "content": "hi"}],
        "max_tokens": 7, "temperature": 0.5
    }))
    .unwrap();
    assert_eq!((stream, usage), (false, false));
    assert_eq!(request["store"], false);
    assert_eq!(request["reasoning"]["effort"], "none");
    assert_eq!(request["max_output_tokens"], 7);
    assert_eq!(
        request["input"][1],
        json!({"role": "user", "content": "hi"})
    );
}

#[test]
fn tool_calls_and_results_become_function_items() {
    let (request, ..) = translate(json!({
        "model": "m",
        "messages": [
            {"role": "user", "content": "weather?"},
            {"role": "assistant", "tool_calls": [{"id": "c1", "type": "function",
                "function": {"name": "lookup", "arguments": "{}"}}]},
            {"role": "tool", "tool_call_id": "c1", "content": "3C"}
        ],
        "tools": [{"type": "function", "function": {"name": "lookup", "description": "d"}}]
    }))
    .unwrap();
    assert_eq!(request["input"][1]["type"], "function_call");
    assert_eq!(
        request["input"][2],
        json!({"type": "function_call_output", "call_id": "c1", "output": "3C"})
    );
    assert_eq!(request["tools"][0]["name"], "lookup");
    assert_eq!(request["tools"][0]["description"], "d");
}

#[test]
fn unsupported_features_name_the_parameter() {
    for (extra, param) in [
        (json!({"n": 2}), "n"),
        (json!({"logprobs": true}), "logprobs"),
        (json!({"stop": ["x"]}), "stop"),
        (json!({"reasoning_effort": "high"}), "reasoning_effort"),
        (
            json!({"stream_options": {"include_usage": true}}),
            "stream_options",
        ),
    ] {
        let mut body = json!({"model": "m", "messages": [{"role": "user", "content": "hi"}]});
        body.as_object_mut()
            .unwrap()
            .extend(extra.as_object().unwrap().clone());
        assert_eq!(translate(body).unwrap_err().0, param);
    }
}

#[test]
fn reply_fields_come_from_the_native_response() {
    let response = json!({"id": "resp_1", "created_at": 5, "model": "m", "status": "incomplete",
        "output": [], "usage": {"input_tokens": 3, "output_tokens": 4, "total_tokens": 7}});
    assert_eq!(finish(&response), "length");
    assert_eq!(
        identity(&response, "chat.completion")["id"],
        "chatcmpl-resp_1"
    );
    assert_eq!(usage(&response)["total_tokens"], 7);
    let calling = json!({"status": "completed", "output": [{"type": "function_call"}]});
    assert_eq!(finish(&calling), "tool_calls");
    assert_eq!(
        call(&json!({"call_id": "c", "name": "n", "arguments": "{}"}))["id"],
        "c"
    );
}
