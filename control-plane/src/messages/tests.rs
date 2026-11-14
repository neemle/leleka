//! Unit tests of the Messages adapter: replayed `tool_use` arguments keep the order the client wrote, and a
//! `tool_result` keeps errors, empty content and the bytes of a success, while malformed error flags and results
//! are rejected.

use super::*;

fn replayed_tool_use_request() -> Value {
    json!({"model":"fixture","max_tokens":8,"messages":[
        {"role":"user","content":"Do it"},
        {"role":"assistant","content":[replayed_tool_use()]},
        {"role":"user","content":[{"type":"tool_result","tool_use_id":"call","content":"ok"}]}
    ]})
}

fn replayed_tool_use() -> Value {
    let input = json!({"z":1,"a":{"y":true,"b":[{"d":1,"c":2}]}});
    json!({"type":"tool_use","id":"call","name":"work","input":input})
}

/// The arguments string of a replayed `tool_use` keeps the order the client wrote (the Original is Python:
/// `json.loads`, then the template walks the dict in that order). It does not depend on a sort: `{"z":1,"a":2}` stays
/// `z`, `a`.
#[test]
fn tool_use_arguments_keep_the_order_the_client_wrote() {
    let (native, _) = serde_json::from_value::<Request>(replayed_tool_use_request())
        .unwrap()
        .into_responses()
        .unwrap();
    assert_eq!(
        native["input"][1]["arguments"],
        r#"{"z":1,"a":{"y":true,"b":[{"d":1,"c":2}]}}"#
    );
}

const FAILURE_TEXT: &str = "failure 🌍\n\"quote\" \\ path\u{0000}";

fn tool_result_request(result: Value) -> Result<(Value, bool), String> {
    serde_json::from_value::<Request>(json!({"model":"fixture","max_tokens":8,"messages":[
        {"role":"user","content":"Do it"},
        {"role":"assistant","content":[{"type":"tool_use","id":"call","name":"work","input":{}}]},
        {"role":"user","content":[result]}
    ]}))
    .unwrap()
    .into_responses()
}

fn result_contents() -> Vec<Option<Value>> {
    let parts = json!([{"type":"text","text":FAILURE_TEXT}, {"type":"text","text":"last"}]);
    vec![
        None,
        Some(json!(FAILURE_TEXT)),
        Some(json!([])),
        Some(parts),
    ]
}

fn normalized_content(content: &Option<Value>) -> String {
    match content {
        None => String::new(),
        Some(Value::String(s)) => s.clone(),
        Some(Value::Array(parts)) if parts.is_empty() => String::new(),
        _ => format!("{FAILURE_TEXT}\nlast"),
    }
}

fn tool_result_block(content: Option<Value>, error: Option<bool>) -> Value {
    let mut result = json!({"type":"tool_result","tool_use_id":"call"});
    if let Some(content) = content {
        result["content"] = content;
    }
    if let Some(error) = error {
        result["is_error"] = json!(error);
    }
    result
}

fn assert_tool_result_output(native: &Value, error: Option<bool>, normalized: &str) {
    let output = native["input"][2]["output"].as_str().unwrap();
    assert_eq!(native["input"][2]["call_id"], "call");
    assert_eq!(native["input"][2]["type"], "function_call_output");
    assert_eq!(native["input"].as_array().unwrap().len(), 3);
    if error == Some(true) {
        // the exact bytes the model reads: sorted keys, compact, no ASCII escaping
        // (`json.dumps(..., ensure_ascii=False, separators=(",", ":"), sort_keys=True)`)
        let quoted = serde_json::to_string(normalized).unwrap();
        assert_eq!(output, format!(r#"{{"content":{quoted},"is_error":true}}"#));
        assert!(output.starts_with(r#"{"content":""#));
    } else {
        assert_eq!(output, normalized);
    }
}

fn assert_malformed_error_results_are_rejected() {
    let contents = [
        Value::Null,
        json!(3),
        json!({}),
        json!([{"type":"image","source":{}}]),
    ];
    for content in contents {
        let result =
            json!({"type":"tool_result","tool_use_id":"call","content":content,"is_error":true});
        assert!(tool_result_request(result).is_err());
    }
}

fn assert_malformed_flags_are_rejected() {
    for flag in [json!("true"), json!(1), json!({})] {
        let block = json!({"type":"tool_result","tool_use_id":"call","is_error":flag});
        assert!(serde_json::from_value::<Block>(block).is_err());
    }
}

#[test]
fn tool_results_preserve_errors_empty_content_and_success_bytes() {
    for error in [None, Some(false), Some(true)] {
        for content in result_contents() {
            let normalized = normalized_content(&content);
            let (native, _) = tool_result_request(tool_result_block(content, error)).unwrap();
            assert_tool_result_output(&native, error, &normalized);
        }
    }
    assert_malformed_error_results_are_rejected();
    assert_malformed_flags_are_rejected();
}
