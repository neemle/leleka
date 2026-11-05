//! Unit tests of this module (moved out of the file by STRA-338; the test ids are unchanged).

use super::*;

/// The arguments string of a replayed `tool_use` keeps the order the client wrote (the Original is Python: `json.loads`,
/// then the template walks the dict in that order). It does not depend on a sort: `{"z":1,"a":2}` stays `z`, `a`.
#[test]
fn tool_use_arguments_keep_the_order_the_client_wrote() {
    let (native, _) = serde_json::from_value::<Request>(json!({"model":"fixture","max_tokens":8,"messages":[
        {"role":"user","content":"Do it"},
        {"role":"assistant","content":[{"type":"tool_use","id":"call","name":"work","input":{"z":1,"a":{"y":true,"b":[{"d":1,"c":2}]}}}]},
        {"role":"user","content":[{"type":"tool_result","tool_use_id":"call","content":"ok"}]}
    ]})).unwrap().into_responses().unwrap();
    assert_eq!(
        native["input"][1]["arguments"],
        r#"{"z":1,"a":{"y":true,"b":[{"d":1,"c":2}]}}"#
    );
}

#[test]
fn tool_results_preserve_errors_empty_content_and_success_bytes() {
    let text = "failure 🌍\n\"quote\" \\ path\u{0000}";
    let make = |result: Value| {
        serde_json::from_value::<Request>(json!({"model":"fixture","max_tokens":8,"messages":[
            {"role":"user","content":"Do it"},
            {"role":"assistant","content":[{"type":"tool_use","id":"call","name":"work","input":{}}]},
            {"role":"user","content":[result]}
        ]})).unwrap().into_responses()
    };
    for error in [None, Some(false), Some(true)] {
        for content in [
            None,
            Some(json!(text)),
            Some(json!([])),
            Some(json!([
                {"type":"text","text":text}, {"type":"text","text":"last"}
            ])),
        ] {
            let normalized = match &content {
                None => String::new(),
                Some(Value::String(s)) => s.clone(),
                Some(Value::Array(parts)) if parts.is_empty() => String::new(),
                _ => format!("{text}\nlast"),
            };
            let mut result = json!({"type":"tool_result","tool_use_id":"call"});
            if let Some(content) = content {
                result["content"] = content;
            }
            if let Some(error) = error {
                result["is_error"] = json!(error);
            }
            let (native, _) = make(result).unwrap();
            let output = native["input"][2]["output"].as_str().unwrap();
            assert_eq!(native["input"][2]["call_id"], "call");
            assert_eq!(native["input"][2]["type"], "function_call_output");
            assert_eq!(native["input"].as_array().unwrap().len(), 3);
            if error == Some(true) {
                // the exact bytes the model reads: sorted keys, compact, no ASCII escaping
                // (`json.dumps(..., ensure_ascii=False, separators=(",", ":"), sort_keys=True)`)
                assert_eq!(
                    output,
                    format!(
                        r#"{{"content":{},"is_error":true}}"#,
                        serde_json::to_string(&normalized).unwrap()
                    )
                );
                assert!(output.starts_with(r#"{"content":""#));
            } else {
                assert_eq!(output, normalized);
            }
        }
    }
    for content in [
        Value::Null,
        json!(3),
        json!({}),
        json!([{"type":"image","source":{}}]),
    ] {
        assert!(
            make(
                json!({"type":"tool_result","tool_use_id":"call","content":content,"is_error":true})
            )
            .is_err()
        );
    }
    for flag in [json!("true"), json!(1), json!({})] {
        assert!(
            serde_json::from_value::<Block>(
                json!({"type":"tool_result","tool_use_id":"call","is_error":flag})
            )
            .is_err()
        );
    }
}
