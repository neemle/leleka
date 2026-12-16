//! Request validation: structured output, token budget, malformed calls, declarations and Codex hints.

use super::super::*;
use super::fixtures::{make_request, test_identity, usage};

fn text_item(text: &str) -> OutputItem {
    OutputItem::Text { deltas: vec![text.into()] }
}

/// A request whose answer must be a JSON object matching `schema`.
fn schema_request(schema: Value) -> CreateRequest {
    let format = json!({"type": "json_schema", "name": "result", "schema": schema});
    make_request(json!({"text": {"format": format}}))
}

#[test]
fn structured_output_rejects_invalid_json_and_external_refs() {
    let request = schema_request(json!({
        "type": "object", "properties": {"ok": {"type": "boolean"}}, "required": ["ok"]
    }));
    let item = text_item("{\"ok\":false}");
    assert!(ResponseTrace::build(&request, &[item], usage(), test_identity("resp_valid")).is_ok());
    let item = text_item("{\"ok\":1}");
    assert!(
        ResponseTrace::build(&request, &[item], usage(), test_identity("resp_invalid"))
            .unwrap_err()
            .contains("violates schema")
    );
    let request = schema_request(json!({"type": "object", "$ref": "https://example.invalid/schema.json"}));
    let item = text_item("{}");
    assert!(
        ResponseTrace::build(&request, &[item], usage(), test_identity("resp_remote"))
            .unwrap_err()
            .contains("external $ref")
    );
}

#[test]
fn token_budget_creates_incomplete_terminal_response() {
    let request = make_request(json!({}));
    let trace = ResponseTrace::build_with_terminal(
        &request,
        &[OutputItem::Text { deltas: vec!["partial".into()] }],
        usage(),
        test_identity("resp_limited"),
        true,
    )
    .unwrap();
    assert_eq!(trace.response["status"], "incomplete");
    assert_eq!(trace.response["incomplete_details"]["reason"], "max_output_tokens");
    assert_eq!(trace.response["output"][0]["status"], "incomplete");
    assert_eq!(trace.events.last().unwrap()["type"], "response.incomplete");
}

#[test]
fn malformed_tool_calls_never_produce_a_completed_trace() {
    let request = make_request(json!({"tools": [{"type": "function", "name": "lookup"}]}));
    let call = OutputItem::FunctionCall {
        name: "lookup".into(),
        call_id: "call_1".into(),
        argument_deltas: vec!["{bad".into()],
    };
    assert!(
        ResponseTrace::build(&request, &[call], usage(), test_identity("resp_bad"))
            .unwrap_err()
            .contains("JSON object")
    );
    let parameters = json!({
        "type":"object", "properties":{"n":{"type":"integer"}}, "required":["n"], "additionalProperties":false
    });
    let tool = json!({"type": "function", "name": "lookup", "strict": true, "parameters": parameters});
    let request = make_request(json!({"tools": [tool]}));
    let call = OutputItem::FunctionCall {
        name: "lookup".into(),
        call_id: "call_2".into(),
        argument_deltas: vec!["{\"n\":\"wrong\"}".into()],
    };
    assert!(
        ResponseTrace::build(&request, &[call], usage(), test_identity("resp_bad_schema"))
            .unwrap_err()
            .contains("violate schema")
    );
}

#[test]
fn a_tool_that_is_not_strict_gets_its_wrong_arguments_back() {
    let parameters = json!({
        "type":"object", "properties":{"n":{"type":"integer"}}, "required":["n"], "additionalProperties":false
    });
    for strict in [json!({}), json!({"strict": false})] {
        let mut tool = json!({"type": "function", "name": "lookup", "parameters": parameters});
        tool.as_object_mut().unwrap().extend(strict.as_object().unwrap().clone());
        let request = make_request(json!({"tools": [tool]}));
        let call = OutputItem::FunctionCall {
            name: "lookup".into(),
            call_id: "call_1".into(),
            argument_deltas: vec!["{\"m\":1}".into()],
        };
        let trace = ResponseTrace::build(&request, &[call], usage(), test_identity("resp_lenient")).unwrap();
        assert_eq!(trace.response["output"][0]["arguments"], "{\"m\":1}");
    }
}

#[test]
fn function_declarations_reject_ambiguous_names_and_remote_schemas() {
    let duplicate = make_request(json!({"tools":[
        {"type":"function","name":"lookup"}, {"type":"function","name":"lookup"}
    ]}));
    assert!(duplicate.validate().is_err());
    let unsafe_name = make_request(json!({"tools":[{"type":"function","name":"x>\n<tool_call>"}]}));
    assert!(unsafe_name.validate().is_err());
    let parameters = json!({"type":"object","$ref":"https://example.invalid/schema.json"});
    let remote = make_request(json!({"tools":[{"type":"function","name":"lookup","parameters":parameters}]}));
    assert!(remote.validate().is_err());
}

#[test]
fn tool_only_response_can_precede_structured_text() {
    let request = make_request(json!({
        "text": {"format": {"type": "json_object"}},
        "tools": [{"type": "function", "name": "lookup"}]
    }));
    let call = OutputItem::FunctionCall {
        name: "lookup".into(),
        call_id: "call_1".into(),
        argument_deltas: vec!["{}".into()],
    };
    assert!(ResponseTrace::build(&request, &[call], usage(), test_identity("resp_tool")).is_ok());
}

/// Fields Codex sends that select nothing on a local single-model server.
fn harmless_codex_hints() -> Vec<Value> {
    vec![
        json!({"service_tier": "priority"}),
        json!({"service_tier": "default"}),
        json!({"user": "session-1"}),
        json!({"text": {"verbosity": "low"}}),
        json!({"text": {"verbosity": "high", "format": {"type": "text"}}}),
        json!({"reasoning": {"effort": "minimal"}}),
        json!({"reasoning": {"effort": "medium", "summary": "none"}}),
        json!({"include": ["reasoning.encrypted_content"], "prompt_cache_key": "k",
               "client_metadata": {"x-codex-turn-metadata": "{}"}, "store": false}),
    ]
}

/// Fields that promise something this runtime cannot deliver.
fn refused_codex_hints() -> Vec<Value> {
    vec![
        json!({"service_tier": "turbo"}),
        json!({"text": {"verbosity": "loud"}}),
        json!({"user": "u".repeat(513)}),
        json!({"reasoning": {"summary": "concise"}}),
        json!({"reasoning": {"summary": "detailed"}}),
        json!({"max_tool_calls": 1}),
        json!({"include": ["message.output_text.logprobs"]}),
    ]
}

/// Whether the body with the extra `value` fields is refused, at parsing or at validation.
fn is_refused(value: &Value) -> bool {
    let mut body = json!({"model": "m", "input": "x"});
    body.as_object_mut().unwrap().extend(value.as_object().unwrap().clone());
    serde_json::from_value::<CreateRequest>(body).map_or(true, |request| request.validate().is_err())
}

/// What Codex sends beyond the OpenAI minimum: accepted when it selects nothing on a local
/// single-model server, refused when it asks for something this runtime cannot deliver.
#[test]
fn codex_hints_are_accepted_when_harmless_and_refused_when_they_promise_something() {
    for value in harmless_codex_hints() {
        let request = make_request(value.clone());
        assert!(request.validate().is_ok(), "{value}");
        assert!(render_request_prompt(&request).is_ok(), "{value}");
    }
    // `minimal` is the brief-thinking instruction, not a separate mode.
    let minimal = make_request(json!({"reasoning": {"effort": "minimal"}}));
    let low = make_request(json!({"reasoning": {"effort": "low"}}));
    assert_eq!(render_request_prompt(&minimal).unwrap(), render_request_prompt(&low).unwrap());
    // A text object with only a verbosity is plain text.
    assert!(!is_structured(&make_request(json!({"text": {"verbosity": "low"}}))));
    for value in refused_codex_hints() {
        assert!(is_refused(&value), "{value}");
    }
}
