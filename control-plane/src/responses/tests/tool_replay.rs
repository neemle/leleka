//! Replay of tool calls and results: argument order, call identity, pinned template and the console catalog.

use super::super::*;
use super::fixtures::make_request;

/// Replayed tool-call arguments keep the order the client wrote, for the parameters and for the objects inside them: the
/// Original is Python (`json.loads`, then the template walks the dict). Needs serde_json's `preserve_order` (declared in
/// control-plane/Cargo.toml); without it the parameters would come out `alpha`, `zeta` and the object `{"a":2,"z":1}`.
#[test]
fn replayed_call_arguments_keep_the_order_the_client_wrote() {
    let request = make_request(json!({"input":[
        {"role":"user","content":"go"},
        {"type":"function_call","call_id":"c1","name":"lookup","arguments":"{\"zeta\":\"1\",\"alpha\":{\"z\":1,\"a\":[{\"y\":2,\"b\":3}]}}"},
        {"type":"function_call_output","call_id":"c1","output":"done"}
    ]}));
    let prompt = render_request_prompt(&request).unwrap();
    assert!(
        prompt.contains("<parameter=zeta>\n1\n</parameter>\n<parameter=alpha>\n{\"z\":1,\"a\":[{\"y\":2,\"b\":3}]}\n</parameter>"),
        "{prompt}"
    );
}

#[test]
fn parallel_results_replay_by_call_identity_not_arrival_order() {
    let mut request = make_request(json!({"input":[
        {"role":"user","content":"Temperature in Oslo and Paris?"},
        {"type":"function_call","call_id":"oslo","name":"lookup","arguments":"{\"city\":\"Oslo\"}"},
        {"type":"function_call","call_id":"paris","name":"lookup","arguments":"{\"city\":\"Paris\"}"},
        {"type":"function_call_output","call_id":"oslo","output":"3°C"},
        {"type":"function_call_output","call_id":"paris","output":"17°C"}
    ]}));
    let ordered = render_request_prompt(&request).unwrap();
    request.input.as_array_mut().unwrap().swap(3, 4);
    let reversed = render_request_prompt(&request).unwrap();
    assert_eq!(
        ordered, reversed,
        "arrival order must not swap city temperatures"
    );
    assert!(reversed.contains(
        "<tool_response>\n3°C\n</tool_response>\n<tool_response>\n17°C\n</tool_response>"
    ));
}

#[test]
fn commentary_reasoning_and_tools_match_pinned_template_as_one_assistant_turn() {
    let golden: Value = serde_json::from_str(include_str!(
        "../../../../benchmarks/fixtures/responses/commentary-tool-prompt.json"
    ))
    .unwrap();
    let request: CreateRequest = serde_json::from_value(golden["request"].clone()).unwrap();
    assert_eq!(render_request_prompt(&request).unwrap(), golden["rendered"]);
}

#[test]
fn console_late_approval_instructions_retain_authority_and_content() {
    let request = make_request(json!({"instructions":"Initial instructions", "input":[
        {"role":"user","content":"Review the proposed read"},
        {"role":"developer","content":"Apply the approval criteria strictly"},
        {"role":"developer","content":"Return the structured decision"}
    ]}));
    let rendered = render_request_prompt(&request).unwrap();
    let expected = prompt::render(
        &[
            Message {
                role: Role::System,
                content: "Initial instructions",
                reasoning: None,
                parts: None,
            },
            Message {
                role: Role::Developer,
                content: "Apply the approval criteria strictly",
                reasoning: None,
                parts: None,
            },
            Message {
                role: Role::Developer,
                content: "Return the structured decision",
                reasoning: None,
                parts: None,
            },
            Message {
                role: Role::User,
                content: "Review the proposed read",
                reasoning: None,
                parts: None,
            },
        ],
        Effort::XHigh,
    )
    .unwrap();
    assert_eq!(rendered, expected);
}

#[test]
fn console_tool_catalog_rejects_collisions_and_unknown_features() {
    for tools in [
        json!([{"type":"namespace","name":"files","tools":[{"type":"function","name":"read"},{"type":"function","name":"read"}]}]),
        json!([{"type":"namespace","name":"files","tools":[{"type":"namespace","name":"nested","tools":[]}]}]),
        json!([{"type":"web_search"}]),
    ] {
        assert!(make_request(json!({"tools":tools})).validate().is_err());
    }
    let alias = crate::response_tools::alias("read", Some("files")).unwrap();
    let collision = make_request(json!({"tools":[{"type":"function","name":alias},
        {"type":"namespace","name":"files","tools":[{"type":"function","name":"read"}]}]}));
    assert!(collision.validate().is_err());
    assert!(
        make_request(json!({"include":["unsupported"]}))
            .validate()
            .is_err()
    );
}
