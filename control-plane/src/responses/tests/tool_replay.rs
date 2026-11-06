//! Replay of tool calls and results: argument order, call identity, pinned template and the console catalog.

use super::super::*;
use super::fixtures::make_request;

fn reordered_arguments_request() -> CreateRequest {
    make_request(json!({"input":[
        {"role":"user","content":"go"},
        {"type":"function_call","call_id":"c1","name":"lookup","arguments":concat!(
            "{\"zeta\":\"1\",",
            "\"alpha\":{\"z\":1,\"a\":[{\"y\":2,\"b\":3}]}}"
        )},
        {"type":"function_call_output","call_id":"c1","output":"done"}
    ]}))
}

const ARGUMENTS_IN_CLIENT_ORDER: &str = concat!(
    "<parameter=zeta>\n1\n</parameter>\n<parameter=alpha>\n{\"z\":1,\"a\":[{\"y\":2,",
    "\"b\":3}]}\n</parameter>"
);

/// Replayed tool-call arguments keep the order the client wrote, for the parameters and for the objects inside them:
/// the Original is Python (`json.loads`, then the template walks the dict). Needs serde_json's `preserve_order`
/// (declared in control-plane/Cargo.toml); without it the parameters would come out `alpha`, `zeta` and the object
/// `{"a":2,"z":1}`.
#[test]
fn replayed_call_arguments_keep_the_order_the_client_wrote() {
    let prompt = render_request_prompt(&reordered_arguments_request()).unwrap();
    assert!(prompt.contains(ARGUMENTS_IN_CLIENT_ORDER), "{prompt}");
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

fn plain_message(role: Role, content: &str) -> Message<'_> {
    Message {
        role,
        content,
        reasoning: None,
        parts: None,
    }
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
            plain_message(Role::System, "Initial instructions"),
            plain_message(Role::Developer, "Apply the approval criteria strictly"),
            plain_message(Role::Developer, "Return the structured decision"),
            plain_message(Role::User, "Review the proposed read"),
        ],
        Effort::XHigh,
    )
    .unwrap();
    assert_eq!(rendered, expected);
}

fn invalid_catalogs() -> [Value; 3] {
    [
        json!([{"type":"namespace","name":"files","tools":[
            {"type":"function","name":"read"}, {"type":"function","name":"read"}
        ]}]),
        json!([{"type":"namespace","name":"files","tools":[{"type":"namespace","name":"nested","tools":[]}]}]),
        json!([{"type":"web_search"}]),
    ]
}

#[test]
fn console_tool_catalog_rejects_collisions_and_unknown_features() {
    for tools in invalid_catalogs() {
        assert!(make_request(json!({"tools":tools})).validate().is_err());
    }
    let alias = crate::response_tools::alias("read", Some("files")).unwrap();
    let collision = make_request(json!({"tools":[{"type":"function","name":alias},
        {"type":"namespace","name":"files","tools":[{"type":"function","name":"read"}]}]}));
    assert!(collision.validate().is_err());
    let unsupported = make_request(json!({"include":["unsupported"]}));
    assert!(unsupported.validate().is_err());
}
