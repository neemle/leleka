//! Tool policies: allowed_tools, forced custom tools and the cap on new calls.

use super::super::*;
use super::fixtures::{make_request, test_identity, usage};

fn policy_request() -> CreateRequest {
    make_request(json!({"reasoning":{"effort":"none"},"tools":[
        {"type":"function","name":"lookup","description":"UNIQUE_TOOL_DECLARATION","parameters":{"type":"object"}},
        {"type":"namespace","name":"code","tools":[{"type":"custom","name":"run"}]}
    ]}))
}

fn policy_calls() -> Vec<OutputItem> {
    vec![
        OutputItem::FunctionCall {
            name: "lookup".into(),
            call_id: "c1".into(),
            argument_deltas: vec!["{}".into()],
        },
        OutputItem::FunctionCall {
            name: crate::response_tools::alias("run", Some("code")).unwrap(),
            call_id: "c2".into(),
            argument_deltas: vec![json!({"input":"print(1)"}).to_string()],
        },
    ]
}

fn ok_text() -> [OutputItem; 1] {
    [OutputItem::Text {
        deltas: vec!["OK".into()],
    }]
}

/// The response trace of `items` under the policy of `request`.
fn build_policy(request: &CreateRequest, items: &[OutputItem]) -> Result<ResponseTrace, String> {
    ResponseTrace::build(request, items, usage(), test_identity("resp_policy"))
}

/// Like [`build_policy`] for an answer that ended at the output limit.
fn build_policy_incomplete(
    request: &CreateRequest,
    items: &[OutputItem],
) -> Result<ResponseTrace, String> {
    ResponseTrace::build_with_terminal(request, items, usage(), test_identity("resp_policy"), true)
}

fn assert_prompt_contains(request: &CreateRequest, needle: &str) {
    assert!(render_request_prompt(request).unwrap().contains(needle));
}

fn assert_required_policy(request: &CreateRequest, calls: &[OutputItem]) {
    let mut required = request.clone();
    required.tool_choice = Some(json!("required"));
    assert_prompt_contains(&required, "Call at least one tool");
    assert!(build_policy(&required, calls).is_ok());
    assert!(build_policy(&required, &ok_text()).is_err());
    assert!(build_policy_incomplete(&required, &ok_text()).is_ok());
}

fn assert_forced_policy(request: &CreateRequest, calls: &[OutputItem]) {
    let mut forced = request.clone();
    forced.tool_choice = Some(json!({"type":"function", "name":"lookup"}));
    assert_prompt_contains(
        &forced,
        "Call exactly one function in this response: lookup.",
    );
    assert!(build_policy(&forced, &calls[..1]).is_ok());
    assert!(build_policy(&forced, &calls[1..]).is_err());
    assert!(build_policy(&forced, calls).is_err());
    assert!(build_policy(&forced, &ok_text()).is_err());
    assert!(build_policy_incomplete(&forced, &ok_text()).is_ok());
}

fn assert_single_call_policy(request: &CreateRequest, calls: &[OutputItem]) {
    let mut single = request.clone();
    single.parallel_tool_calls = Some(false);
    assert_prompt_contains(&single, "Use at most one tool call");
    assert!(build_policy(&single, calls).is_err());
    for call in calls {
        assert!(build_policy(&single, std::slice::from_ref(call)).is_ok());
    }
}

/// `tool_choice: none` removes the declarations from the prompt but keeps the history of earlier calls.
fn assert_disabled_policy(request: &CreateRequest, calls: &[OutputItem]) {
    let mut disabled = request.clone();
    disabled.tool_choice = Some(json!("none"));
    validate_live_subset(&disabled).unwrap();
    let mut no_tools = disabled.clone();
    no_tools.tools.clear();
    assert_eq!(
        render_request_prompt(&disabled).unwrap(),
        render_request_prompt(&no_tools).unwrap()
    );
    assert!(
        !render_request_prompt(&disabled)
            .unwrap()
            .contains("UNIQUE_TOOL_DECLARATION")
    );
    assert!(build_policy(&disabled, &calls[..1]).is_err());
    disabled.input = json!([
        {"role":"user","content":"Look up a value"},
        {"type":"function_call","name":"lookup","call_id":"old","arguments":"{}"},
        {"type":"function_call_output","call_id":"old","output":"EXACT_RESULT"}
    ]);
    let prompt = render_request_prompt(&disabled).unwrap();
    assert!(prompt.contains("<function=lookup>") && prompt.contains("EXACT_RESULT"));
    assert!(!prompt.contains("UNIQUE_TOOL_DECLARATION"));
    let trace = build_policy(&disabled, &ok_text()).unwrap();
    assert_eq!(trace.response["tool_choice"], "none");
    assert_eq!(trace.response["tools"], json!(disabled.tools));
    disabled.tools = vec![json!({"type":"custom","name":"bad name"})];
    assert!(disabled.validate().is_err());
}

#[test]
fn tool_policies_preserve_prompt_history_and_reject_excess_calls() {
    let request = policy_request();
    let calls = policy_calls();
    assert!(build_policy(&request, &calls).is_ok());
    assert_required_policy(&request, &calls);
    assert_forced_policy(&request, &calls);
    assert_single_call_policy(&request, &calls);
    assert_disabled_policy(&request, &calls);
}

fn allowed_tools_request() -> CreateRequest {
    let lookup = json!({"type":"function","name":"lookup","description":"UNIQUE_LOOKUP_DECLARATION",
        "parameters":{"type":"object"}});
    make_request(json!({
        "tools":[lookup, {"type":"custom","name":"patch"}],
        "tool_choice":{"type":"allowed_tools","mode":"required","tools":[{"type":"custom","name":"patch"}]},
        "input":[
            {"role":"user","content":"Look up a value"},
            {"type":"function_call","name":"lookup","call_id":"old","arguments":"{}"},
            {"type":"function_call_output","call_id":"old","output":"OLD_RESULT"}
        ]
    }))
}

/// A trace of `items` under the `resp_subset` id.
fn build_subset(request: &CreateRequest, items: &[OutputItem]) -> Result<ResponseTrace, String> {
    ResponseTrace::build(request, items, usage(), test_identity("resp_subset"))
}

fn assert_allowed_tools_prompt(request: &CreateRequest) {
    let prompt = render_request_prompt(request).unwrap();
    assert!(prompt.contains("UNIQUE_LOOKUP_DECLARATION"));
    assert!(prompt.contains("<function=lookup>") && prompt.contains("OLD_RESULT"));
    assert!(
        prompt.contains("Only these tools may be called")
            && prompt.contains("Call at least one tool")
    );
}

fn assert_only_allowed_calls_are_accepted(request: &CreateRequest) {
    assert!(build_subset(request, &ok_text()).is_err());
    let old_name = [OutputItem::FunctionCall {
        name: "lookup".into(),
        call_id: "new".into(),
        argument_deltas: vec!["{}".into()],
    }];
    assert!(build_subset(request, &old_name).is_err());
    let accepted = [OutputItem::FunctionCall {
        name: "patch".into(),
        call_id: "new".into(),
        argument_deltas: vec![json!({"input":"  keep\n\tbytes "}).to_string()],
    }];
    let result = build_subset(request, &accepted).unwrap().response;
    assert_eq!(result["tools"], json!(request.tools));
    assert_eq!(result["tool_choice"], json!(request.tool_choice));
    assert_eq!(result["output"][0]["input"], "  keep\n\tbytes ");
}

#[test]
fn allowed_tools_preserves_catalog_and_history_but_gates_new_calls() {
    let request = allowed_tools_request();
    request.validate().unwrap();
    validate_live_subset(&request).unwrap();
    assert_allowed_tools_prompt(&request);
    assert_only_allowed_calls_are_accepted(&request);
    let mut empty = request;
    empty.tools.clear();
    empty.input = json!("Only text");
    empty.tool_choice = Some(json!({"type":"allowed_tools","mode":"auto","tools":[]}));
    assert!(build_subset(&empty, &ok_text()).is_ok());
}

#[test]
fn forced_custom_preserves_input_and_enforces_declared_kind() {
    let mut request = make_request(json!({
        "tools":[{"type":"custom","name":"patch","format":{"type":"text"}}],
        "tool_choice":{"type":"custom","name":"patch"}
    }));
    request.validate().unwrap();
    validate_live_subset(&request).unwrap();
    assert!(render_request_prompt(&request).unwrap().contains(
        "Call exactly one custom tool in this response: patch. Do not call any other tool."
    ));
    let input = "  Привіт 🌍\n\ttext\n ";
    let calls = [OutputItem::FunctionCall {
        name: "patch".into(),
        call_id: "custom1".into(),
        argument_deltas: vec![json!({"input":input}).to_string()],
    }];
    let trace =
        ResponseTrace::build(&request, &calls, usage(), test_identity("resp_custom")).unwrap();
    assert_eq!(trace.response["output"][0]["type"], "custom_tool_call");
    assert_eq!(trace.response["output"][0]["input"], input);
    assert_eq!(trace.response["output"][0]["call_id"], "custom1");
    assert_invalid_custom_choices_are_refused(&mut request);
}

fn assert_invalid_custom_choices_are_refused(request: &mut CreateRequest) {
    for choice in [
        json!({"type":"function","name":"patch"}),
        json!({"type":"custom","name":"missing"}),
        json!({"type":"custom","name":"patch","namespace":"ns"}),
        json!({"type":"custom"}),
    ] {
        request.tool_choice = Some(choice);
        assert_eq!(request.validate().unwrap_err().0, "tool_choice");
    }
}
