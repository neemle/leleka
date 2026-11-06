//! Tool policies: allowed_tools, forced custom tools and the cap on new calls.

use super::super::*;
use super::fixtures::{make_request, usage};

#[test]
fn tool_policies_preserve_prompt_history_and_reject_excess_calls() {
    let request = make_request(json!({"reasoning":{"effort":"none"},"tools":[
        {"type":"function","name":"lookup","description":"UNIQUE_TOOL_DECLARATION","parameters":{"type":"object"}},
        {"type":"namespace","name":"code","tools":[{"type":"custom","name":"run"}]}
    ]}));
    let calls = vec![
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
    ];
    assert!(ResponseTrace::build(&request, &calls, usage(), "resp_policy", 1, 2).is_ok());
    let mut required = request.clone();
    required.tool_choice = Some(json!("required"));
    let text = [OutputItem::Text {
        deltas: vec!["OK".into()],
    }];
    assert!(
        render_request_prompt(&required)
            .unwrap()
            .contains("Call at least one tool")
    );
    assert!(ResponseTrace::build(&required, &calls, usage(), "resp_policy", 1, 2).is_ok());
    assert!(ResponseTrace::build(&required, &text, usage(), "resp_policy", 1, 2).is_err());
    assert!(
        ResponseTrace::build_with_terminal(&required, &text, usage(), "resp_policy", 1, 2, true)
            .is_ok()
    );
    let mut forced = request.clone();
    forced.tool_choice = Some(json!({"type":"function", "name":"lookup"}));
    assert!(
        render_request_prompt(&forced)
            .unwrap()
            .contains("Call exactly one function in this response: lookup.")
    );
    assert!(ResponseTrace::build(&forced, &calls[..1], usage(), "resp_policy", 1, 2).is_ok());
    assert!(ResponseTrace::build(&forced, &calls[1..], usage(), "resp_policy", 1, 2).is_err());
    assert!(ResponseTrace::build(&forced, &calls, usage(), "resp_policy", 1, 2).is_err());
    assert!(ResponseTrace::build(&forced, &text, usage(), "resp_policy", 1, 2).is_err());
    assert!(
        ResponseTrace::build_with_terminal(&forced, &text, usage(), "resp_policy", 1, 2, true)
            .is_ok()
    );
    let mut single = request.clone();
    single.parallel_tool_calls = Some(false);
    assert!(
        render_request_prompt(&single)
            .unwrap()
            .contains("Use at most one tool call")
    );
    assert!(ResponseTrace::build(&single, &calls, usage(), "resp_policy", 1, 2).is_err());
    for call in &calls {
        assert!(
            ResponseTrace::build(
                &single,
                std::slice::from_ref(call),
                usage(),
                "resp_policy",
                1,
                2
            )
            .is_ok()
        );
    }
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
    assert!(ResponseTrace::build(&disabled, &calls[..1], usage(), "resp_policy", 1, 2).is_err());
    disabled.input = json!([
        {"role":"user","content":"Look up a value"},
        {"type":"function_call","name":"lookup","call_id":"old","arguments":"{}"},
        {"type":"function_call_output","call_id":"old","output":"EXACT_RESULT"}
    ]);
    let prompt = render_request_prompt(&disabled).unwrap();
    assert!(prompt.contains("<function=lookup>") && prompt.contains("EXACT_RESULT"));
    assert!(!prompt.contains("UNIQUE_TOOL_DECLARATION"));
    let trace = ResponseTrace::build(
        &disabled,
        &[OutputItem::Text {
            deltas: vec!["OK".into()],
        }],
        usage(),
        "resp_policy",
        1,
        2,
    )
    .unwrap();
    assert_eq!(trace.response["tool_choice"], "none");
    assert_eq!(trace.response["tools"], json!(disabled.tools));
    disabled.tools = vec![json!({"type":"custom","name":"bad name"})];
    assert!(disabled.validate().is_err());
}

#[test]
fn allowed_tools_preserves_catalog_and_history_but_gates_new_calls() {
    let request = make_request(json!({
        "tools":[
            {"type":"function","name":"lookup","description":"UNIQUE_LOOKUP_DECLARATION","parameters":{"type":"object"}},
            {"type":"custom","name":"patch"}
        ],
        "tool_choice":{"type":"allowed_tools","mode":"required","tools":[{"type":"custom","name":"patch"}]},
        "input":[
            {"role":"user","content":"Look up a value"},
            {"type":"function_call","name":"lookup","call_id":"old","arguments":"{}"},
            {"type":"function_call_output","call_id":"old","output":"OLD_RESULT"}
        ]
    }));
    request.validate().unwrap();
    validate_live_subset(&request).unwrap();
    let prompt = render_request_prompt(&request).unwrap();
    assert!(prompt.contains("UNIQUE_LOOKUP_DECLARATION"));
    assert!(prompt.contains("<function=lookup>") && prompt.contains("OLD_RESULT"));
    assert!(
        prompt.contains("Only these tools may be called")
            && prompt.contains("Call at least one tool")
    );
    let text = [OutputItem::Text {
        deltas: vec!["OK".into()],
    }];
    assert!(ResponseTrace::build(&request, &text, usage(), "resp_subset", 1, 2).is_err());
    let old_name = [OutputItem::FunctionCall {
        name: "lookup".into(),
        call_id: "new".into(),
        argument_deltas: vec!["{}".into()],
    }];
    assert!(ResponseTrace::build(&request, &old_name, usage(), "resp_subset", 1, 2).is_err());
    let accepted = [OutputItem::FunctionCall {
        name: "patch".into(),
        call_id: "new".into(),
        argument_deltas: vec![json!({"input":"  keep\n\tbytes "}).to_string()],
    }];
    let result = ResponseTrace::build(&request, &accepted, usage(), "resp_subset", 1, 2)
        .unwrap()
        .response;
    assert_eq!(result["tools"], json!(request.tools));
    assert_eq!(result["tool_choice"], json!(request.tool_choice));
    assert_eq!(result["output"][0]["input"], "  keep\n\tbytes ");
    let mut empty = request;
    empty.tools.clear();
    empty.input = json!("Only text");
    empty.tool_choice = Some(json!({"type":"allowed_tools","mode":"auto","tools":[]}));
    assert!(ResponseTrace::build(&empty, &text, usage(), "resp_subset", 1, 2).is_ok());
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
    let trace = ResponseTrace::build(&request, &calls, usage(), "resp_custom", 1, 2).unwrap();
    assert_eq!(trace.response["output"][0]["type"], "custom_tool_call");
    assert_eq!(trace.response["output"][0]["input"], input);
    assert_eq!(trace.response["output"][0]["call_id"], "custom1");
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
