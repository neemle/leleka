//! Call identity, result gating, parallel history and refusal of bad output.

use crate::harness::{call, function, request};
use serde_json::{Value, json};
use strata_desktop_core::runtime_tools::{ValidatedSegment, prepare};

fn assert_regex_input_is_gated(plan: &strata_desktop_core::runtime_tools::ToolPlan, alias: &str) {
    for raw in ["move 12", "MOVE 12 trailing", "", "MOVE\n12"] {
        assert!(
            plan.policy
                .parse_output(&call(alias, &[("input", raw)]))
                .is_err()
        );
    }
    assert!(
        plan.policy
            .parse_output(&call("run", &[("input", "MOVE 12")]))
            .is_err()
    );
}

#[test]
fn namespaced_custom_regex_restores_exact_identity_and_input() {
    // Independently frozen SHA256("ops/run")[0..24], not obtained from Catalog.
    const ALIAS: &str = "ns_7d2bb0bfd31e620d6d5c9097";
    let req = request(vec![json!({"type":"namespace","name":"ops","tools":[{
        "type":"custom","name":"run","format":{"type":"grammar","syntax":"regex","definition":"[A-Z]+ [0-9]+"}}]})]);
    let plan = prepare(&req).unwrap();
    assert!(plan.prompt.contains(ALIAS));
    let parsed = plan
        .policy
        .parse_output(&call(ALIAS, &[("input", "MOVE 12")]))
        .unwrap();
    let ValidatedSegment::Call(item) = &parsed[0] else {
        panic!("expected custom call");
    };
    assert_eq!(
        item,
        &json!({"type":"custom_tool_call","name":"run","namespace":"ops","input":"MOVE 12"})
    );
    assert_regex_input_is_gated(&plan, ALIAS);

    assert_forced_choice_needs_the_namespace(&req, ALIAS);
}

fn assert_forced_choice_needs_the_namespace(req: &Value, alias: &str) {
    let mut forced = req.clone();
    forced["tool_choice"] = json!({"type":"custom","name":"run","namespace":"ops"});
    let forced_plan = prepare(&forced).unwrap();
    assert!(
        forced_plan
            .policy
            .parse_output(&call(alias, &[("input", "MOVE 12")]))
            .is_ok()
    );
    forced["tool_choice"] = json!({"type":"custom","name":"run"});
    assert!(prepare(&forced).is_err());
}

#[test]
fn exact_call_result_ids_type_and_order_gate_continuation() {
    let mut req = request(vec![function("read")]);
    let prior = json!({"type":"function_call","call_id":"call_fixture","name":"read",
        "arguments":"{\"path\":\"fixture\"}"});
    let result = json!({"type":"function_call_output","call_id":"call_fixture","output":"owned synthetic result"});
    req["input"] =
        json!([{"role":"user","content":"read"},prior,result,{"role":"user","content":"continue"}]);
    let plan = prepare(&req).unwrap();
    assert!(plan.prompt.contains("owned synthetic result"));
    for input in [
        json!([result]),
        json!([result, prior]),
        json!([prior, result, result]),
        json!([prior, prior, result]),
        json!([prior,{"type":"function_call_output","call_id":"call_other","output":"x"}]),
        json!([prior,{"type":"custom_tool_call_output","call_id":"call_fixture","output":"x"}]),
        json!([{"type":"function_call","call_id":"call_fixture","name":"absent","arguments":"{}"},result]),
    ] {
        req["input"] = input;
        assert!(prepare(&req).is_err());
    }
}

#[test]
fn parallel_history_resolves_ids_and_renders_results_in_call_order() {
    let mut req = request(vec![function("read")]);
    req["input"] = json!([
        {"role":"user","content":"read twice"},
        {"type":"function_call","call_id":"call_A","name":"read","arguments":"{\"path\":\"first\"}"},
        {"type":"function_call","call_id":"call_B","name":"read","arguments":"{\"path\":\"second\"}"},
        {"type":"function_call_output","call_id":"call_B","output":"RESULT_B_LITERAL"},
        {"type":"function_call_output","call_id":"call_A","output":"RESULT_A_LITERAL"},
        {"role":"user","content":"continue"}
    ]);
    let prompt = prepare(&req).unwrap().prompt;
    assert!(prompt.find("RESULT_A_LITERAL").unwrap() < prompt.find("RESULT_B_LITERAL").unwrap());
    req["input"][4]["call_id"] = json!("call_B");
    assert!(prepare(&req).is_err());
}

#[test]
fn unknown_incomplete_duplicate_or_late_invalid_call_refuses_entire_output() {
    let plan = prepare(&request(vec![function("read")])).unwrap();
    let valid = call("read", &[("path", "fixture")]);
    for invalid in [
        "<tool_call><function=read><parameter=path>half".to_owned(),
        call("absent", &[]),
        call("read", &[("path", "a"), ("path", "b")]),
        call("read", &[]),
        "</tool_call>".to_owned(),
        "<function=read></function>".to_owned(),
        "<tool_call".to_owned(),
    ] {
        assert!(
            plan.policy
                .parse_output(&format!("visible-looking text\n{valid}\n{invalid}"))
                .is_err()
        );
    }
}
