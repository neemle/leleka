//! Key order of the JSON the native adapter turns into prompt text and into the arguments string it hands to a client.
//!
//! The Python Original keeps the order objects were written in (`json.loads`, `tojson` with `sort_keys=False`), so a
//! replayed tool call lists its `<parameter=...>` blocks in the client's order and a call the model wrote comes back
//! with its arguments in the model's order. That needs serde_json's `preserve_order`, which this crate declares itself:
//! a build of this crate alone (`cargo build -p leleka-engine-host`) used to sort the keys, while a build next to
//! `leleka-control-plane` (which pulled the feature in through `leleka-harmony`) did not.
use serde_json::{Value, json};
use leleka_engine_host::runtime_tools::{ValidatedSegment, prepare};

fn function() -> Value {
    json!({"type":"function","name":"read","parameters":{
        "type":"object","properties":{"zeta":{"type":"string"},"alpha":{"type":"string"}},
        "required":["zeta","alpha"],"additionalProperties":false}})
}

#[test]
fn serde_json_keeps_insertion_order_in_this_build() {
    let text = r#"{"zeta":1,"alpha":{"y":[{"d":1,"c":2}],"b":null}}"#;
    let value: Value = serde_json::from_str(text).unwrap();
    assert_eq!(
        value.to_string(),
        text,
        "serde_json lost insertion order: is `preserve_order` still declared in desktop-core/Cargo.toml?"
    );
}

#[test]
fn replayed_call_arguments_keep_the_order_the_client_wrote() {
    let req = json!({"model":"native_fixture","max_output_tokens":64,"tools":[function()],"input":[
        {"role":"user","content":"read"},
        {"type":"function_call","call_id":"call_1","name":"read",
            "arguments":"{\"zeta\":\"1\",\"alpha\":\"2\"}"},
        {"type":"function_call_output","call_id":"call_1","output":"done"},
        {"role":"user","content":"continue"}
    ]});
    let prompt = prepare(&req).unwrap().prompt;
    let expected = concat!(
        "<tool_call>\n<function=read>\n<parameter=zeta>\n1\n</parameter>\n",
        "<parameter=alpha>\n2\n</parameter>\n</function>\n</tool_call>"
    );
    assert!(prompt.contains(expected), "{prompt}");
}

#[test]
fn a_call_the_model_wrote_returns_its_arguments_in_the_model_order() {
    let plan = prepare(
        &json!({"model":"native_fixture","input":"x","max_output_tokens":64,"tools":[function()]}),
    )
    .unwrap();
    let text = concat!(
        "<tool_call><function=read><parameter=zeta>1</parameter>",
        "<parameter=alpha>2</parameter></function></tool_call>"
    );
    let segments = plan.policy.parse_output(text).unwrap();
    let ValidatedSegment::Call(item) = &segments[0] else {
        panic!("expected a call");
    };
    assert_eq!(item["arguments"], r#"{"zeta":"1","alpha":"2"}"#);
}
