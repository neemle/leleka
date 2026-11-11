//! Declaration, request, call and event builders of the native tool tests.

use serde_json::{Value, json};

pub(super) fn function(name: &str) -> Value {
    json!({"type":"function","name":name,"parameters":{
        "type":"object","properties":{"path":{"type":"string"}},
        "required":["path"],"additionalProperties":false}})
}

pub(super) fn request(tools: Vec<Value>) -> Value {
    json!({"model":"native_fixture","input":"Read the synthetic fixture.",
        "max_output_tokens":64,"tools":tools})
}

pub(super) fn call(name: &str, parameters: &[(&str, &str)]) -> String {
    let mut raw = format!("<tool_call><function={name}>");
    for (key, value) in parameters {
        raw.push_str(&format!("<parameter={key}>{value}</parameter>"));
    }
    raw.push_str("</function></tool_call>");
    raw
}
