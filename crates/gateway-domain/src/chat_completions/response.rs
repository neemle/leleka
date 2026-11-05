//! The fields of a chat reply that come from the native Responses object.

use serde_json::{Value, json};

pub fn usage(response: &Value) -> Value {
    let u = &response["usage"];
    json!({"prompt_tokens":u["input_tokens"],"completion_tokens":u["output_tokens"],"total_tokens":u["total_tokens"],
        "prompt_tokens_details":{"cached_tokens":u["input_tokens_details"]["cached_tokens"]},
        "completion_tokens_details":{"reasoning_tokens":u["output_tokens_details"]["reasoning_tokens"]}})
}
pub fn call(item: &Value) -> Value {
    json!({"id":item["call_id"],"type":"function","function":{"name":item["name"],"arguments":item["arguments"]}})
}
pub fn finish(response: &Value) -> &'static str {
    if response["status"] == "incomplete" {
        "length"
    } else if response["output"]
        .as_array()
        .is_some_and(|items| items.iter().any(|i| i["type"] == "function_call"))
    {
        "tool_calls"
    } else {
        "stop"
    }
}
pub fn identity(response: &Value, object: &str) -> Value {
    json!({"id":format!("chatcmpl-{}",response["id"].as_str().unwrap_or("unknown")),"object":object,
        "created":response["created_at"],"model":response["model"]})
}
