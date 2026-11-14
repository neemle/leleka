//! Key order of the JSON text the model reads.
//!
//! `serde_json::Value` has two behaviours that the `preserve_order` Cargo feature switches between for the whole build:
//! without it every object is a `BTreeMap` (keys sorted), with it an `IndexMap` (keys in the order they were parsed or
//! inserted). Cargo unifies features across the dependency graph, so a crate that merely depends on `serde_json` cannot
//! tell which one it gets: `leleka-harmony` enabled `preserve_order` on 2026-10-14 (its Harmony renderer prints tool
//! schemas in the order the client wrote them), and from then on every `Value` in `leleka-api` kept insertion order
//! while the same code in a build without that crate sorted. The error `tool_result` wrapper in `messages.rs` changed
//! its bytes that way without a line of it changing.
//!
//! The rule now, per kind of text the model (or a cache key) is made of:
//!
//! * **Client or model order** (the Original is Python: `json.loads` keeps the order, `tojson` is `sort_keys=False`,
//!   and so are `json.dumps(schema)` for `text.format` and `json.dumps(block)` for an MCP result): tool-call argument
//!   objects re-rendered as `<parameter=...>` blocks, tool schemas in the prompt, `text.format` schemas, MCP result
//!   blocks, the arguments string handed back to a client. This needs `preserve_order`, so `leleka-control-plane` and
//!   `leleka-engine-host` declare it themselves in their `Cargo.toml` and the tests below fail if it is ever off.
//! * **Sorted** (the text is a Leleka format that the Python oracle `scripts/smoke-messages.py` writes with
//!   `sort_keys=True`): the Messages error `tool_result` wrapper. Built by [`to_string_sorted`], which does not depend
//!   on the feature.
use serde_json::{Map, Value};

/// Compact JSON text with every object's keys sorted by Unicode code point, whatever `preserve_order` says.
///
/// Equal to Python's `json.dumps(value, ensure_ascii=False, separators=(",", ":"), sort_keys=True)` (Rust compares
/// `str` by UTF-8 bytes, which orders code points as Python does).
pub fn to_string_sorted(value: &Value) -> String {
    sorted(value).to_string()
}

/// The same value with each object rebuilt by inserting its keys in sorted order: sorted in a `BTreeMap` build, and in
/// an `IndexMap` build because insertion order is the order.
fn sorted(value: &Value) -> Value {
    match value {
        Value::Array(items) => Value::Array(items.iter().map(sorted).collect()),
        Value::Object(fields) => {
            let mut keys: Vec<&String> = fields.keys().collect();
            keys.sort();
            let mut out = Map::with_capacity(fields.len());
            for key in keys {
                out.insert(key.clone(), sorted(&fields[key]));
            }
            Value::Object(out)
        }
        other => other.clone(),
    }
}

/// The text of a Messages `tool_result` with `is_error: true`: the local template has text tool outputs and no error
/// bit, so the bit and the exact content travel together as `{"content":<text>,"is_error":true}` (keys sorted,
/// compact).
pub fn error_result_text(content: &str) -> String {
    to_string_sorted(&serde_json::json!({"is_error": true, "content": content}))
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    /// Guard: the build keeps `serde_json` objects in insertion order (`preserve_order`). Everything in the first group
    /// of the module documentation relies on it; if this fails, the feature was dropped from `control-plane/Cargo.toml`
    /// and from every crate that used to enable it, and the prompt bytes of tool calls, tool schemas and MCP results
    /// changed.
    #[test]
    fn objects_keep_insertion_order_in_this_build() {
        let text = r#"{"z":1,"a":{"y":[{"d":1,"c":2}],"b":null},"m":"x"}"#;
        let value: Value = serde_json::from_str(text).unwrap();
        assert_eq!(
            value.to_string(),
            text,
            "serde_json lost insertion order: is `preserve_order` still enabled?"
        );
        let mut built = json!({});
        built["b"] = json!(1);
        built["a"] = json!(2);
        assert_eq!(built.to_string(), r#"{"b":1,"a":2}"#);
        assert_eq!(
            json!({"is_error": true, "content": "x"}).to_string(),
            r#"{"is_error":true,"content":"x"}"#
        );
    }

    #[test]
    fn sorted_text_is_the_same_with_or_without_preserve_order() {
        let value: Value =
            serde_json::from_str(r#"{"z":1,"é":0,"a":{"y":[{"d":1,"c":2}],"B":null},"m":"x"}"#)
                .unwrap();
        assert_eq!(
            to_string_sorted(&value),
            r#"{"a":{"B":null,"y":[{"c":2,"d":1}]},"m":"x","z":1,"é":0}"#
        );
        // the helper must not touch the order of arrays
        assert_eq!(to_string_sorted(&json!([3, 1, 2])), "[3,1,2]");
    }

    #[test]
    fn error_result_wrapper_bytes() {
        // what `json.dumps({"content": text, "is_error": True}, ensure_ascii=False, separators=(",", ":"),
        // sort_keys=True)` writes
        assert_eq!(
            error_result_text("failure 🌍\n\"quote\" \\ path\u{0000}"),
            r#"{"content":"failure 🌍\n\"quote\" \\ path\u0000","is_error":true}"#
        );
        assert_eq!(error_result_text(""), r#"{"content":"","is_error":true}"#);
    }
}
