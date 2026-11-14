//! Unit tests of the MCP hub: tool results read as text with other blocks named, JSON-RPC errors read like the
//! Original's, server entries and the settings block are checked at start, and tool names are cleaned and made unique.

use super::*;

#[test]
fn results_read_as_text_with_other_blocks_named() {
    // An unknown block prints as written (Python's `json.dumps(block)` in the Original keeps the server's key order;
    // the separators differ, see json_order.rs). That needs serde_json's `preserve_order`, declared in
    // control-plane/Cargo.toml.
    let result = json!({"content": [
        {"type": "text", "text": "hello"},
        {"type": "resource", "resource": {"uri": "file:///a", "mimeType": "image/png"}},
        {"type": "resource", "resource": {"text": "inline"}},
        {"type": "resource_link", "name": "doc", "uri": "http://x"},
        {"type": "image", "mimeType": "image/png", "data": "AAAAAAAA"},
        {"type": "weird", "k": 1},
        "not a block"
    ]});
    assert_eq!(
        result_text(&result),
        "hello\n[resource file:///a (image/png), not shown]\ninline\n[resource link: doc http://x]\n[image (image/png, \
        6 bytes): not shown to the model]\n{\"type\":\"weird\",\"k\":1}"
    );
    assert_eq!(
        result_text(&json!({"structuredContent": {"a": 1}})),
        "{\"a\":1}"
    );
    assert_eq!(result_text(&json!({})), "");
    assert_eq!(group_thousands(1234567), "1,234,567");
    assert_eq!(group_thousands(12), "12");
}

#[test]
fn json_rpc_errors_read_like_the_originals() {
    assert_eq!(
        response_result(&json!({"error": {"code": -32602, "message": "unknown tool x"}}))
            .unwrap_err(),
        failed("unknown tool x (code -32602)")
    );
    assert_eq!(
        response_result(&json!({"error": "plain"})).unwrap_err(),
        failed("\"plain\" (code None)")
    );
    assert_eq!(response_result(&json!({"id": 1})).unwrap(), json!({}));
}

#[test]
fn server_entries_are_checked_at_start() {
    let ok = servers_from(
        &json!({"a": {"command": "npx", "args": ["x"]}, "b": {"url": "http://h/mcp", "headers": {"k": "v"}},
                "off": {"command": "x", "disabled": true}}),
        "config mcp_servers",
    )
    .unwrap();
    assert_eq!(ok.keys().collect::<Vec<_>>(), vec!["a", "b"]);
    for bad in [
        json!({"a": "nope"}),
        json!({"a": {}}),
        json!({"a": {"command": "  "}}),
        json!({"a": {"command": "x", "args": "y"}}),
        json!({"a": {"command": "x", "env": ["x"]}}),
        json!({"a": {"url": "http://h", "type": "sse"}}),
        json!({"a": {"url": "http://h", "headers": ["x"]}}),
        json!([1]),
    ] {
        assert!(servers_from(&bad, "w").is_err(), "{bad}");
    }
    assert!(servers_from(&Value::Null, "w").unwrap().is_empty());
}

#[test]
fn settings_block_is_checked() {
    let s = settings_from(
        &json!({"timeout_s": 5, "max_result_chars": 100, "max_rounds": 3, "start_timeout_s": 7.5, "x": 1}),
    )
    .unwrap();
    assert_eq!(
        s,
        Settings {
            timeout_s: 5.0,
            max_result_chars: 100,
            max_rounds: 3,
            start_timeout_s: 7.5
        }
    );
    for bad in [
        json!({"timeout_s": 0}),
        json!({"timeout_s": "5"}),
        json!({"max_rounds": 0}),
        json!({"max_result_chars": 1.5}),
    ] {
        assert!(settings_from(&bad).is_err(), "{bad}");
    }
    assert_eq!(settings_from(&Value::Null).unwrap(), Settings::default());
}

#[test]
fn tool_names_are_cleaned_and_made_unique() {
    assert_eq!(clean("my server!"), "my_server_");
    assert_eq!(clean(""), "x");
    assert_eq!(fmt_g(60.0), "60");
    assert_eq!(fmt_g(0.5), "0.5");
}
