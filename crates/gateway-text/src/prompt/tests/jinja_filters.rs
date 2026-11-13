//! Tests of the `tojson` and `trim` filters and of object key order (moved out of `tests.rs` by STRA-338 size6).

use super::{BTreeMap, ChatInput, Json, Renderer, Value, pinned};

#[test]
fn tojson_matches_python_json_dumps() {
    let renderer = Renderer::new("{{ value | tojson }}").unwrap();
    let render = |json: &str| {
        let value: Json = serde_json::from_str(json).unwrap();
        let mut context = BTreeMap::new();
        context.insert("value", Value::from_serialize(&value));
        renderer.env.get_template("chat").unwrap().render(&context).unwrap()
    };
    assert_eq!(
        render(r#"{"b": 1, "a": [1.0, 2.5, "x\ny"], "c": null, "d": true}"#),
        r#"{"b": 1, "a": [1.0, 2.5, "x\ny"], "c": null, "d": true}"#
    );
    assert_eq!(
        render(r#"["é", "\u0001", "\u007f", "😀", "\u2028"]"#),
        "[\"é\", \"\\u0001\", \"\u{7f}\", \"😀\", \"\u{2028}\"]"
    );
    assert_eq!(
        render("[1e16, 1e15, 1.5e-5, 0.0001, 123456789012345680000.0, -0.0, 100.0]"),
        "[1e+16, 1000000000000000.0, 1.5e-05, 0.0001, 1.2345678901234568e+20, -0.0, 100.0]"
    );
    assert_eq!(render("[18446744073709551615, -9223372036854775808]"), "[18446744073709551615, -9223372036854775808]");
}

#[test]
fn trim_is_pythons_strip() {
    let renderer = Renderer::new("[{{ value | trim }}]").unwrap();
    let render = |text: &str| {
        let mut context = BTreeMap::new();
        context.insert("value", Value::from(text));
        renderer.env.get_template("chat").unwrap().render(&context).unwrap()
    };
    // U+001C..U+001F are whitespace to Python's str.strip() but not to Unicode White_Space
    assert_eq!(render("\u{1c}\u{1f} a b \u{a0}\u{3000}\n"), "[a b]");
}

#[test]
fn objects_keep_the_order_they_were_written_in() {
    let tools: Vec<Json> =
        serde_json::from_str(r#"[{"type":"function","function":{"name":"f","parameters":{"z":1,"a":{"y":2,"b":3}}}}]"#)
            .unwrap();
    let out = pinned()
        .render(&ChatInput {
            messages: &[Json::object([("role", Json::str("user")), ("content", Json::str("x"))])],
            tools: Some(&tools),
            add_generation_prompt: true,
            kwargs: vec![("enable_thinking", Json::Bool(false))],
        })
        .unwrap();
    assert!(
        out.contains(
            r#"{"type": "function", "function": {"name": "f", "parameters": {"z": 1, "a": {"y": 2, "b": 3}}}}"#
        ),
        "{out}"
    );
}
