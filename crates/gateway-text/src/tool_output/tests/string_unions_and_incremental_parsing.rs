//! String type unions, unpublished calls, and the incremental parser.

use super::{Incremental, Segment, Value, json, parse_complete};

/// Feeds `text` to the incremental parser one character at a time.
fn stream_chars(tools: &[Value], text: &str) -> Vec<Segment> {
    let mut parser = Incremental::new(tools);
    let mut streamed = Vec::new();
    for ch in text.chars() {
        streamed.extend(parser.feed(&ch.to_string()).unwrap());
    }
    streamed.extend(parser.finish().unwrap());
    streamed
}

fn assert_union_case(types: Value, raw: &str, expected: Value) {
    let tools = [json!({"name":"lookup","parameters":{"properties":{"value":{"type":types}}}})];
    let text = format!("<tool_call><function=lookup><parameter=value>{raw}</parameter></function></tool_call>");
    let expected = vec![Segment::Call {
        name: "lookup".into(),
        arguments: json!({"value":expected}),
    }];
    assert_eq!(parse_complete(&text, &tools).unwrap(), expected, "{types}: {raw}");
    assert_eq!(stream_chars(&tools, &text), expected, "stream {types}: {raw}");
}

#[test]
fn string_type_unions_preserve_raw_text_and_decode_declared_json_types() {
    for (types, raw, expected) in [
        (json!(["string", "null"]), "123", json!("123")),
        (json!(["null", "string"]), "false", json!("false")),
        (json!(["string", "null"]), "{}", json!("{}")),
        (json!(["string", "null"]), "[]", json!("[]")),
        (json!(["string", "null"]), "null", Value::Null),
        (json!(["string", "null"]), "\"123\"", json!("\"123\"")),
        (json!(["string", "null"]), " 123 ", json!(" 123 ")),
        (json!(["string", "integer"]), "12", json!(12)),
        (json!(["string", "integer"]), "1.5", json!("1.5")),
        (json!(["string", "integer"]), "1.0", json!(1.0)),
        (json!(["string", "number"]), "1.5", json!(1.5)),
        (json!(["string", "boolean"]), "false", json!(false)),
        (json!(["string", "object"]), "{}", json!({})),
        (json!(["string", "array"]), "[]", json!([])),
        (json!(["string"]), "null", json!("null")),
        (json!("string"), "null", json!("null")),
        (json!("string"), "\"x\"", json!("\"x\"")),
        (json!(["integer", "null"]), "12", json!(12)),
    ] {
        assert_union_case(types, raw, expected);
    }
}

#[test]
fn python_literals_are_read_for_parameters_that_cannot_be_strings() {
    for (types, raw, expected) in [
        (json!("boolean"), "True", json!(true)),
        (json!("boolean"), "False", json!(false)),
        (json!(["boolean", "null"]), "None", Value::Null),
        (json!(["string", "boolean"]), "True", json!("True")),
        (json!("string"), "None", json!("None")),
        (json!("integer"), "True", json!("True")),
    ] {
        assert_union_case(types, raw, expected);
    }
}

#[test]
fn incomplete_or_undeclared_calls_are_never_published() {
    let tools = [json!({"name":"write","parameters":{"properties":{}}})];
    assert!(parse_complete("<tool_call><function=write><parameter=path>half", &tools).is_err());
    assert!(parse_complete("<tool_call><function=other></function></tool_call>", &tools).is_err());
    assert!(parse_complete("<tool_call><function=write></function>", &tools).is_err());
}

const NESTED_OUTPUT_HEAD: &str = "First.\n\n<tool_call>\n<function=write>\n<parameter=content>\n";
const NESTED_OUTPUT_TAIL: &str = "\n</parameter>\n</function>\n</tool_call>\nDone.";

fn text_segment(segment: &Segment) -> Option<&String> {
    match segment {
        Segment::Text(value) => Some(value),
        _ => None,
    }
}

fn call_arguments(segment: &Segment) -> Option<&Value> {
    match segment {
        Segment::Call { arguments, .. } => Some(arguments),
        _ => None,
    }
}

#[test]
fn incremental_parser_holds_partial_markers_and_nested_tag_examples() {
    let content = "Close with </parameter> and </tool_call>.\n<parameter=x>\nexample\n</parameter>\nend";
    let output = format!("{NESTED_OUTPUT_HEAD}{content}{NESTED_OUTPUT_TAIL}");
    let tools = [json!({"name":"write","parameters":{"properties":{"content":{"type":"string"}}}})];
    let segments = stream_chars(&tools, &output);
    let text = segments.iter().filter_map(text_segment).map(String::as_str).collect::<String>();
    let calls = segments.iter().filter_map(call_arguments).collect::<Vec<_>>();
    assert_eq!(text, "First.Done.");
    assert_eq!(calls, vec![&json!({"content":content})]);
    assert!(segments.iter().filter_map(text_segment).all(|text| !text.contains("<tool_")));
    let mut cut = Incremental::new(&tools);
    cut.feed("<tool_call><function=write><parameter=content>half").unwrap();
    assert!(cut.finish().is_err());
}
