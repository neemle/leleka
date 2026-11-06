//! String type unions, unpublished calls, and the incremental parser.

#[allow(unused_imports)]
use super::*;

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
        let tools = [json!({"name":"lookup","parameters":{"properties":{"value":{"type":types}}}})];
        let text = format!("<tool_call><function=lookup><parameter=value>{raw}</parameter></function></tool_call>");
        let expected = vec![Segment::Call {
            name: "lookup".into(),
            arguments: json!({"value":expected}),
        }];
        assert_eq!(parse_complete(&text, &tools).unwrap(), expected, "{types}: {raw}");
        let mut parser = Incremental::new(&tools);
        let mut streamed = Vec::new();
        for ch in text.chars() {
            streamed.extend(parser.feed(&ch.to_string()).unwrap());
        }
        streamed.extend(parser.finish().unwrap());
        assert_eq!(streamed, expected, "stream {types}: {raw}");
    }
}

#[test]
fn incomplete_or_undeclared_calls_are_never_published() {
    let tools = [json!({"name":"write","parameters":{"properties":{}}})];
    assert!(parse_complete("<tool_call><function=write><parameter=path>half", &tools).is_err());
    assert!(parse_complete("<tool_call><function=other></function></tool_call>", &tools).is_err());
    assert!(parse_complete("<tool_call><function=write></function>", &tools).is_err());
}

#[test]
fn incremental_parser_holds_partial_markers_and_nested_tag_examples() {
    let content = "Close with </parameter> and </tool_call>.\n<parameter=x>\nexample\n</parameter>\nend";
    let output = format!(
        "First.\n\n<tool_call>\n<function=write>\n<parameter=content>\n{content}\n</parameter>\n</function>\n</tool_call>\nDone."
    );
    let tools = [json!({"name":"write","parameters":{"properties":{"content":{"type":"string"}}}})];
    let mut parser = Incremental::new(&tools);
    let mut segments = Vec::new();
    for ch in output.chars() {
        segments.extend(parser.feed(&ch.to_string()).unwrap());
    }
    segments.extend(parser.finish().unwrap());
    let text = segments
        .iter()
        .filter_map(|segment| match segment {
            Segment::Text(value) => Some(value.as_str()),
            _ => None,
        })
        .collect::<String>();
    let calls = segments
        .iter()
        .filter_map(|segment| match segment {
            Segment::Call { arguments, .. } => Some(arguments),
            _ => None,
        })
        .collect::<Vec<_>>();
    assert_eq!(text, "First.Done.");
    assert_eq!(calls, vec![&json!({"content":content})]);
    assert!(
        segments
            .iter()
            .filter_map(|segment| match segment {
                Segment::Text(value) => Some(value),
                _ => None,
            })
            .all(|text| !text.contains("<tool_"))
    );
    let mut cut = Incremental::new(&tools);
    cut.feed("<tool_call><function=write><parameter=content>half").unwrap();
    assert!(cut.finish().is_err());
}
