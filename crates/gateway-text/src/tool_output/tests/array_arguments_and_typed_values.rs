//! Damaged array arguments, calls inside reasoning, and typed values around calls.

use super::{Options, Segment, Value, calls_at_end, calls_of, json, parse_complete, parse_with};

fn todo_tools() -> [Value; 1] {
    [json!({
        "name": "todo",
        "parameters": {"properties": {
            "todos": {"type": "array"},
            "note": {"type": "string"},
            "any": {"type": ["string", "array"]}
        }}
    })]
}

/// The argument `parameter` of a `todo` call written with `value`, and the number of repairs made.
fn read_todo_argument(tools: &[Value], value: &str, parameter: &str) -> (Value, usize) {
    let text =
        format!("<tool_call><function=todo><parameter={parameter}>\n{value}\n</parameter></function></tool_call>");
    let parsed = parse_with(&text, tools, Options::default()).unwrap();
    let repaired = parsed.notes.repaired_arguments;
    (calls_of(parsed.segments).remove(0).1[parameter].clone(), repaired)
}

#[test]
fn damaged_array_arguments_are_read_as_written_but_never_completed_or_pruned() {
    let tools = todo_tools();
    let read = |value: &str, parameter: &str| read_todo_argument(&tools, value, parameter);
    for (value, want) in [
        ("[{'a': 1, 'b': True},]", json!([{"a": 1, "b": true}])),
        ("[1,, 2,]", json!([1, 2])),
        ("[{\"a\": None}]]", json!([{"a": null}])),
        ("\"[{\\\"a\\\": 1}]\"", json!([{"a": 1}])),
        ("\"[1, 2,]\"", json!([1, 2])),
    ] {
        assert_eq!(read(value, "todos"), (want, 1), "{value}");
    }
    // valid JSON is not a repair
    assert_eq!(read("[1, 2]", "todos"), (json!([1, 2]), 0));
    // not repaired, still the text the model wrote: brackets left open, a bare string, a missing colon, an unknown word
    for value in [
        "[{\"a\": 1},",
        "[{\"a\": 1, \"b\"}]",
        "[{\"a\" 1}]",
        "[nope]",
        "[\"unterminated]",
    ] {
        assert_eq!(read(value, "todos"), (json!(value), 0), "{value}");
    }
    // string parameters and unions with a string are untouched
    assert_eq!(read("[1, 2,]", "note"), (json!("[1, 2,]"), 0));
    assert_eq!(read("[1, 2,]", "any"), (json!("[1, 2,]"), 0));
}

#[test]
fn calls_the_reasoning_ends_on_are_calls_and_calls_it_quotes_are_not() {
    let tools = [json!({"name":"read","parameters":{"properties":{"path":{"type":"string"}}}})];
    let call = "<tool_call>\n<function=read>\n<parameter=path>\na.txt\n</parameter>\n</function>\n</tool_call>";
    let at = |text: &str| calls_at_end(text, &tools, Options::default());
    assert_eq!(at(&format!("Plan.\n\n{call}")), Some(7));
    assert_eq!(at(&format!("{call}\n{call}")), Some(0));
    // the call is not the last thing, is in a fence or in inline code, is mid-line, or names an undeclared tool
    assert_eq!(at(&format!("{call}\nthen more thinking")), None);
    assert_eq!(at(&format!("```\n{call}\n```")), None);
    assert_eq!(at(&format!("a `quote {call}")), None);
    assert_eq!(at(&format!("so I write {call}")), None);
    assert_eq!(at(&call.replace("read", "format_disk")), None);
    // a quoted call earlier does not hide the real one at the end
    let after_quote = format!("```\n{call}\n```\nNow for real:\n{call}");
    assert_eq!(at(&after_quote), Some(after_quote.len() - call.len()));
}

#[test]
fn parses_typed_values_and_preserves_text_around_calls() {
    let tools =
        [json!({"name":"lookup","parameters":{"properties":{"n":{"type":"integer"},"term":{"type":"string"}}}})];
    let output = "Let me check.\n\n<tool_call>\n<function=lookup>\n<parameter=n>\n12\n</parameter>\n\
        <parameter=term>\n12\n</parameter>\n</function>\n</tool_call>\nanswer";
    assert_eq!(
        parse_complete(output, &tools).unwrap(),
        vec![
            Segment::Text("Let me check.".into()),
            Segment::Call {
                name: "lookup".into(),
                arguments: json!({"n":12,"term":"12"})
            },
            Segment::Text("answer".into()),
        ]
    );
}
