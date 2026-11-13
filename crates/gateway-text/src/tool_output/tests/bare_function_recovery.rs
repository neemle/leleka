//! Bare functions at a line start, recovery of open brackets, and the default reading.

use super::{BODY, ON, Options, Segment, call, calls_of, json, parse_complete, parse_with, read_on, write_tools};

/// The same bare call written as text in contexts where it is not a call.
fn bare_function_texts(bare: &str) -> Vec<String> {
    vec![
        format!("```\n{bare}\n```"),
        format!("~~~\n{bare}\n~~~"),
        format!("the opener `{bare}"),
        format!("so I call it with {bare}"),
        "A call starts with <function=write> in the template.".to_owned(),
        "<function=write".to_owned(),
    ]
}

#[test]
fn a_bare_function_is_a_call_only_at_a_line_start_outside_code() {
    let tools = write_tools();
    let bare = format!("<function=write>\n{BODY}");
    for text in bare_function_texts(&bare) {
        assert_eq!(read_on(&tools, &text), vec![Segment::Text(text.clone())], "{text:?}");
    }
    // after a closed fence and after a blank line it is a call again
    let text = format!("```\nx\n```\nnow:\n{bare}");
    assert_eq!(
        read_on(&tools, &text),
        vec![
            Segment::Text("```\nx\n```\nnow:".into()),
            call("write", json!({"path":"a.md","content":"hi"}))
        ]
    );
    // two bare calls in a row
    let two = format!("{bare}\n\n{}", bare.replace("a.md", "b.md"));
    assert_eq!(
        read_on(&tools, &two),
        vec![
            call("write", json!({"path":"a.md","content":"hi"})),
            call("write", json!({"path":"b.md","content":"hi"}))
        ]
    );
}

#[test]
fn recovery_repairs_open_brackets_and_bare_strings_that_the_default_leaves_alone() {
    let tools = write_tools();
    let stray = "[{\"content\": \"a\", \"status\": \"pending\", \"in_progress\", \"done\": false}]";
    let cut = "[{\"content\": \"a\", \"status\": \"pending\"},";
    let text = |value: &str| {
        format!("<tool_call><function=todo><parameter=todos>\n{value}\n</parameter></function></tool_call>")
    };
    let todos = |segments: Vec<Segment>| calls_of(segments).remove(0).1["todos"].clone();
    assert_eq!(todos(parse_complete(&text(stray), &tools).unwrap()), json!(stray));
    assert_eq!(todos(parse_complete(&text(cut), &tools).unwrap()), json!(cut));
    assert_eq!(
        todos(read_on(&tools, &text(stray))),
        json!([{"content": "a", "status": "pending", "done": false}])
    );
    assert_eq!(
        todos(read_on(&tools, &text(cut))),
        json!([{"content": "a", "status": "pending"}])
    );
    let notes = parse_with(&text(cut), &tools, ON).unwrap().notes;
    assert_eq!(notes.repaired_arguments, 1);
}

#[test]
fn the_default_reading_is_the_same_with_the_option_off() {
    // every shape of the step-3 tests, read with recovery off, is unchanged by the existence of the option
    let tools = write_tools();
    let off = Options {
        natural_stop: true,
        recovery: false,
    };
    for text in [
        "<tool_call>\n{\"name\": \"write\", \"arguments\": {}}\n</tool_call>".to_owned(),
        format!("<tool_call>\n<parameter=write>\n{BODY}\n</tool_call>"),
    ] {
        assert!(parse_with(&text, &tools, off).is_err());
    }
    let around = format!("text\n<function=write>\n{BODY}");
    assert_eq!(
        parse_with(&around, &tools, off).unwrap().segments,
        vec![Segment::Text(around)]
    );
}
