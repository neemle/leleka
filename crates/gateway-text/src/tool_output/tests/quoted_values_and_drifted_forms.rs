//! Quoted calls inside values and the drifted forms read with recovery.

use super::{
    BODY, Incremental, ON, Parsed, Segment, Value, call, json, parse_complete, parse_with, read_on, write_tools,
};

const QUOTED_CALL: &str =
    "<tool_call>\n<function=write>\n<parameter=path>\nx.txt\n</parameter>\n</function>\n</tool_call>";
const OUTER_CALL_HEAD: &str =
    "<tool_call>\n<function=write>\n<parameter=path>\np.txt\n</parameter>\n<parameter=content>\n";

fn path_content_tools() -> [Value; 1] {
    [json!({"name":"write","parameters":{"properties":{"path":{"type":"string"},"content":{"type":"string"}}}})]
}

fn assert_quoted_call_stays_in_the_value(tools: &[Value]) {
    let content = format!("transcript:\n{QUOTED_CALL}\nafter");
    let whole = format!("{OUTER_CALL_HEAD}{content}\n</parameter>\n</function>\n</tool_call>");
    assert_eq!(
        parse_complete(&whole, tools).unwrap(),
        vec![Segment::Call {
            name: "write".into(),
            arguments: json!({"path":"p.txt","content":content})
        }]
    );
}

#[test]
fn a_quoted_call_in_a_value_does_not_end_the_value_and_a_cut_outer_call_is_not_published() {
    let tools = path_content_tools();
    assert_quoted_call_stays_in_the_value(&tools);
    // the outer call was cut (token limit) right after the quoted one: the quoted call's closers must not end the
    // value, or a truncated write would be published as a whole call
    let cut = format!("{OUTER_CALL_HEAD}transcript:\n{QUOTED_CALL}");
    assert!(parse_complete(&cut, &tools).is_err());
    let mut parser = Incremental::new(&tools);
    assert_eq!(parser.feed(&cut).unwrap(), vec![]);
    assert!(parser.finish().is_err());
    // a parameter written twice stays refused, not merged into one argument
    let twice = concat!(
        "<tool_call><function=write><parameter=content>a\n</parameter>\n",
        "<parameter=content>\nb</parameter></function></tool_call>"
    );
    assert!(
        parse_complete(twice, &tools)
            .unwrap_err()
            .contains("duplicate tool parameter: content")
    );
}

/// Drifted ways of writing the `write` call of `BODY`, each with a label.
fn drifted_forms() -> Vec<(&'static str, String)> {
    vec![
        ("parameter as opener", format!("<tool_call>\n<parameter=write>\n{BODY}\n</tool_call>")),
        (
            "json in the wrapper",
            concat!(
                "<tool_call>\n{\"name\": \"write\", ",
                "\"arguments\": {\"path\": \"a.md\", \"content\": \"hi\"}}\n</tool_call>"
            )
            .to_owned(),
        ),
        (
            "json in a fence",
            concat!(
                "<tool_call>\n```json\n{\"name\": \"write\", ",
                "\"arguments\": \"{\\\"path\\\": \\\"a.md\\\", \\\"content\\\": \\\"hi\\\"}\"}\n```\n</tool_call>"
            )
            .to_owned(),
        ),
        ("= opener", format!("<tool_call>\n<=write>\n{BODY}\n</tool_call>")),
        ("function colon", format!("<tool_call>\n<function:write>\n{BODY}\n</tool_call>")),
        ("function space equals", format!("<tool_call>\n<function =write>\n{BODY}\n</tool_call>")),
        ("bare name", format!("<tool_call>\n<write>\n{BODY}\n</tool_call>")),
        ("bare function", format!("<function=write>\n{BODY}")),
        ("bare function then a stray closer", format!("<function=write>\n{BODY}\n</tool_call>")),
    ]
}

fn assert_drifted_forms_are_calls_with_recovery(tools: &[Value]) {
    let want = || call("write", json!({"path":"a.md","content":"hi"}));
    for (label, text) in drifted_forms() {
        let plain = parse_complete(&text, tools);
        assert!(plain.is_err() || label.starts_with("bare function"), "{label} is no call without recovery");
        assert_eq!(read_on(tools, &text), vec![want()], "{label}");
    }
    // text around a bare call, and the same text without recovery is just text
    let around = format!("Writing it now.\n\n<function=write>\n{BODY}\nDone.");
    assert_eq!(
        read_on(tools, &around),
        vec![Segment::Text("Writing it now.".into()), want(), Segment::Text("Done.".into())]
    );
    assert_eq!(parse_complete(&around, tools).unwrap(), vec![Segment::Text(around.clone())]);
}

/// A batch in one wrapper, the second opened as <function= or as <parameter=NAME>.
fn assert_batch_second_opener_recovers(tools: &[Value]) {
    let second = BODY.replace("a.md", "b.md");
    for opener in ["<function=write>", "<parameter=write>"] {
        let batch = format!("<tool_call>\n<function=write>\n{BODY}\n{opener}\n{second}\n</tool_call>");
        assert!(parse_complete(&batch, tools).is_err());
        assert_eq!(
            read_on(tools, &batch),
            vec![
                call("write", json!({"path":"a.md","content":"hi"})),
                call("write", json!({"path":"b.md","content":"hi"}))
            ],
            "{opener}"
        );
    }
}

#[test]
fn drifted_forms_are_calls_only_with_recovery_and_only_for_declared_tools() {
    let tools = write_tools();
    assert_drifted_forms_are_calls_with_recovery(&tools);
    assert_batch_second_opener_recovers(&tools);
    // never an undeclared tool, in any form
    for text in [
        format!("<tool_call>\n<parameter=format_disk>\n{BODY}\n</tool_call>"),
        format!("<tool_call>\n<format_disk>\n{BODY}\n</tool_call>"),
        format!("<function=format_disk>\n{BODY}"),
        "<tool_call>\n{\"name\": \"format_disk\", \"arguments\": {}}\n</tool_call>".to_owned(),
    ] {
        let read = parse_with(&text, &tools, ON);
        let only_text = |read: Parsed| read.segments.iter().all(|segment| matches!(segment, Segment::Text(_)));
        assert!(read.is_err() || only_text(read.unwrap()), "{text:?}");
    }
}
