//! Quoted calls inside values and the drifted forms read with recovery.

#[allow(unused_imports)]
use super::*;

#[test]
fn a_quoted_call_in_a_value_does_not_end_the_value_and_a_cut_outer_call_is_not_published() {
    let tools =
        [json!({"name":"write","parameters":{"properties":{"path":{"type":"string"},"content":{"type":"string"}}}})];
    let quoted = "<tool_call>\n<function=write>\n<parameter=path>\nx.txt\n</parameter>\n</function>\n</tool_call>";
    let content = format!("transcript:\n{quoted}\nafter");
    let call = |tail: &str| {
        format!(
            "<tool_call>\n<function=write>\n<parameter=path>\np.txt\n</parameter>\n<parameter=content>\n{content}{tail}"
        )
    };
    let whole = call("\n</parameter>\n</function>\n</tool_call>");
    assert_eq!(
        parse_complete(&whole, &tools).unwrap(),
        vec![Segment::Call {
            name: "write".into(),
            arguments: json!({"path":"p.txt","content":content})
        }]
    );
    // the outer call was cut (token limit) right after the quoted one: the quoted call's closers must not end the value,
    // or a truncated write would be published as a whole call
    let cut = format!(
        "<tool_call>\n<function=write>\n<parameter=path>\np.txt\n</parameter>\n<parameter=content>\ntranscript:\n{quoted}"
    );
    assert!(parse_complete(&cut, &tools).is_err());
    let mut parser = Incremental::new(&tools);
    assert_eq!(parser.feed(&cut).unwrap(), vec![]);
    assert!(parser.finish().is_err());
    // a parameter written twice stays refused, not merged into one argument
    let twice = "<tool_call><function=write><parameter=content>a\n</parameter>\n<parameter=content>\nb</parameter></function></tool_call>";
    assert!(
        parse_complete(twice, &tools)
            .unwrap_err()
            .contains("duplicate tool parameter: content")
    );
}

#[test]
fn drifted_forms_are_calls_only_with_recovery_and_only_for_declared_tools() {
    let tools = write_tools();
    let want = || call("write", json!({"path":"a.md","content":"hi"}));
    for (label, text) in [
        ("parameter as opener", format!("<tool_call>\n<parameter=write>\n{BODY}\n</tool_call>")),
        ("json in the wrapper", "<tool_call>\n{\"name\": \"write\", \"arguments\": {\"path\": \"a.md\", \"content\": \"hi\"}}\n</tool_call>".to_owned()),
        ("json in a fence", "<tool_call>\n```json\n{\"name\": \"write\", \"arguments\": \"{\\\"path\\\": \\\"a.md\\\", \\\"content\\\": \\\"hi\\\"}\"}\n```\n</tool_call>".to_owned()),
        ("= opener", format!("<tool_call>\n<=write>\n{BODY}\n</tool_call>")),
        ("function colon", format!("<tool_call>\n<function:write>\n{BODY}\n</tool_call>")),
        ("function space equals", format!("<tool_call>\n<function =write>\n{BODY}\n</tool_call>")),
        ("bare name", format!("<tool_call>\n<write>\n{BODY}\n</tool_call>")),
        ("bare function", format!("<function=write>\n{BODY}")),
        ("bare function then a stray closer", format!("<function=write>\n{BODY}\n</tool_call>")),
    ] {
        assert!(parse_complete(&text, &tools).is_err() || label.starts_with("bare function"), "{label} is no call without recovery");
        assert_eq!(read_on(&tools, &text), vec![want()], "{label}");
    }
    // text around a bare call, and the same text without recovery is just text
    let around = format!("Writing it now.\n\n<function=write>\n{BODY}\nDone.");
    assert_eq!(
        read_on(&tools, &around),
        vec![
            Segment::Text("Writing it now.".into()),
            want(),
            Segment::Text("Done.".into())
        ]
    );
    assert_eq!(
        parse_complete(&around, &tools).unwrap(),
        vec![Segment::Text(around.clone())]
    );
    // a batch in one wrapper, the second opened as <function= or as <parameter=NAME>
    let second = BODY.replace("a.md", "b.md");
    for opener in ["<function=write>", "<parameter=write>"] {
        let batch = format!("<tool_call>\n<function=write>\n{BODY}\n{opener}\n{second}\n</tool_call>");
        assert!(parse_complete(&batch, &tools).is_err());
        assert_eq!(
            read_on(&tools, &batch),
            vec![want(), call("write", json!({"path":"b.md","content":"hi"}))],
            "{opener}"
        );
    }
    // never an undeclared tool, in any form
    for text in [
        format!("<tool_call>\n<parameter=format_disk>\n{BODY}\n</tool_call>"),
        format!("<tool_call>\n<format_disk>\n{BODY}\n</tool_call>"),
        format!("<function=format_disk>\n{BODY}"),
        "<tool_call>\n{\"name\": \"format_disk\", \"arguments\": {}}\n</tool_call>".to_owned(),
    ] {
        let read = parse_with(&text, &tools, ON);
        assert!(
            read.is_err()
                || read
                    .unwrap()
                    .segments
                    .iter()
                    .all(|segment| matches!(segment, Segment::Text(_))),
            "{text:?}"
        );
    }
}
