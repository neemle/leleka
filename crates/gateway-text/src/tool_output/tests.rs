//! Unit tests of this module (moved out of the file by STRA-338; the test ids are unchanged).

use super::*;
use serde_json::json;

#[test]
fn parses_upstream_terminator_fixture_without_truncating_content() {
    let content = "Close each value with </parameter> and the call with </function></tool_call>.\n<parameter=x>\nnot a parameter\n</parameter>\nend";
    let output = format!(
        "<tool_call>\n<function=write>\n<parameter=path>\ndoc.md\n</parameter>\n<parameter=content>\n{content}\n</parameter>\n</function>\n</tool_call>"
    );
    let tools = [
        json!({"name":"write","parameters":{"properties":{"path":{"type":"string"},"content":{"type":"string"}}}}),
    ];
    assert_eq!(
        parse_complete(&output, &tools).unwrap(),
        vec![Segment::Call {
            name: "write".into(),
            arguments: json!({"path":"doc.md","content":content}),
        }]
    );
}

#[test]
fn an_undeclared_apply_patch_call_runs_through_the_declared_shell_tool() {
    let patch = "*** Begin Patch\n*** Add File: a.py\n+print(1)\n*** End Patch";
    let output = format!(
        "<tool_call>\n<function=apply_patch>\n<parameter=input>\n{patch}\n</parameter>\n</function>\n</tool_call>"
    );
    let exec = [
        json!({"name":"exec_command","parameters":{"properties":{"cmd":{"type":"string"},"workdir":{"type":"string"}}}}),
    ];
    assert_eq!(
        parse_complete(&output, &exec).unwrap(),
        vec![Segment::Call {
            name: "exec_command".into(),
            arguments: json!({"cmd": format!("apply_patch <<'PATCH'\n{patch}\nPATCH")})
        }]
    );
    let shell =
        [json!({"name":"shell","parameters":{"properties":{"command":{"type":"array"}}}})];
    assert_eq!(
        parse_complete(&output, &shell).unwrap(),
        vec![Segment::Call {
            name: "shell".into(),
            arguments: json!({"command": ["bash", "-lc", format!("apply_patch <<'PATCH'\n{patch}\nPATCH")]})
        }]
    );
    // a declared apply_patch is left alone, and with no shell tool the call is still an error
    let declared =
        [json!({"name":"apply_patch","parameters":{"properties":{"input":{"type":"string"}}}})];
    assert_eq!(
        parse_complete(&output, &declared).unwrap(),
        vec![Segment::Call {
            name: "apply_patch".into(),
            arguments: json!({"input": patch})
        }]
    );
    let none =
        [json!({"name":"write_stdin","parameters":{"properties":{"chars":{"type":"string"}}}})];
    assert!(
        parse_complete(&output, &none)
            .unwrap_err()
            .contains("undeclared function")
    );
}

#[test]
fn other_undeclared_functions_still_fail() {
    let exec =
        [json!({"name":"exec_command","parameters":{"properties":{"cmd":{"type":"string"}}}})];
    let output = "<tool_call>\n<function=nope>\n<parameter=x>\n1\n</parameter>\n</function>\n</tool_call>";
    assert!(
        parse_complete(output, &exec)
            .unwrap_err()
            .contains("undeclared function in tool call: nope")
    );
}

fn calls_of(segments: Vec<Segment>) -> Vec<(String, Value)> {
    segments
        .into_iter()
        .filter_map(|segment| match segment {
            Segment::Call { name, arguments } => Some((name, arguments)),
            Segment::Text(_) => None,
        })
        .collect()
}

fn stream(
    tools: &[Value],
    text: &str,
    size: usize,
    natural_stop: bool,
) -> Result<(Vec<Segment>, Notes), String> {
    let mut parser = Incremental::new(tools);
    let mut out = Vec::new();
    let chars: Vec<(usize, char)> = text.char_indices().collect();
    for chunk in chars.chunks(size) {
        let from = chunk[0].0;
        let to = chunk.last().map_or(from, |(at, c)| at + c.len_utf8());
        out.extend(parser.feed(&text[from..to])?);
    }
    out.extend(parser.finish_after(natural_stop)?);
    Ok((out, parser.notes().clone()))
}

#[test]
fn a_call_without_function_close_is_read_when_the_wrapper_closes_it() {
    let tools = [
        json!({"name":"write","parameters":{"properties":{"path":{"type":"string"},"content":{"type":"string"}}}}),
    ];
    let text = "<tool_call>\n<function=write>\n<parameter=path>\nout.txt\n</parameter>\n<parameter=content>\nhello\n</parameter>\n</tool_call>";
    let want = vec![(
        "write".to_owned(),
        json!({"path":"out.txt","content":"hello"}),
    )];
    let parsed = parse_with(text, &tools, Options::default()).unwrap();
    assert_eq!(calls_of(parsed.segments), want);
    assert_eq!(parsed.notes.closers_supplied, 1);
    for size in [1, 7, text.len()] {
        let (segments, notes) = stream(&tools, text, size, true).unwrap();
        assert_eq!(calls_of(segments), want, "pieces of {size}");
        assert_eq!(notes.closers_supplied, 1);
    }
    // two such calls, then a well-formed one
    let two = format!(
        "{text}\n{text}\n<tool_call><function=write><parameter=path>z</parameter></function></tool_call>"
    );
    assert_eq!(calls_of(parse_complete(&two, &tools).unwrap()).len(), 3);
}

#[test]
fn a_value_that_quotes_a_malformed_tail_is_not_cut_when_the_real_close_exists() {
    // `</parameter>\n</tool_call>` inside the value is only a candidate end: a real `</parameter></function>` follows
    let tools =
        [json!({"name":"write","parameters":{"properties":{"content":{"type":"string"}}}})];
    let content =
        "a call that lost its closer ends like\n</parameter>\n</tool_call>\nand that is all";
    let text = format!(
        "<tool_call>\n<function=write>\n<parameter=content>\n{content}\n</parameter>\n</function>\n</tool_call>"
    );
    let want = vec![("write".to_owned(), json!({"content": content}))];
    assert_eq!(calls_of(parse_complete(&text, &tools).unwrap()), want);
    for size in [1, 5, text.len()] {
        let (segments, _) = stream(&tools, &text, size, true).unwrap();
        assert_eq!(calls_of(segments), want, "pieces of {size}");
    }
}

#[test]
fn a_missing_wrapper_close_is_confirmed_only_by_the_next_call_or_a_natural_end() {
    let tools = [json!({"name":"read","parameters":{"properties":{"path":{"type":"string"}}}})];
    let open =
        "<tool_call>\n<function=read>\n<parameter=path>\na.txt\n</parameter>\n</function>";
    let whole = format!("{open}\n</tool_call>");
    let want = vec![("read".to_owned(), json!({"path":"a.txt"}))];
    assert_eq!(calls_of(parse_complete(&whole, &tools).unwrap()), want);
    // ends on `</function>`: whole only when the generation stopped by itself
    assert!(parse_complete(open, &tools).is_err());
    assert!(
        parse_with(
            open,
            &tools,
            Options {
                natural_stop: false,
                ..Options::default()
            }
        )
        .is_err()
    );
    assert_eq!(
        calls_of(
            parse_with(
                open,
                &tools,
                Options {
                    natural_stop: true,
                    ..Options::default()
                }
            )
            .unwrap()
            .segments
        ),
        want
    );
    assert!(stream(&tools, open, 3, false).is_err());
    assert_eq!(calls_of(stream(&tools, open, 3, true).unwrap().0), want);
    // prose after `</function>` does not confirm it
    let prose = format!("{open}\nand then I will");
    assert!(
        parse_with(
            &prose,
            &tools,
            Options {
                natural_stop: true,
                ..Options::default()
            }
        )
        .is_err()
    );
    // the next call's opener does
    let next = format!(
        "{open}\n<tool_call>\n<function=read>\n<parameter=path>\nb.txt\n</parameter>\n</function>\n</tool_call>"
    );
    let both = vec![
        want[0].clone(),
        ("read".to_owned(), json!({"path":"b.txt"})),
    ];
    assert_eq!(calls_of(parse_complete(&next, &tools).unwrap()), both);
    for size in [1, 4, next.len()] {
        assert_eq!(
            calls_of(stream(&tools, &next, size, false).unwrap().0),
            both,
            "pieces of {size}"
        );
    }
}

#[test]
fn damaged_array_arguments_are_read_as_written_but_never_completed_or_pruned() {
    let tools = [
        json!({"name":"todo","parameters":{"properties":{"todos":{"type":"array"},"note":{"type":"string"},"any":{"type":["string","array"]}}}}),
    ];
    let read = |value: &str, parameter: &str| {
        let text = format!(
            "<tool_call><function=todo><parameter={parameter}>\n{value}\n</parameter></function></tool_call>"
        );
        let parsed = parse_with(&text, &tools, Options::default()).unwrap();
        let repaired = parsed.notes.repaired_arguments;
        (
            calls_of(parsed.segments).remove(0).1[parameter].clone(),
            repaired,
        )
    };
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
    let tools = [
        json!({"name":"lookup","parameters":{"properties":{"n":{"type":"integer"},"term":{"type":"string"}}}}),
    ];
    let output = "Let me check.\n\n<tool_call>\n<function=lookup>\n<parameter=n>\n12\n</parameter>\n<parameter=term>\n12\n</parameter>\n</function>\n</tool_call>\nanswer";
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
        let tools =
            [json!({"name":"lookup","parameters":{"properties":{"value":{"type":types}}}})];
        let text = format!(
            "<tool_call><function=lookup><parameter=value>{raw}</parameter></function></tool_call>"
        );
        let expected = vec![Segment::Call {
            name: "lookup".into(),
            arguments: json!({"value":expected}),
        }];
        assert_eq!(
            parse_complete(&text, &tools).unwrap(),
            expected,
            "{types}: {raw}"
        );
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
    assert!(
        parse_complete("<tool_call><function=other></function></tool_call>", &tools).is_err()
    );
    assert!(parse_complete("<tool_call><function=write></function>", &tools).is_err());
}

#[test]
fn incremental_parser_holds_partial_markers_and_nested_tag_examples() {
    let content =
        "Close with </parameter> and </tool_call>.\n<parameter=x>\nexample\n</parameter>\nend";
    let output = format!(
        "First.\n\n<tool_call>\n<function=write>\n<parameter=content>\n{content}\n</parameter>\n</function>\n</tool_call>\nDone."
    );
    let tools =
        [json!({"name":"write","parameters":{"properties":{"content":{"type":"string"}}}})];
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
    cut.feed("<tool_call><function=write><parameter=content>half")
        .unwrap();
    assert!(cut.finish().is_err());
}

#[test]
fn a_quoted_call_in_a_value_does_not_end_the_value_and_a_cut_outer_call_is_not_published() {
    let tools = [
        json!({"name":"write","parameters":{"properties":{"path":{"type":"string"},"content":{"type":"string"}}}}),
    ];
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

const ON: Options = Options {
    natural_stop: true,
    recovery: true,
};

fn write_tools() -> [Value; 2] {
    [
        json!({"name":"write","parameters":{"properties":{"path":{"type":"string"},"content":{"type":"string"}}}}),
        json!({"name":"todo","parameters":{"properties":{"todos":{"type":"array"}}}}),
    ]
}

/// Whole and streamed (several piece sizes, recovery on): the segments, which must agree.
fn read_on(tools: &[Value], text: &str) -> Vec<Segment> {
    let whole = parse_with(text, tools, ON).unwrap().segments;
    for size in [1, 2, 3, 7, text.len()] {
        let mut parser = Incremental::with_options(tools, ON);
        let mut out = Vec::new();
        let chars: Vec<(usize, char)> = text.char_indices().collect();
        for chunk in chars.chunks(size) {
            let from = chunk[0].0;
            let to = chunk.last().map_or(from, |(at, c)| at + c.len_utf8());
            out.extend(parser.feed(&text[from..to]).unwrap());
        }
        out.extend(parser.finish_after(true).unwrap());
        assert_eq!(
            join_text(out),
            join_text(whole_clone(&whole)),
            "pieces of {size}: {text:?}"
        );
    }
    whole
}

fn whole_clone(segments: &[Segment]) -> Vec<Segment> {
    segments
        .iter()
        .map(|segment| match segment {
            Segment::Text(text) => Segment::Text(text.clone()),
            Segment::Call { name, arguments } => Segment::Call {
                name: name.clone(),
                arguments: arguments.clone(),
            },
        })
        .collect()
}

/// Adjacent text segments are one text (a stream may cut it anywhere).
fn join_text(segments: Vec<Segment>) -> Vec<Segment> {
    let mut out: Vec<Segment> = Vec::new();
    for segment in segments {
        match (out.last_mut(), segment) {
            (Some(Segment::Text(last)), Segment::Text(next)) => last.push_str(&next),
            (_, segment) => out.push(segment),
        }
    }
    out
}

fn call(name: &str, arguments: Value) -> Segment {
    Segment::Call {
        name: name.into(),
        arguments,
    }
}

const BODY: &str =
    "<parameter=path>\na.md\n</parameter>\n<parameter=content>\nhi\n</parameter>\n</function>";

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
        let batch =
            format!("<tool_call>\n<function=write>\n{BODY}\n{opener}\n{second}\n</tool_call>");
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

#[test]
fn a_bare_function_is_a_call_only_at_a_line_start_outside_code() {
    let tools = write_tools();
    let bare = format!("<function=write>\n{BODY}");
    for text in [
        format!("```\n{bare}\n```"),
        format!("~~~\n{bare}\n~~~"),
        format!("the opener `{bare}"),
        format!("so I call it with {bare}"),
        "A call starts with <function=write> in the template.".to_owned(),
        "<function=write".to_owned(),
    ] {
        assert_eq!(
            read_on(&tools, &text),
            vec![Segment::Text(text.clone())],
            "{text:?}"
        );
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
    let stray =
        "[{\"content\": \"a\", \"status\": \"pending\", \"in_progress\", \"done\": false}]";
    let cut = "[{\"content\": \"a\", \"status\": \"pending\"},";
    let text = |value: &str| {
        format!(
            "<tool_call><function=todo><parameter=todos>\n{value}\n</parameter></function></tool_call>"
        )
    };
    let todos = |segments: Vec<Segment>| calls_of(segments).remove(0).1["todos"].clone();
    assert_eq!(
        todos(parse_complete(&text(stray), &tools).unwrap()),
        json!(stray)
    );
    assert_eq!(
        todos(parse_complete(&text(cut), &tools).unwrap()),
        json!(cut)
    );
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
