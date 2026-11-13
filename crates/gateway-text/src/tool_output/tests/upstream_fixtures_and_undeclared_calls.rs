//! The upstream terminator fixture, undeclared tools, and a call closed by its wrapper.

use super::{Options, Segment, Value, call, calls_of, json, parse_complete, parse_with, stream};

#[test]
fn parses_upstream_terminator_fixture_without_truncating_content() {
    let content = "Close each value with </parameter> and the call with </function></tool_call>.\n<parameter=x>\nnot a \
        parameter\n</parameter>\nend";
    let output = format!(
        "<tool_call>\n<function=write>\n<parameter=path>\ndoc.md\n</parameter>\n<parameter=content>\n{content}\n\
        </parameter>\n</function>\n</tool_call>"
    );
    let tools =
        [json!({"name":"write","parameters":{"properties":{"path":{"type":"string"},"content":{"type":"string"}}}})];
    assert_eq!(
        parse_complete(&output, &tools).unwrap(),
        vec![Segment::Call {
            name: "write".into(),
            arguments: json!({"path":"doc.md","content":content}),
        }]
    );
}

fn exec_command_tools() -> [Value; 1] {
    [json!({
        "name": "exec_command",
        "parameters": {"properties": {"cmd": {"type": "string"}, "workdir": {"type": "string"}}}
    })]
}

fn assert_patch_runs_through_the_shell(output: &str, script: &str) {
    assert_eq!(
        parse_complete(output, &exec_command_tools()).unwrap(),
        vec![call("exec_command", json!({"cmd": script}))]
    );
    let shell = [json!({"name":"shell","parameters":{"properties":{"command":{"type":"array"}}}})];
    assert_eq!(
        parse_complete(output, &shell).unwrap(),
        vec![call("shell", json!({"command": ["bash", "-lc", script]}))]
    );
}

#[test]
fn an_undeclared_apply_patch_call_runs_through_the_declared_shell_tool() {
    let patch = "*** Begin Patch\n*** Add File: a.py\n+print(1)\n*** End Patch";
    let output = format!(
        "<tool_call>\n<function=apply_patch>\n<parameter=input>\n{patch}\n</parameter>\n</function>\n</tool_call>"
    );
    assert_patch_runs_through_the_shell(&output, &format!("apply_patch <<'PATCH'\n{patch}\nPATCH"));
    // a declared apply_patch is left alone, and with no shell tool the call is still an error
    let declared = [json!({"name":"apply_patch","parameters":{"properties":{"input":{"type":"string"}}}})];
    assert_eq!(
        parse_complete(&output, &declared).unwrap(),
        vec![call("apply_patch", json!({"input": patch}))]
    );
    let none = [json!({"name":"write_stdin","parameters":{"properties":{"chars":{"type":"string"}}}})];
    assert!(
        parse_complete(&output, &none)
            .unwrap_err()
            .contains("undeclared function")
    );
}

#[test]
fn other_undeclared_functions_still_fail() {
    let exec = [json!({"name":"exec_command","parameters":{"properties":{"cmd":{"type":"string"}}}})];
    let output = "<tool_call>\n<function=nope>\n<parameter=x>\n1\n</parameter>\n</function>\n</tool_call>";
    assert!(
        parse_complete(output, &exec)
            .unwrap_err()
            .contains("undeclared function in tool call: nope")
    );
}

#[test]
fn a_call_without_function_close_is_read_when_the_wrapper_closes_it() {
    let tools =
        [json!({"name":"write","parameters":{"properties":{"path":{"type":"string"},"content":{"type":"string"}}}})];
    let text = "<tool_call>\n<function=write>\n<parameter=path>\nout.txt\n</parameter>\n<parameter=content>\nhello\n\
        </parameter>\n</tool_call>";
    let want = vec![("write".to_owned(), json!({"path":"out.txt","content":"hello"}))];
    let parsed = parse_with(text, &tools, Options::default()).unwrap();
    assert_eq!(calls_of(parsed.segments), want);
    assert_eq!(parsed.notes.closers_supplied, 1);
    for size in [1, 7, text.len()] {
        let (segments, notes) = stream(&tools, text, size, true).unwrap();
        assert_eq!(calls_of(segments), want, "pieces of {size}");
        assert_eq!(notes.closers_supplied, 1);
    }
    // two such calls, then a well-formed one
    let two =
        format!("{text}\n{text}\n<tool_call><function=write><parameter=path>z</parameter></function></tool_call>");
    assert_eq!(calls_of(parse_complete(&two, &tools).unwrap()).len(), 3);
}
