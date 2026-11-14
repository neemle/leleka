//! Quoted call values stay exact; prose between calls ends the first.

use serde_json::{Value, json};
use leleka_control_plane::tool_output::{Incremental, Options, Segment, parse_complete, parse_with};

// ---- serve/test_quoted_call_values.py -----------------------------------------------------------------------------

fn write_tool() -> Vec<Value> {
    vec![
        json!({"name":"write","parameters":{"properties":{"path":{"type":"string"},"content":{"type":"string"}}}}),
    ]
}

fn quoted() -> String {
    "<tool_call>\n<function=write>\n<parameter=path>\nx.txt\n</parameter>\n</function>\n</tool_call>".to_owned()
}

fn quoted_values() -> Vec<(&'static str, String)> {
    let q = quoted();
    vec![
        (
            "quoted call",
            format!("example transcript:\n{q}\nafter block"),
        ),
        (
            "quoted call at the end",
            format!("example transcript:\n{q}"),
        ),
        ("heredoc", format!("python3 - <<'PY'\nprint('''{q}''')\nPY")),
        (
            "repeated parameter",
            "head part\n</parameter>\n<parameter=content>\ntail part".to_owned(),
        ),
        (
            "unclosed opener in prose",
            "A call starts with `<function=NAME>` and its parameters follow.".to_owned(),
        ),
        (
            "unclosed opener in code",
            "opener = \"<function=\"\n".to_owned(),
        ),
    ]
}

const CALL_HEAD: &str = concat!(
    "<tool_call>\n<function=write>\n<parameter=path>\nprobe.txt\n</parameter>\n",
    "<parameter=content>\n"
);

const CALL_TAIL: &str = "\n</parameter>\n</function>\n</tool_call>";

fn call_text(value: &str) -> String {
    format!("{CALL_HEAD}{value}{CALL_TAIL}")
}

fn only_call(segments: Vec<Segment>) -> Result<Value, String> {
    let mut calls = segments.into_iter().filter_map(|s| match s {
        Segment::Call { arguments, .. } => Some(arguments),
        Segment::Text(text) if text.trim().is_empty() => None,
        Segment::Text(text) => Some(json!({"unexpected text": text})),
    });
    let first = calls.next().ok_or("no call")?;
    match calls.next() {
        None => Ok(first),
        Some(extra) => Err(format!("more than one segment: {extra}")),
    }
}

fn parse_whole(text: &str, tools: &[Value], options: Options) -> Result<Value, String> {
    parse_with(text, tools, options)
        .map(|parsed| parsed.segments)
        .and_then(only_call)
}

/// The call text fed to the incremental parser in pieces of `size` characters.
fn parse_streamed(
    text: &str,
    tools: &[Value],
    options: Options,
    size: usize,
) -> Result<Value, String> {
    let chars: Vec<(usize, char)> = text.char_indices().collect();
    let mut parser = Incremental::with_options(tools, options);
    let mut segments = Vec::new();
    let mut failed = None;
    for chunk in chars.chunks(size) {
        let from = chunk[0].0;
        let to = chunk.last().map_or(from, |(at, c)| at + c.len_utf8());
        match parser.feed(&text[from..to]) {
            Ok(out) => segments.extend(out),
            Err(error) => failed = Some(error),
        }
    }
    match parser.finish_after(true) {
        Ok(out) => segments.extend(out),
        Err(error) => failed = Some(error),
    }
    match failed {
        Some(error) => Err(error),
        None => only_call(segments),
    }
}

/// Every value shape, whole and streamed in pieces of 1, 7 and everything: the argument is exact and no text leaks out.
fn quoted_value_failures(recovery: bool) -> Vec<(&'static str, String)> {
    let tools = write_tool();
    let mut failures = Vec::new();
    for (label, value) in quoted_values() {
        let text = call_text(&value);
        let want = json!({"path":"probe.txt","content":value});
        let options = Options {
            natural_stop: true,
            recovery,
        };
        match parse_whole(&text, &tools, options) {
            Ok(got) if got == want => {}
            Ok(got) => failures.push((label, format!("whole: got {got}"))),
            Err(error) => failures.push((label, format!("whole: {error}"))),
        }
        for size in [1usize, 7, text.chars().count()] {
            match parse_streamed(&text, &tools, options, size) {
                Ok(got) if got == want => {}
                Ok(got) => failures.push((label, format!("streamed/{size}: got {got}"))),
                Err(error) => failures.push((label, format!("streamed/{size}: {error}"))),
            }
        }
    }
    failures
}

/// Value shapes that are not yet read exactly (strict both ways, like `KNOWN_FAILURES`).
const KNOWN_QUOTED_FAILURES: &[&str] = &["repeated parameter"];

#[test]
fn quoted_call_values_stay_exact() {
    for recovery in [false, true] {
        let failures = quoted_value_failures(recovery);
        if std::env::var_os("TOOL_CORPUS_TABLE").is_some() {
            for (label, why) in &failures {
                println!("QUOTED | {label} | {why} | recovery={recovery}");
            }
        }
        let mut unexpected: Vec<String> = failures
            .iter()
            .filter(|(label, _)| !KNOWN_QUOTED_FAILURES.contains(label))
            .map(|(label, why)| format!("{label} (recovery {recovery}): {why}"))
            .collect();
        for label in KNOWN_QUOTED_FAILURES {
            if !failures.iter().any(|(failed, _)| failed == label) {
                unexpected.push(format!(
                    "{label} passes (recovery {recovery}) but is listed as a known failure"
                ));
            }
        }
        assert!(unexpected.is_empty(), "{}", unexpected.join("\n"));
    }
}

#[test]
fn prose_between_two_calls_still_ends_the_first() {
    let tools = write_tool();
    let text = format!(
        "{}\nnow the second:\n{}",
        call_text("one"),
        call_text("two")
    );
    let segments = parse_complete(&text, &tools).unwrap();
    let contents: Vec<&str> = segments
        .iter()
        .filter_map(|s| match s {
            Segment::Call { arguments, .. } => arguments["content"].as_str(),
            _ => None,
        })
        .collect();
    assert_eq!(contents, ["one", "two"]);
}
