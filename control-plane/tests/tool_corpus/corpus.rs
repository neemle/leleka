//! Every ported Qwen specimen is read as listed, whole and streamed.

use serde_json::Value;
use strata_control::tool_output::{Incremental, Options, Segment, calls_at_end, parse_with};

struct Specimen {
    name: String,
    source: String,
    parser: String,
    text: String,
    thinking: bool,
    recover: bool,
    length: bool,
    tools: Vec<Value>,
    calls: Vec<(String, Value)>,
    content: Option<String>,
    reasoning: String,
}

fn specimen_calls(specimen: &Value) -> Vec<(String, Value)> {
    specimen["calls"]
        .as_array()
        .unwrap()
        .iter()
        .map(|c| {
            (
                c["name"].as_str().unwrap().to_owned(),
                c["arguments"].clone(),
            )
        })
        .collect()
}

fn specimens() -> Vec<Specimen> {
    let doc: Value =
        serde_json::from_str(include_str!("../fixtures/tool_corpus/specimens.json")).unwrap();
    doc["specimens"]
        .as_array()
        .unwrap()
        .iter()
        .map(|s| Specimen {
            name: s["name"].as_str().unwrap().to_owned(),
            source: s["source"].as_str().unwrap().to_owned(),
            parser: s["parser"].as_str().unwrap().to_owned(),
            text: s["text"].as_str().unwrap().to_owned(),
            thinking: s["thinking"].as_bool().unwrap(),
            recover: s["recover"].as_bool().unwrap(),
            length: s["finish"] == "length",
            tools: s["tools"].as_array().unwrap().clone(),
            calls: specimen_calls(s),
            content: s["content"].as_str().map(str::to_owned),
            reasoning: s["reasoning"].as_str().unwrap().to_owned(),
        })
        .collect()
}

#[derive(Debug, PartialEq)]
struct Seen {
    calls: Vec<(String, Value)>,
    content: String,
    reasoning: String,
}

/// What the reading at the end (`leleka_gateway_domain::output`, `at_end.rs`) does with the bytes of a reasoning
/// request (kept in step with it by hand).
fn split_reasoning(spec: &Specimen, recovery: bool) -> Result<(String, String), String> {
    if !spec.thinking {
        return Ok((String::new(), spec.text.clone()));
    }
    match spec.text.find("</think>") {
        Some(at) => Ok((
            spec.text[..at].to_owned(),
            spec.text[at + "</think>".len()..]
                .trim_start_matches('\n')
                .to_owned(),
        )),
        None if spec.length => Ok((spec.text.clone(), String::new())),
        None => match calls_at_end(
            &spec.text,
            &spec.tools,
            Options {
                natural_stop: false,
                recovery,
            },
        ) {
            Some(at) => Ok((spec.text[..at].to_owned(), spec.text[at..].to_owned())),
            None => Err("reasoning ended without </think>".into()),
        },
    }
}

fn seen(reasoning: String, segments: Vec<Segment>) -> Seen {
    let mut calls = Vec::new();
    let mut content = String::new();
    for segment in segments {
        match segment {
            Segment::Text(text) => content.push_str(&text),
            Segment::Call { name, arguments } => calls.push((name, arguments)),
        }
    }
    Seen {
        calls,
        content,
        reasoning,
    }
}

fn whole(spec: &Specimen, recovery: bool) -> Result<Seen, String> {
    let (reasoning, answer) = split_reasoning(spec, recovery)?;
    let options = Options {
        natural_stop: !spec.length,
        recovery,
    };
    Ok(seen(
        reasoning,
        parse_with(&answer, &spec.tools, options)?.segments,
    ))
}

fn streamed(spec: &Specimen, cuts: &[usize], recovery: bool) -> Result<Seen, String> {
    let mut parser = Incremental::with_options(
        &spec.tools,
        Options {
            natural_stop: false,
            recovery,
        },
    );
    let mut segments = Vec::new();
    let mut from = 0;
    for &to in cuts.iter().chain(std::iter::once(&spec.text.len())) {
        segments.extend(parser.feed(&spec.text[from..to])?);
        from = to;
    }
    segments.extend(parser.finish_after(!spec.length)?);
    Ok(seen(String::new(), segments))
}

fn boundaries(text: &str) -> Vec<usize> {
    text.char_indices().map(|(at, _)| at).skip(1).collect()
}

/// `None`: matches upstream's expectation. `Some(why)`: the first difference.
fn compare(spec: &Specimen, got: &Result<Seen, String>) -> Option<String> {
    let got = match got {
        Ok(got) => got,
        Err(error) => return Some(format!("error: {error}")),
    };
    if got.calls != spec.calls {
        return Some(format!(
            "calls: got {} want {}",
            got.calls
                .iter()
                .map(|c| c.0.as_str())
                .collect::<Vec<_>>()
                .join("+"),
            spec.calls
                .iter()
                .map(|c| c.0.as_str())
                .collect::<Vec<_>>()
                .join("+")
        ));
    }
    if let Some(content) = &spec.content
        && got.content.trim() != content.trim()
    {
        return Some("content differs".into());
    }
    if spec.thinking && got.reasoning.trim() != spec.reasoning.trim() {
        return Some("reasoning differs".into());
    }
    None
}

/// The first difference over every way of reading the specimen, or `None` when all of them match.
fn verdict(spec: &Specimen, recovery: bool) -> Option<String> {
    if let Some(why) = compare(spec, &whole(spec, recovery)) {
        return Some(format!("whole: {why}"));
    }
    if spec.thinking {
        return None; // a reasoning request is never parsed incrementally
    }
    for size in [1usize, 3, 7] {
        let cuts: Vec<usize> = boundaries(&spec.text)
            .into_iter()
            .enumerate()
            .filter(|(index, _)| (index + 1) % size == 0)
            .map(|(_, at)| at)
            .collect();
        if let Some(why) = compare(spec, &streamed(spec, &cuts, recovery)) {
            return Some(format!("pieces of {size}: {why}"));
        }
    }
    for at in boundaries(&spec.text) {
        if let Some(why) = compare(spec, &streamed(spec, &[at], recovery)) {
            return Some(format!("cut at {at}: {why}"));
        }
    }
    None
}

/// Specimens this parser does not read as upstream does. Keep `docs/tool-call-corpus.md` in step.
const KNOWN_FAILURES: &[&str] = &[
    "4427-todos-stray-items",
    "4427-todos-trailing-comma-and-open-bracket",
    "4078-reopened-parameter",
    "4077-stray-think-line",
    "4077-stray-think-in-a-fence",
    "4077-stray-think-after-a-backtick",
    "4077-quoted-think-stays-reasoning",
    "qwen-undeclared-name-is-text",
    "qwen-cut-inside-a-value",
    "qwen-cut-inside-the-opener",
    "qwen-cut-after-function-close-on-length",
    "qwen-quoted-in-a-fence",
    "qwen-prose-names-the-format",
    "drift-parameter-as-opener",
    "drift-json-in-the-wrapper",
    "drift-bare-function",
    "drift-batch-in-one-wrapper",
];

/// Specimens this parser still does not read as upstream does with `tool_call_recovery` on.
const KNOWN_FAILURES_WITH_RECOVERY: &[&str] = &[
    "4078-reopened-parameter",
    "4077-stray-think-line",
    "4077-stray-think-in-a-fence",
    "4077-stray-think-after-a-backtick",
    "4077-quoted-think-stays-reasoning",
    "qwen-undeclared-name-is-text",
    "qwen-cut-inside-a-value",
    "qwen-cut-inside-the-opener",
    "qwen-cut-after-function-close-on-length",
    "qwen-quoted-in-a-fence",
    "qwen-prose-names-the-format",
];

fn check_listed(
    spec: &Specimen,
    result: &Option<String>,
    list: &[&str],
    which: &str,
    unexpected: &mut Vec<String>,
) {
    let known = list.contains(&spec.name.as_str());
    match (result, known) {
        (Some(why), false) => unexpected.push(format!("{} fails ({which}): {why}", spec.name)),
        (None, true) => unexpected.push(format!(
            "{} passes ({which}) but is listed as a known failure",
            spec.name
        )),
        _ => {}
    }
}

fn print_table_row(spec: &Specimen, off: &Option<String>, on: &Option<String>) {
    println!(
        "TABLE | {} | {} | recover={} | {} | {}",
        spec.name,
        spec.source,
        spec.recover,
        off.as_deref().unwrap_or("ok"),
        on.as_deref().unwrap_or("ok")
    );
}

#[test]
fn every_qwen_specimen_is_read_as_listed() {
    let table = std::env::var_os("TOOL_CORPUS_TABLE").is_some();
    let mut unexpected = Vec::new();
    let (mut passed_off, mut passed_on) = (0, 0);
    for spec in specimens() {
        if spec.parser != "qwen" {
            continue; // DSML: no parser in this repository
        }
        let off = verdict(&spec, false);
        let on = verdict(&spec, true);
        if table {
            print_table_row(&spec, &off, &on);
        }
        passed_off += off.is_none() as usize;
        passed_on += on.is_none() as usize;
        check_listed(&spec, &off, KNOWN_FAILURES, "recovery off", &mut unexpected);
        check_listed(
            &spec,
            &on,
            KNOWN_FAILURES_WITH_RECOVERY,
            "recovery on",
            &mut unexpected,
        );
    }
    if table {
        println!("TABLE passed: recovery off {passed_off}, recovery on {passed_on}");
    }
    assert!(unexpected.is_empty(), "{}", unexpected.join("\n"));
}

#[test]
fn the_corpus_is_the_ported_one() {
    let all = specimens();
    assert_eq!(all.len(), 49);
    assert_eq!(all.iter().filter(|s| s.parser == "qwen").count(), 41);
    assert!(all.iter().all(|s| !s.source.is_empty()));
}
