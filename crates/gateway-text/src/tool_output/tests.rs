//! Unit tests of the tool-call parser: array arguments and typed values, bare-function recovery, call terminators,
//! quoted values and drifted forms, string unions and incremental parsing, and the upstream fixtures.

use super::*;
use serde_json::json;

fn calls_of(segments: Vec<Segment>) -> Vec<(String, Value)> {
    segments
        .into_iter()
        .filter_map(|segment| match segment {
            Segment::Call { name, arguments } => Some((name, arguments)),
            Segment::Text(_) => None,
        })
        .collect()
}

fn stream(tools: &[Value], text: &str, size: usize, natural_stop: bool) -> Result<(Vec<Segment>, Notes), String> {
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

const BODY: &str = "<parameter=path>\na.md\n</parameter>\n<parameter=content>\nhi\n</parameter>\n</function>";

mod array_arguments_and_typed_values;
mod bare_function_recovery;
mod call_terminators;
mod quoted_values_and_drifted_forms;
mod string_unions_and_incremental_parsing;
mod upstream_fixtures_and_undeclared_calls;
