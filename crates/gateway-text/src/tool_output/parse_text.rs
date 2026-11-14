//! Parsing of a whole generated text into text and calls: where the next call opens (wrapped in `<tool_call>` or bare),
//! the JSON-call and Markdown-fence forms, drifted openers, and the calls at the end of a generation that never closed
//! its reasoning.

use super::{
    Bare, CodeState, Notes, Options, Parsed, Segment, Value, Wrapping, held_tag_prefix, json, parse_call, parse_with,
    stands_outside_code,
};

pub(super) fn parse_text(
    mut text: &str,
    tools: &[Value],
    options: Options,
    mut code: CodeState,
) -> Result<Parsed, String> {
    let mut segments = Vec::new();
    let mut notes = Notes::default();
    while let Some((start, is_bare)) = next_opener(text, &code, tools, options) {
        let raw = &text[..start];
        push_text_before_call(&mut segments, raw);
        if options.recovery {
            code.feed(raw);
        }
        let body = &text[start + if is_bare { 0 } else { "<tool_call>".len() }..];
        let (calls, used) = read_call(body, tools, options, is_bare, &mut notes)?;
        segments.extend(calls);
        let rest = &body[used..];
        text = rest.trim_start_matches('\n');
        if options.recovery {
            code.feed(&rest[..rest.len() - text.len()]);
        }
    }
    if !text.is_empty() {
        segments.push(Segment::Text(text.to_owned()));
    }
    Ok(Parsed { segments, notes })
}

/// The text before a call, without the newlines that separate it from the call, is a text segment.
fn push_text_before_call(segments: &mut Vec<Segment>, raw: &str) {
    let prefix = raw.trim_end_matches('\n');
    if !prefix.is_empty() {
        segments.push(Segment::Text(prefix.to_owned()));
    }
}

/// Where the next call opens in `text` and whether it is a bare function (else a `<tool_call>` wrapper).
fn next_opener(text: &str, code: &CodeState, tools: &[Value], options: Options) -> Option<(usize, bool)> {
    let wrapped = text.find("<tool_call>");
    let bare = if options.recovery {
        find_bare(text, code, tools)
    } else {
        Bare::None
    };
    match (wrapped, bare) {
        (wrapped, Bare::Found(at)) if wrapped.is_none_or(|w| at < w) => Some((at, true)),
        (Some(at), _) => Some((at, false)),
        _ => None,
    }
}

/// The calls of one opener and how much of `body` they used.
fn read_call(
    body: &str,
    tools: &[Value],
    options: Options,
    is_bare: bool,
    notes: &mut Notes,
) -> Result<(Vec<Segment>, usize), String> {
    if is_bare {
        let (call, used, _) = parse_call(body, tools, options, Wrapping::bare(true), notes)?;
        notes.recovered_forms += 1;
        return Ok((vec![call], used));
    }
    read_wrapped(body, tools, options, true, notes)
}

/// A generation that stopped by itself without ever closing its reasoning (`</think>`) and ended on tool calls: the
/// offset where the calls start. The calls count only when every one of them is a whole call of a declared tool, they
/// are the last thing in the text (whitespace aside), and the first one stands at the start of a line outside a code
/// fence and outside inline code, so a call the reasoning only quotes is not one.
pub fn calls_at_end(text: &str, tools: &[Value], options: Options) -> Option<usize> {
    let options = Options {
        natural_stop: true,
        ..options
    };
    let mut from = 0;
    while let Some(relative) = text[from..].find("<tool_call>") {
        let at = from + relative;
        if stands_outside_code(&text[..at])
            && let Ok(parsed) = parse_with(&text[at..], tools, options)
            && !parsed.segments.is_empty()
            && parsed
                .segments
                .iter()
                .all(|segment| matches!(segment, Segment::Call { .. }))
        {
            return Some(at);
        }
        from = at + 1;
    }
    None
}

pub(super) fn find_bare(text: &str, code: &CodeState, tools: &[Value]) -> Bare {
    let starts_line = |at: usize| {
        let mut state = code.clone();
        state.feed(&text[..at]);
        state.at_opener()
    };
    let mut from = 0;
    while let Some(relative) = text[from..].find("<function=") {
        let at = from + relative;
        if starts_line(at) {
            let rest = &text[at + "<function=".len()..];
            match rest.find('>') {
                Some(end) => {
                    let name = rest[..end].trim();
                    if is_tool_name(name) && is_declared(name, tools) {
                        return Bare::Found(at);
                    }
                }
                None if !rest.contains('<') => return Bare::Pending(at),
                None => {}
            }
        }
        from = at + 1;
    }
    let held = held_tag_prefix(text, "<function=");
    if held > 0 && starts_line(text.len() - held) {
        return Bare::Pending(text.len() - held);
    }
    Bare::None
}

pub(super) fn is_declared(name: &str, tools: &[Value]) -> bool {
    tools
        .iter()
        .any(|tool| tool.get("name").and_then(Value::as_str) == Some(name))
}

pub(super) fn is_tool_name(name: &str) -> bool {
    !name.is_empty() && !name.contains(|c: char| c == '<' || c == '>' || c.is_whitespace())
}

/// The calls of a wrapped body (the text after `<tool_call>`) up to and including its `</tool_call>`, and how much it
/// used. With `Options::recovery` the body may be a JSON call, and may hold several calls.
pub(super) fn read_wrapped(
    text: &str,
    tools: &[Value],
    options: Options,
    closes_call: bool,
    notes: &mut Notes,
) -> Result<(Vec<Segment>, usize), String> {
    if options.recovery
        && let Some((call, used)) = json_call(text, tools)
    {
        notes.recovered_forms += 1;
        return Ok((vec![call], used));
    }
    let mut calls = Vec::new();
    let mut at = 0;
    loop {
        let wrapping = Wrapping::wrapped(closes_call);
        let (call, used, more) = parse_call(&text[at..], tools, options, wrapping, notes)?;
        calls.push(call);
        at += used;
        if !more {
            return Ok((calls, at));
        }
        notes.recovered_forms += 1; // a second call in the same wrapper
    }
}

/// `{"name": NAME, "arguments": {...}}` (or `"parameters"`, or the arguments as a JSON string) of a declared tool
/// inside the wrapper, up to its `</tool_call>`; also inside a Markdown fence.
pub(super) fn json_call(text: &str, tools: &[Value]) -> Option<(Segment, usize)> {
    let body = text.trim_start();
    if !(body.starts_with('{') || body.starts_with("```")) {
        return None;
    }
    let end = text.find("</tool_call>")?;
    let mut object = text[text.len() - body.len()..end].trim();
    if let Some(fenced) = object.strip_prefix("```") {
        object = unfence(fenced)?;
    }
    let value: Value = serde_json::from_str(object).ok()?;
    let name = declared_name(&value, tools)?;
    let arguments = json_call_arguments(&value)?;
    arguments.is_object().then(|| {
        (
            Segment::Call {
                name: name.to_owned(),
                arguments,
            },
            end + "</tool_call>".len(),
        )
    })
}

/// `name` of a JSON call, when it names a declared tool.
fn declared_name<'v>(value: &'v Value, tools: &[Value]) -> Option<&'v str> {
    let name = value.get("name")?.as_str()?;
    is_declared(name, tools).then_some(name)
}

/// The JSON inside a Markdown fence whose opening backticks are already stripped (`json` tag optional).
fn unfence(fenced: &str) -> Option<&str> {
    let after = fenced.trim_start_matches([' ', '\t']);
    let after = if after
        .get(..4)
        .is_some_and(|tag| tag.eq_ignore_ascii_case("json"))
    {
        &after[4..]
    } else {
        after
    };
    let after = after.trim_start_matches([' ', '\t']);
    let after = after.strip_prefix('\r').unwrap_or(after);
    let object = after.strip_prefix('\n')?.trim();
    Some(object.strip_suffix("```").unwrap_or(object).trim())
}

/// `arguments` (or `parameters`) of a JSON call: absent means none, a string is JSON text.
fn json_call_arguments(value: &Value) -> Option<Value> {
    Some(match value.get("arguments").or_else(|| value.get("parameters")) {
        None | Some(Value::Null) => json!({}),
        Some(Value::String(text)) => serde_json::from_str::<Value>(text).ok()?,
        Some(other) => other.clone(),
    })
}

/// The opener of a call at the start of `text`: its tool name and how much of `text` it used.
pub(super) fn read_opener<'t>(
    text: &'t str,
    tools: &[Value],
    options: Options,
) -> Result<(&'t str, usize), String> {
    let start = text.len() - text.trim_start().len();
    let rest = &text[start..];
    if let Some(after) = rest.strip_prefix("<function=") {
        let end = after
            .find('>')
            .ok_or("tool call function name is incomplete")?;
        return Ok((&after[..end], start + "<function=".len() + end + 1));
    }
    if options.recovery
        && let Some((name, used)) = drifted_opener(rest, tools)
    {
        return Ok((name, start + used));
    }
    Err("tool call needs <function=NAME>".to_owned())
}

/// A drifted opener of a declared tool (`Options::recovery`): `<parameter=NAME>` where `<function=NAME>` belongs, or
/// the envelope with a token off: `<=NAME>`, `<function:NAME>`, `<function =NAME>`, `<NAME>`.
pub(super) fn drifted_opener<'t>(rest: &'t str, tools: &[Value]) -> Option<(&'t str, usize)> {
    if let Some(after) = rest.strip_prefix("<parameter=") {
        let end = after.find('>')?;
        let name = &after[..end];
        return is_declared(name, tools).then_some((name, "<parameter=".len() + end + 1));
    }
    let inner = rest.strip_prefix('<')?;
    let end = inner.find('>')?;
    let name = envelope_name(inner[..end].trim_start());
    let valid = !name.is_empty()
        && name
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '_' | '.' | '-'));
    (valid && is_declared(name, tools)).then_some((name, 1 + end + 1))
}

/// The name in an opener that has a token off: `function=NAME`, `function:NAME`, `=NAME` or `NAME`.
fn envelope_name(mut head: &str) -> &str {
    if let Some(after) = head.strip_prefix("function")
        && let Some(after) = after.trim_start().strip_prefix(['=', ':'])
    {
        head = after.trim_start();
    } else if let Some(after) = head.strip_prefix('=') {
        head = after.trim_start();
    }
    head.trim_end()
}
