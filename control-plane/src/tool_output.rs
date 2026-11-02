//! Complete Qwen tool-call parsing for the pinned Strata chat-template format.
//! A call is publishable only after its function and outer call delimiters close. Three delimiters may be missing where
//! something else shows that the call is whole: the `</tool_call>` after a `</function>` that ends the generation or is
//! followed by the next call's opener, and the `</function>` before a `</tool_call>` that follows the last `</parameter>`
//! (see `docs/api-contract.md`, "Tool-call parsing"). A call for a tool the request did not declare is an error: it is
//! neither run nor shown as text.
//!
//! `Options::recovery` (the experimental `tool_call_recovery` setting, off by default) also reads the forms a model drifts
//! into: see [`Options`].

use serde_json::{Map, Value, json};

#[derive(Debug, PartialEq)]
pub enum Segment {
    Text(String),
    Call { name: String, arguments: Value },
}

/// How a text is read. `Options::default()` is the strict reading of the template form.
#[derive(Clone, Copy, Debug, Default)]
pub struct Options {
    /// The generation ended on its own and not at the token limit: a call whose text ends on `</function>` is whole.
    pub natural_stop: bool,
    /// EXPERIMENTAL, off by default (`tool_call_recovery`): a declared tool's call written next to the template form is the
    /// call. These forms: `<parameter=NAME>` where `<function=NAME>` belongs; `<=NAME>`, `<function:NAME>`, `<function =NAME>` or
    /// `<NAME>` after `<tool_call>`; a JSON object `{"name": ..., "arguments": {...}}` inside `<tool_call>` (also in a Markdown
    /// fence); a bare `<function=NAME>...</function>` at the start of a line outside code, with no `<tool_call>`; a second call
    /// in the same `<tool_call>`. Also damaged JSON arguments that need a guess: brackets left open at the end and a bare string
    /// where an object member belongs (dropped). Only for declared tools; anything else is read as without the option.
    pub recovery: bool,
}

/// What was accepted although the template form was not followed. The caller logs it; nothing is silent.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Notes {
    /// Calls whose `</function>` or `</tool_call>` was left out and which the next token or the end of the generation confirmed.
    pub closers_supplied: usize,
    /// Array or object arguments that were damaged JSON (or JSON written inside a JSON string) and were read as written.
    pub repaired_arguments: usize,
    /// Calls read in a drifted form (`Options::recovery` only).
    pub recovered_forms: usize,
}

impl Notes {
    pub fn is_empty(&self) -> bool {
        *self == Notes::default()
    }

    fn absorb(&mut self, other: &Notes) {
        self.closers_supplied += other.closers_supplied;
        self.repaired_arguments += other.repaired_arguments;
        self.recovered_forms += other.recovered_forms;
    }
}

impl std::fmt::Display for Notes {
    fn fmt(&self, out: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            out,
            "closers supplied: {}, arguments repaired: {}, drifted forms recovered: {}",
            self.closers_supplied, self.repaired_arguments, self.recovered_forms
        )
    }
}

pub struct Parsed {
    pub segments: Vec<Segment>,
    pub notes: Notes,
}

/// The reading of Markdown code in the text so far: the open fence, the backticks of the current paragraph and the current line.
/// A bare `<function=` counts as a call only at the start of a line outside a fence and outside inline code.
#[derive(Clone, Default)]
struct CodeState {
    fence: Option<char>,
    ticks: usize,
    line: String,
}

impl CodeState {
    fn feed(&mut self, text: &str) {
        let mut parts = text.split('\n');
        if let Some(first) = parts.next() {
            self.line.push_str(first);
        }
        for part in parts {
            let line = std::mem::take(&mut self.line);
            self.close_line(&line);
            self.line.push_str(part);
        }
    }

    fn close_line(&mut self, line: &str) {
        let start = line.trim_start();
        if let Some(mark) = self.fence {
            if start.starts_with(&mark.to_string().repeat(3)) {
                self.fence = None;
            }
        } else if (start.starts_with("```") || start.starts_with("~~~"))
            && !start[3..].contains(&start[..3])
        {
            self.fence = start.chars().next();
        } else if start.is_empty() {
            self.ticks = 0;
        } else {
            self.ticks += line.matches('`').count();
        }
    }

    /// Whether the next character starts a line outside a code fence and outside inline code.
    fn at_opener(&self) -> bool {
        self.fence.is_none() && self.line.trim().is_empty() && self.ticks.is_multiple_of(2)
    }
}

/// Whether the next character, after `before`, starts a line outside a code fence and outside inline code.
fn stands_outside_code(before: &str) -> bool {
    let mut state = CodeState::default();
    state.feed(before);
    state.at_opener()
}

pub struct Incremental<'a> {
    tools: &'a [Value],
    options: Options,
    notes: Notes,
    buffer: String,
    in_call: bool,
    /// The call being read has no `<tool_call>` around it (`Options::recovery`); it ends at its `</function>`.
    bare: bool,
    after_call: bool,
    /// Candidate call ends before this offset of the buffer were tried and are not the end of the call; the text before a
    /// candidate does not change when more arrives, so they are not tried again.
    tried: usize,
    /// The Markdown code state of the text that has left the buffer (`Options::recovery` only).
    code: CodeState,
}

impl<'a> Incremental<'a> {
    pub fn new(tools: &'a [Value]) -> Self {
        Self::with_options(tools, Options::default())
    }

    pub fn with_options(tools: &'a [Value], options: Options) -> Self {
        Self {
            tools,
            options,
            notes: Notes::default(),
            buffer: String::new(),
            in_call: false,
            bare: false,
            after_call: false,
            tried: 0,
            code: CodeState::default(),
        }
    }

    /// What was accepted although the template form was not followed, so far.
    pub fn notes(&self) -> &Notes {
        &self.notes
    }

    fn track(&mut self, text: &str) {
        if self.options.recovery {
            self.code.feed(text);
        }
    }

    /// Start the call whose opener (`marker` bytes long) is at `at`: the text before it is emitted.
    fn begin(&mut self, out: &mut Vec<Segment>, at: usize, marker: usize, bare: bool) {
        let raw = self.buffer[..at].to_owned();
        let prefix = raw.trim_end_matches('\n');
        if !prefix.is_empty() {
            out.push(Segment::Text(prefix.to_owned()));
        }
        self.track(&raw);
        self.buffer.drain(..at + marker);
        self.tried = 0;
        self.in_call = true;
        self.bare = bare;
    }

    /// A wrapped call that is whole in the buffer: its calls, how much of the buffer they used, what was accepted beyond the form.
    fn complete_wrapped(&mut self) -> Option<(Vec<Segment>, usize, Notes)> {
        let mut search = self.tried;
        while let Some(relative) = self.buffer[search..].find("</tool_call>") {
            let end = search + relative + "</tool_call>".len();
            let mut found = Notes::default();
            // A `</function>` left out is not accepted while streaming: the `</tool_call>` found may be text inside a value, and
            // only the end of the generation can tell (see `finish_after`).
            if let Ok((calls, used)) = read_wrapped(
                &self.buffer[..end],
                self.tools,
                self.options,
                false,
                &mut found,
            ) {
                return Some((calls, used, found));
            }
            search = end;
        }
        self.tried = search;
        None
    }

    /// The same for a call with no `<tool_call>`: it ends at its `</function>`, and a `</tool_call>` after it is dropped.
    fn complete_bare(&mut self) -> Option<(Vec<Segment>, usize, Notes)> {
        let mut search = self.tried;
        while let Some(relative) = self.buffer[search..].find("</function>") {
            let end = search + relative + "</function>".len();
            let mut found = Notes::default();
            if let Ok((call, _, _)) = parse_call(
                &self.buffer[..end],
                self.tools,
                self.options,
                false,
                true,
                &mut found,
            ) {
                let after = &self.buffer[end..];
                let rest = after.trim_start();
                let used = if rest.starts_with("</tool_call>") {
                    end + (after.len() - rest.len()) + "</tool_call>".len()
                } else if rest.is_empty() || "</tool_call>".starts_with(rest) {
                    return None; // the stray closer may still be arriving
                } else {
                    end
                };
                return Some((vec![call], used, found));
            }
            search = end;
        }
        self.tried = search;
        None
    }

    pub fn feed(&mut self, delta: &str) -> Result<Vec<Segment>, String> {
        self.buffer.push_str(delta);
        let mut out = Vec::new();
        loop {
            if self.after_call && !self.in_call {
                let kept = self.buffer.trim_start_matches('\n').len();
                let dropped = self.buffer.len() - kept;
                if dropped > 0 {
                    let text = self.buffer[..dropped].to_owned();
                    self.track(&text);
                    self.buffer.drain(..dropped);
                }
                if !self.buffer.is_empty() {
                    self.after_call = false;
                }
            }
            if self.in_call {
                if self.buffer.len() > 16 * 1024 * 1024 {
                    return Err("tool call exceeds the 16 MiB streaming buffer".into());
                }
                let found = if self.bare {
                    self.complete_bare()
                } else {
                    self.complete_wrapped()
                };
                let Some((calls, used, found)) = found else {
                    break;
                };
                out.extend(calls);
                self.notes.absorb(&found);
                self.buffer.drain(..used);
                self.tried = 0;
                self.in_call = false;
                self.bare = false;
                self.after_call = true;
                continue;
            }
            let wrapped = self.buffer.find("<tool_call>");
            let bare = if self.options.recovery {
                find_bare(&self.buffer, &self.code, self.tools)
            } else {
                Bare::None
            };
            match (wrapped, bare) {
                (wrapped, Bare::Found(at)) if wrapped.is_none_or(|w| at < w) => {
                    self.begin(&mut out, at, 0, true)
                }
                (Some(at), _) => self.begin(&mut out, at, "<tool_call>".len(), false),
                (None, bare) => {
                    let mut safe = match bare {
                        Bare::Pending(at) => at,
                        _ => self.buffer.len() - held_tag_prefix(&self.buffer, "<tool_call>"),
                    };
                    while safe > 0 && self.buffer.as_bytes()[safe - 1] == b'\n' {
                        safe -= 1;
                    }
                    if safe > 0 {
                        let text = self.buffer[..safe].to_owned();
                        self.track(&text);
                        out.push(Segment::Text(text));
                        self.buffer.drain(..safe);
                    }
                    break;
                }
            }
        }
        Ok(out)
    }

    /// End of the generation, which stopped at the token limit or was otherwise not a natural stop.
    pub fn finish(&mut self) -> Result<Vec<Segment>, String> {
        self.finish_after(false)
    }

    /// End of the generation. With `natural_stop` a call whose text ends on `</function>` is whole.
    pub fn finish_after(&mut self, natural_stop: bool) -> Result<Vec<Segment>, String> {
        if self.in_call {
            let text = if self.bare {
                self.buffer.clone()
            } else {
                format!("<tool_call>{}", self.buffer)
            };
            let options = Options {
                natural_stop,
                ..self.options
            };
            return match parse_text(&text, self.tools, options, self.code.clone()) {
                Ok(parsed) => {
                    self.in_call = false;
                    self.bare = false;
                    self.buffer.clear();
                    self.notes.absorb(&parsed.notes);
                    Ok(parsed.segments)
                }
                Err(_) => Err("generation ended inside a tool call".into()),
            };
        }
        if self.after_call || self.buffer.is_empty() {
            Ok(Vec::new())
        } else {
            Ok(vec![Segment::Text(std::mem::take(&mut self.buffer))])
        }
    }
}

fn held_tag_prefix(text: &str, tag: &str) -> usize {
    (1..tag.len())
        .rev()
        .find(|&len| text.ends_with(&tag[..len]))
        .unwrap_or(0)
}

pub fn parse_complete(text: &str, tools: &[Value]) -> Result<Vec<Segment>, String> {
    Ok(parse_with(text, tools, Options::default())?.segments)
}

/// The whole text of a generation as text and calls, with what was accepted beyond the strict template form.
pub fn parse_with(text: &str, tools: &[Value], options: Options) -> Result<Parsed, String> {
    parse_text(text, tools, options, CodeState::default())
}

fn parse_text(
    mut text: &str,
    tools: &[Value],
    options: Options,
    mut code: CodeState,
) -> Result<Parsed, String> {
    let mut segments = Vec::new();
    let mut notes = Notes::default();
    loop {
        let wrapped = text.find("<tool_call>");
        let bare = if options.recovery {
            find_bare(text, &code, tools)
        } else {
            Bare::None
        };
        let (start, is_bare) = match (wrapped, bare) {
            (wrapped, Bare::Found(at)) if wrapped.is_none_or(|w| at < w) => (at, true),
            (Some(at), _) => (at, false),
            _ => break,
        };
        let raw = &text[..start];
        let prefix = raw.trim_end_matches('\n');
        if !prefix.is_empty() {
            segments.push(Segment::Text(prefix.to_owned()));
        }
        if options.recovery {
            code.feed(raw);
        }
        let body = &text[start + if is_bare { 0 } else { "<tool_call>".len() }..];
        let (calls, used) = if is_bare {
            let (call, used, _) = parse_call(body, tools, options, true, true, &mut notes)?;
            notes.recovered_forms += 1;
            (vec![call], used)
        } else {
            read_wrapped(body, tools, options, true, &mut notes)?
        };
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

/// A generation that stopped by itself without ever closing its reasoning (`</think>`) and ended on tool calls: the offset
/// where the calls start. The calls count only when every one of them is a whole call of a declared tool, they are the last
/// thing in the text (whitespace aside), and the first one stands at the start of a line outside a code fence and outside
/// inline code, so a call the reasoning only quotes is not one.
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

/// A call without `<tool_call>` (`Options::recovery`): where `<function=NAME>` of a declared tool starts a line outside code.
enum Bare {
    None,
    /// A call starts here.
    Found(usize),
    /// A call may start here: its name is still arriving.
    Pending(usize),
}

fn find_bare(text: &str, code: &CodeState, tools: &[Value]) -> Bare {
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

fn is_declared(name: &str, tools: &[Value]) -> bool {
    tools
        .iter()
        .any(|tool| tool.get("name").and_then(Value::as_str) == Some(name))
}

fn is_tool_name(name: &str) -> bool {
    !name.is_empty() && !name.contains(|c: char| c == '<' || c == '>' || c.is_whitespace())
}

/// The calls of a wrapped body (the text after `<tool_call>`) up to and including its `</tool_call>`, and how much it used. With
/// `Options::recovery` the body may be a JSON call, and may hold several calls.
fn read_wrapped(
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
        let (call, used, more) =
            parse_call(&text[at..], tools, options, closes_call, false, notes)?;
        calls.push(call);
        at += used;
        if !more {
            return Ok((calls, at));
        }
        notes.recovered_forms += 1; // a second call in the same wrapper
    }
}

/// `{"name": NAME, "arguments": {...}}` (or `"parameters"`, or the arguments as a JSON string) of a declared tool inside the
/// wrapper, up to its `</tool_call>`; also inside a Markdown fence.
fn json_call(text: &str, tools: &[Value]) -> Option<(Segment, usize)> {
    let body = text.trim_start();
    if !(body.starts_with('{') || body.starts_with("```")) {
        return None;
    }
    let end = text.find("</tool_call>")?;
    let mut object = text[text.len() - body.len()..end].trim();
    if let Some(fenced) = object.strip_prefix("```") {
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
        object = after.strip_prefix('\n')?.trim();
        object = object.strip_suffix("```").unwrap_or(object).trim();
    }
    let value: Value = serde_json::from_str(object).ok()?;
    let name = value.get("name")?.as_str()?;
    if !is_declared(name, tools) {
        return None;
    }
    let arguments = match value.get("arguments").or_else(|| value.get("parameters")) {
        None | Some(Value::Null) => json!({}),
        Some(Value::String(text)) => serde_json::from_str::<Value>(text).ok()?,
        Some(other) => other.clone(),
    };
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

/// The opener of a call at the start of `text`: its tool name and how much of `text` it used.
fn read_opener<'t>(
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

/// A drifted opener of a declared tool (`Options::recovery`): `<parameter=NAME>` where `<function=NAME>` belongs, or the
/// envelope with a token off: `<=NAME>`, `<function:NAME>`, `<function =NAME>`, `<NAME>`.
fn drifted_opener<'t>(rest: &'t str, tools: &[Value]) -> Option<(&'t str, usize)> {
    if let Some(after) = rest.strip_prefix("<parameter=") {
        let end = after.find('>')?;
        let name = &after[..end];
        return is_declared(name, tools).then_some((name, "<parameter=".len() + end + 1));
    }
    let inner = rest.strip_prefix('<')?;
    let end = inner.find('>')?;
    let mut head = inner[..end].trim_start();
    if let Some(after) = head.strip_prefix("function")
        && let Some(after) = after.trim_start().strip_prefix(['=', ':'])
    {
        head = after.trim_start();
    } else if let Some(after) = head.strip_prefix('=') {
        head = after.trim_start();
    }
    let name = head.trim_end();
    let valid = !name.is_empty()
        && name
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '_' | '.' | '-'));
    (valid && is_declared(name, tools)).then_some((name, 1 + end + 1))
}

/// Whether `tail` (after a call's `</function>`) opens another call in the same wrapper (`Options::recovery`).
fn starts_batched_call(tail: &str, tools: &[Value]) -> bool {
    tail.starts_with("<function=")
        || tail
            .strip_prefix("<parameter=")
            .and_then(|after| after.find('>').map(|end| is_declared(&after[..end], tools)))
            .unwrap_or(false)
}

/// The next call, and how much of `text` (which starts after `<tool_call>`, or at `<function=` when `bare`) it used, and
/// whether another call of the same wrapper follows (`Options::recovery`). `closes_call`: a `</parameter>` followed by
/// `</tool_call>` may end a call whose `</function>` was left out (only when no `</parameter>` that is followed by
/// `<parameter=` or `</function>` ends the value; see `find_parameter_end`).
fn parse_call(
    text: &str,
    tools: &[Value],
    options: Options,
    closes_call: bool,
    bare: bool,
    notes: &mut Notes,
) -> Result<(Segment, usize, bool), String> {
    let (name, mut offset) = read_opener(text, tools, options)?;
    if name.is_empty() {
        return Err("tool call function name is empty".to_owned());
    }
    let tool = tools
        .iter()
        .find(|tool| tool.get("name").and_then(Value::as_str) == Some(name));
    // The model sometimes calls `apply_patch` as a function although the agent declared none (Codex runs patches as
    // `apply_patch <<'PATCH'` through its shell tool): run it that way instead of failing the stream, which the agent
    // would only retry into the same call until the turn dies.
    let patch_shell = if tool.is_none() && name == "apply_patch" {
        patch_shell(tools)
    } else {
        None
    };
    if tool.is_none() && patch_shell.is_none() {
        // Fail closed: an undeclared tool is never run, and its text is not shown as an answer either (an agent would
        // take that for the end of its turn). The client sees a failed response and retries.
        return Err(format!("undeclared function in tool call: {name}"));
    }
    let mut arguments = Map::new();
    let mut found = Notes::default();
    let mut more = false;
    loop {
        offset += text[offset..].len() - text[offset..].trim_start().len();
        let rest = &text[offset..];
        if let Some(after) = rest.strip_prefix("</function>") {
            offset += "</function>".len();
            offset += after.len() - after.trim_start().len();
            let tail = &text[offset..];
            if tail.starts_with("</tool_call>") {
                offset += "</tool_call>".len();
            } else if bare {
                // no wrapper: the call ends here
            } else if options.recovery && starts_batched_call(tail, tools) {
                more = true;
            } else if starts_next_call(tail) || (options.natural_stop && tail.is_empty()) {
                // The wrapper's closer was left out and the next call's opener, or the end of a generation that stopped by
                // itself, shows that the call is whole.
                found.closers_supplied += 1;
            } else {
                return Err("tool call is missing </tool_call>".to_owned());
            }
            break;
        }
        let after = rest
            .strip_prefix("<parameter=")
            .ok_or("tool call has an invalid parameter or is incomplete")?;
        let end = after.find('>').ok_or("tool parameter name is incomplete")?;
        let parameter = &after[..end];
        if parameter.is_empty() {
            return Err("tool parameter name is empty".to_owned());
        }
        offset += "<parameter=".len() + end + 1;
        let (value_end, call_closed) = find_parameter_end(&text[offset..], closes_call && !bare)
            .ok_or("tool parameter is incomplete")?;
        let mut value = &text[offset..offset + value_end];
        value = value.strip_prefix('\n').unwrap_or(value);
        value = value.strip_suffix('\n').unwrap_or(value);
        let declared = tool
            .and_then(|tool| tool.get("parameters"))
            .and_then(|value| value.get("properties"))
            .and_then(|value| value.get(parameter))
            .and_then(|value| value.get("type"));
        let parsed = parameter_value(value, declared, options.recovery, &mut found);
        if arguments.insert(parameter.to_owned(), parsed).is_some() {
            return Err(format!("duplicate tool parameter: {parameter}"));
        }
        offset += value_end + "</parameter>".len();
        if call_closed {
            // `</parameter>` and then `</tool_call>`: the `</function>` was left out.
            offset += text[offset..].len() - text[offset..].trim_start().len();
            offset += "</tool_call>".len();
            found.closers_supplied += 1;
            break;
        }
    }
    notes.absorb(&found);
    if let Some(shell) = &patch_shell {
        let (name, arguments) = shell.rewrite(&arguments);
        return Ok((Segment::Call { name, arguments }, offset, more));
    }
    Ok((
        Segment::Call {
            name: name.to_owned(),
            arguments: Value::Object(arguments),
        },
        offset,
        more,
    ))
}

/// Whether `tail` starts the next call: `<tool_call>` and then `<function=NAME>`.
fn starts_next_call(tail: &str) -> bool {
    let Some(rest) = tail.strip_prefix("<tool_call>") else {
        return false;
    };
    let Some(rest) = rest.trim_start().strip_prefix("<function=") else {
        return false;
    };
    let Some(end) = rest.find('>') else {
        return false;
    };
    is_tool_name(rest[..end].trim())
}

/// How to run a shell command through the shell tool the agent declared.
struct PatchShell {
    tool: String,
    /// The argument that carries the command, and whether it is an argv array (`["bash","-lc",script]`) or the script text.
    argument: &'static str,
    argv: bool,
}

/// The shell tool of a Codex-style agent: `exec_command {cmd}`, `shell_command {command}` or `shell {command: [..]}`.
fn patch_shell(tools: &[Value]) -> Option<PatchShell> {
    let property = |tool: &Value, name: &str| {
        tool.get("parameters")?
            .get("properties")?
            .get(name)
            .and_then(|p| p.get("type"))
            .cloned()
    };
    for (tool_name, argument, argv) in [
        ("exec_command", "cmd", false),
        ("shell_command", "command", false),
        ("shell", "command", true),
    ] {
        let Some(tool) = tools
            .iter()
            .find(|tool| tool.get("name").and_then(Value::as_str) == Some(tool_name))
        else {
            continue;
        };
        if let Some(kind) = property(tool, argument) {
            let is_array = kind == "array";
            if is_array == argv {
                return Some(PatchShell {
                    tool: tool_name.to_owned(),
                    argument,
                    argv,
                });
            }
        }
    }
    None
}

impl PatchShell {
    /// The patch text is the parameter that holds `*** Begin Patch` (else the first one); the call becomes the heredoc form.
    fn rewrite(&self, arguments: &Map<String, Value>) -> (String, Value) {
        let patch = arguments
            .values()
            .filter_map(Value::as_str)
            .find(|text| text.contains("*** Begin Patch"))
            .or_else(|| arguments.values().find_map(Value::as_str))
            .unwrap_or("");
        let script = format!(
            "apply_patch <<'PATCH'\n{}\nPATCH",
            patch.trim_end_matches('\n')
        );
        let value = if self.argv {
            json!(["bash", "-lc", script])
        } else {
            Value::String(script)
        };
        (self.tool.clone(), json!({ self.argument: value }))
    }
}

/// Which JSON types a parameter's declared `type` allows.
#[derive(Clone, Copy)]
struct Kinds {
    string: bool,
    array: bool,
    object: bool,
}

impl Kinds {
    fn of(declared: Option<&Value>) -> Self {
        let has = |wanted: &str| match declared {
            Some(Value::String(kind)) => kind == wanted,
            Some(Value::Array(kinds)) => kinds.iter().any(|kind| kind == wanted),
            _ => false,
        };
        Self {
            string: has("string"),
            array: has("array"),
            object: has("object"),
        }
    }

    /// An array or object parameter that cannot be a string, so a damaged value is not simply text.
    fn structured(self) -> bool {
        !self.string && (self.array || self.object)
    }

    fn fits(self, value: &Value) -> bool {
        (self.array && value.is_array()) || (self.object && value.is_object())
    }
}

/// `lossy`: also repair what needs a guess (`Options::recovery`).
fn parameter_value(raw: &str, declared: Option<&Value>, lossy: bool, found: &mut Notes) -> Value {
    let text = || Value::String(raw.to_owned());
    if declared.is_some_and(|kind| kind == "string") {
        return text();
    }
    let kinds = Kinds::of(declared);
    let parsed = match serde_json::from_str::<Value>(raw) {
        Ok(parsed) => parsed,
        Err(_) => {
            // A slightly damaged array or object (a trailing comma, single quotes, Python's True/None) is read as written.
            if kinds.structured()
                && let Some(value) = repair_json(raw, lossy).filter(|value| kinds.fits(value))
            {
                found.repaired_arguments += 1;
                return value;
            }
            text()
        }
    };
    if kinds.structured()
        && let Value::String(inner) = &parsed
        && matches!(inner.trim_start().chars().next(), Some('[' | '{'))
    {
        // An array or object written as a JSON string of itself.
        let value = serde_json::from_str::<Value>(inner)
            .ok()
            .or_else(|| repair_json(inner, lossy));
        if let Some(value) = value.filter(|value| kinds.fits(value)) {
            found.repaired_arguments += 1;
            return value;
        }
    }
    if let Some(types) = declared.and_then(Value::as_array)
        && types.iter().any(|kind| kind == "string")
    {
        // Qwen's string parameters are raw text, not JSON string literals.
        // A union may opt into another JSON type, but must not turn a nullable
        // string such as 123 into an undeclared number (or strip its quotes).
        let declared_non_string = types.iter().any(|kind| match kind.as_str() {
            Some("null") => parsed.is_null(),
            Some("boolean") => parsed.is_boolean(),
            Some("number") => parsed.is_number(),
            Some("integer") => parsed.as_f64().is_some_and(|n| n.fract() == 0.0),
            Some("object") => parsed.is_object(),
            Some("array") => parsed.is_array(),
            _ => false,
        });
        if !declared_non_string {
            return text();
        }
    }
    parsed
}

/// A reader for the mechanical slips a model makes inside an array or object argument: a trailing or doubled comma, single
/// quotes, Python's `True`/`False`/`None`, and extra closing brackets at the end. It is only asked about text that is not valid
/// JSON. It never guesses a value and never drops or invents one: a string cut short, an unknown word, a bare string where a
/// member belongs, a missing colon: anything else is not repaired. With `lossy` (`Options::recovery`) it also closes brackets
/// left open at the end of the text and drops a bare string where an object member belongs.
fn repair_json(raw: &str, lossy: bool) -> Option<Value> {
    let text = raw.trim();
    if !text.starts_with(['[', '{']) || text.len() > 1 << 20 {
        return None;
    }
    let mut reader = Lenient {
        chars: text.chars().collect(),
        at: 0,
        lossy,
    };
    let value = reader.value(0).ok()?;
    let rest: String = reader.chars[reader.at.min(reader.chars.len())..]
        .iter()
        .collect();
    rest.trim_matches(|c: char| "]}) \t\r\n".contains(c))
        .is_empty()
        .then_some(value)
}

struct Lenient {
    chars: Vec<char>,
    at: usize,
    lossy: bool,
}

impl Lenient {
    fn peek(&mut self) -> Option<char> {
        while self
            .chars
            .get(self.at)
            .is_some_and(|c| matches!(c, ' ' | '\t' | '\r' | '\n'))
        {
            self.at += 1;
        }
        self.chars.get(self.at).copied()
    }

    fn string(&mut self) -> Result<String, ()> {
        let quote = self.chars[self.at];
        self.at += 1;
        let mut out = String::new();
        while let Some(&c) = self.chars.get(self.at) {
            self.at += 1;
            if c == quote {
                return Ok(out);
            }
            if c != '\\' {
                out.push(c);
                continue;
            }
            let escape = *self.chars.get(self.at).ok_or(())?;
            self.at += 1;
            out.push(match escape {
                '"' | '\'' | '\\' | '/' => escape,
                'b' => '\u{8}',
                'f' => '\u{c}',
                'n' => '\n',
                'r' => '\r',
                't' => '\t',
                'u' => {
                    let mut unit = self.hex4()?;
                    if (0xd800..0xdc00).contains(&unit) {
                        // a surrogate pair: 😀
                        if self.chars.get(self.at) != Some(&'\\')
                            || self.chars.get(self.at + 1) != Some(&'u')
                        {
                            return Err(());
                        }
                        self.at += 2;
                        let low = self.hex4()?;
                        if !(0xdc00..0xe000).contains(&low) {
                            return Err(());
                        }
                        unit = 0x10000 + ((unit - 0xd800) << 10) + (low - 0xdc00);
                    }
                    char::from_u32(unit).ok_or(())?
                }
                _ => return Err(()),
            });
        }
        Err(())
    }

    fn hex4(&mut self) -> Result<u32, ()> {
        let digits: String = self
            .chars
            .get(self.at..self.at + 4)
            .ok_or(())?
            .iter()
            .collect();
        self.at += 4;
        u32::from_str_radix(&digits, 16).map_err(|_| ())
    }

    fn value(&mut self, depth: usize) -> Result<Value, ()> {
        if depth > 64 {
            return Err(());
        }
        match self.peek().ok_or(())? {
            '{' => self.object(depth + 1),
            '[' => self.array(depth + 1),
            '"' | '\'' => self.string().map(Value::String),
            _ => {
                let start = self.at;
                while self
                    .chars
                    .get(self.at)
                    .is_some_and(|c| !c.is_whitespace() && !matches!(c, ',' | ']' | '}' | ':'))
                {
                    self.at += 1;
                }
                let word: String = self.chars[start..self.at].iter().collect();
                match word.as_str() {
                    "true" | "True" => Ok(Value::Bool(true)),
                    "false" | "False" => Ok(Value::Bool(false)),
                    "null" | "None" => Ok(Value::Null),
                    _ => serde_json::from_str::<Value>(&word)
                        .ok()
                        .filter(Value::is_number)
                        .ok_or(()),
                }
            }
        }
    }

    fn object(&mut self, depth: usize) -> Result<Value, ()> {
        self.at += 1;
        let mut members = Map::new();
        loop {
            match self.peek() {
                Some('}') => {
                    self.at += 1;
                    return Ok(Value::Object(members));
                }
                None if self.lossy => return Ok(Value::Object(members)),
                Some(',') => {
                    self.at += 1;
                    continue;
                }
                Some('"' | '\'') => {}
                _ => return Err(()),
            }
            let key = self.string()?;
            match self.peek() {
                Some(':') => {
                    self.at += 1;
                    let value = self.value(depth)?;
                    members.insert(key, value);
                }
                // a bare string where a member belongs is dropped
                Some(',' | '}') | None if self.lossy => {}
                _ => return Err(()),
            }
        }
    }

    fn array(&mut self, depth: usize) -> Result<Value, ()> {
        self.at += 1;
        let mut items = Vec::new();
        loop {
            match self.peek() {
                Some(']') => {
                    self.at += 1;
                    return Ok(Value::Array(items));
                }
                None if self.lossy => return Ok(Value::Array(items)),
                None => return Err(()),
                Some(',') => {
                    self.at += 1;
                    continue;
                }
                Some(_) => {}
            }
            items.push(self.value(depth)?);
            match self.peek() {
                Some(',' | ']') => {}
                None if self.lossy => {}
                _ => return Err(()),
            }
        }
    }
}

/// Where a parameter value in `text` (which starts at the value) ends, and whether the call's `</function>` was left out.
/// The value ends at the first `</parameter>` that is followed, after whitespace, by the next `<parameter=` or
/// `</function>`. The same text inside a value (a file that documents the call format) is part of the value, and so is a close
/// that belongs to a call the value itself quotes (upstream #4078): a `</parameter>` counts only when the quoted openers
/// (`<function=NAME>` followed by `<parameter=` or `</function>`) before it are no more than the `</function>` closers before
/// it. (A value that reopens its own parameter, `</parameter><parameter=NAME>` of the same name, still ends at the first close:
/// it is indistinguishable from a parameter written twice, which is refused as `duplicate tool parameter`, not merged.)
/// Only when no such close exists, and `closes_call` is set, a `</parameter>` followed by `</tool_call>` ends the value and the
/// call (the `</function>` was left out).
fn find_parameter_end(text: &str, closes_call: bool) -> Option<(usize, bool)> {
    scan_parameter_end(text, false)
        .map(|at| (at, false))
        .or_else(|| {
            closes_call
                .then(|| scan_parameter_end(text, true).map(|at| (at, true)))
                .flatten()
        })
}

fn scan_parameter_end(text: &str, call_close: bool) -> Option<usize> {
    let mut balance = QuoteBalance::new(text);
    let mut search = 0;
    while let Some(relative) = text[search..].find("</parameter>") {
        let at = search + relative;
        if balance.opened_before(at) <= balance.closed_before(at) {
            let after = text[at + "</parameter>".len()..].trim_start();
            if after.starts_with("<parameter=")
                || after.starts_with("</function>")
                || (call_close && after.starts_with("</tool_call>"))
            {
                return Some(at);
            }
        }
        search = at + 1;
    }
    None
}

/// Counts, for increasing positions, the calls a value quotes: openers `<function=NAME>` that are followed by `<parameter=` or
/// `</function>` (a bare `<function=` in prose or code is not one), and the `</function>` closers. Both cursors only move
/// forward, so walking every `</parameter>` candidate of a value costs one pass over it.
struct QuoteBalance<'a> {
    text: &'a str,
    opener_at: usize,
    openers: usize,
    closer_at: usize,
    closers: usize,
}

impl<'a> QuoteBalance<'a> {
    fn new(text: &'a str) -> Self {
        Self {
            text,
            opener_at: 0,
            openers: 0,
            closer_at: 0,
            closers: 0,
        }
    }

    /// The end of a quoted opener that starts at `start` (`<function=`), or `None` when it is not one.
    fn opener_end(&self, start: usize) -> Option<usize> {
        let rest = &self.text[start + "<function=".len()..];
        let name = rest.find(|c: char| c == '<' || c == '>' || c.is_whitespace())?;
        if name == 0 || !rest[name..].starts_with('>') {
            return None;
        }
        let after = &rest[name + 1..];
        let follower = after.trim_start();
        let skipped = after.len() - follower.len();
        let token = if follower.starts_with("<parameter=") {
            "<parameter=".len()
        } else if follower.starts_with("</function>") {
            "</function>".len()
        } else {
            return None;
        };
        Some(start + "<function=".len() + name + 1 + skipped + token)
    }

    /// Quoted openers that end at or before `at`.
    fn opened_before(&mut self, at: usize) -> usize {
        while let Some(relative) = self.text[self.opener_at..].find("<function=") {
            let start = self.opener_at + relative;
            match self.opener_end(start) {
                Some(end) if end <= at => {
                    self.openers += 1;
                    self.opener_at = end;
                }
                Some(_) => break,
                None if start + "<function=".len() > at => break,
                None => self.opener_at = start + 1,
            }
        }
        self.openers
    }

    /// `</function>` closers that end at or before `at`.
    fn closed_before(&mut self, at: usize) -> usize {
        while let Some(relative) = self.text[self.closer_at..].find("</function>") {
            let end = self.closer_at + relative + "</function>".len();
            if end > at {
                break;
            }
            self.closers += 1;
            self.closer_at = end;
        }
        self.closers
    }
}

#[cfg(test)]
mod tests {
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
}
