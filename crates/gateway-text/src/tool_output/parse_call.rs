//! Reading one tool call: `parse_call` reads the parameters up to the closing `</function>` (and `</tool_call>`),
//! resolves the declared tool, and tells whether another call of the same wrapper follows. `Wrapping` says how the call
//! is framed.

use super::{
    Kinds, Map, Notes, Options, PatchShell, Segment, Value, find_parameter_end, is_declared, is_tool_name, json,
    parameter_value, read_opener,
};

/// Whether `tail` (after a call's `</function>`) opens another call in the same wrapper (`Options::recovery`).
pub(super) fn starts_batched_call(tail: &str, tools: &[Value]) -> bool {
    tail.starts_with("<function=") || opens_declared_parameter(tail, tools)
}

/// Whether `tail` opens `<parameter=NAME>` with a name some declared tool has.
fn opens_declared_parameter(tail: &str, tools: &[Value]) -> bool {
    let Some(after) = tail.strip_prefix("<parameter=") else {
        return false;
    };
    after
        .find('>')
        .is_some_and(|end| is_declared(&after[..end], tools))
}

/// How the call is framed: `closes_call` and `is_bare`, see [`parse_call`].
#[derive(Clone, Copy)]
pub(super) struct Wrapping {
    pub(super) closes_call: bool,
    pub(super) is_bare: bool,
}

impl Wrapping {
    /// A call inside `<tool_call>` ... `</tool_call>`.
    pub(super) fn wrapped(closes_call: bool) -> Self {
        Self {
            closes_call,
            is_bare: false,
        }
    }

    /// A call with no `<tool_call>` opener.
    pub(super) fn bare(closes_call: bool) -> Self {
        Self {
            closes_call,
            is_bare: true,
        }
    }
}

/// The next call, and how much of `text` (which starts after `<tool_call>`, or at `<function=` when `bare`) it used,
/// and whether another call of the same wrapper follows (`Options::recovery`). `closes_call`: a `</parameter>` followed
/// by `</tool_call>` may end a call whose `</function>` was left out (only when no `</parameter>` that is followed by
/// `<parameter=` or `</function>` ends the value; see `find_parameter_end`).
pub(super) fn parse_call(
    text: &str,
    tools: &[Value],
    options: Options,
    wrapping: Wrapping,
    notes: &mut Notes,
) -> Result<(Segment, usize, bool), String> {
    let (name, offset) = read_opener(text, tools, options)?;
    if name.is_empty() {
        return Err("tool call function name is empty".to_owned());
    }
    let (tool, patch_shell) = resolve_tool(tools, name)?;
    let mut scan = CallScan::new(text, tools, options, wrapping, offset);
    while scan.step(tool)? {}
    notes.absorb(&scan.found);
    let (offset, more) = (scan.offset, scan.more);
    Ok((
        call_segment(name, scan.arguments, patch_shell),
        offset,
        more,
    ))
}

/// The call as parsed, or as the shell tool that runs an undeclared `apply_patch`.
fn call_segment(
    name: &str,
    arguments: Map<String, Value>,
    patch_shell: Option<PatchShell>,
) -> Segment {
    if let Some(shell) = &patch_shell {
        let (name, arguments) = shell.rewrite(&arguments);
        return Segment::Call { name, arguments };
    }
    Segment::Call {
        name: name.to_owned(),
        arguments: Value::Object(arguments),
    }
}

/// The declared tool called `name`, or the shell tool that runs an undeclared `apply_patch`.
fn resolve_tool<'t>(
    tools: &'t [Value],
    name: &str,
) -> Result<(Option<&'t Value>, Option<PatchShell>), String> {
    let tool = find_tool(tools, name);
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
    Ok((tool, patch_shell))
}

/// The declared tool called `name`.
fn find_tool<'t>(tools: &'t [Value], name: &str) -> Option<&'t Value> {
    tools
        .iter()
        .find(|tool| tool.get("name").and_then(Value::as_str) == Some(name))
}

/// The declared JSON type of `parameter` in the schema of `tool`.
fn declared_type<'t>(tool: Option<&'t Value>, parameter: &str) -> Option<&'t Value> {
    tool.and_then(|tool| tool.get("parameters"))
        .and_then(|value| value.get("properties"))
        .and_then(|value| value.get(parameter))
        .and_then(|value| value.get("type"))
}

/// The state of one call being read: the text, how far it is consumed, and what was found so far.
struct CallScan<'a> {
    text: &'a str,
    tools: &'a [Value],
    options: Options,
    closes_call: bool,
    bare: bool,
    offset: usize,
    arguments: Map<String, Value>,
    found: Notes,
    more: bool,
}

impl<'a> CallScan<'a> {
    /// `wrapping`: the framing of `parse_call`.
    fn new(
        text: &'a str,
        tools: &'a [Value],
        options: Options,
        wrapping: Wrapping,
        offset: usize,
    ) -> Self {
        Self {
            text,
            tools,
            options,
            closes_call: wrapping.closes_call,
            bare: wrapping.is_bare,
            offset,
            arguments: Map::new(),
            found: Notes::default(),
            more: false,
        }
    }

    fn skip_space(&mut self) {
        let rest = &self.text[self.offset..];
        self.offset += rest.len() - rest.trim_start().len();
    }

    /// Reads one parameter or the closing `</function>`; `Ok(false)` once the call is complete.
    fn step(&mut self, tool: Option<&Value>) -> Result<bool, String> {
        self.skip_space();
        let text = self.text;
        let rest = &text[self.offset..];
        if let Some(after) = rest.strip_prefix("</function>") {
            self.close_function(after)?;
            return Ok(false);
        }
        self.read_parameter(rest, tool)
    }

    fn close_function(&mut self, after: &str) -> Result<(), String> {
        self.offset += "</function>".len();
        self.offset += after.len() - after.trim_start().len();
        let text = self.text;
        let tail = &text[self.offset..];
        if tail.starts_with("</tool_call>") {
            self.offset += "</tool_call>".len();
        } else if self.bare {
            // no wrapper: the call ends here
        } else if self.options.recovery && starts_batched_call(tail, self.tools) {
            self.more = true;
        } else if starts_next_call(tail) || (self.options.natural_stop && tail.is_empty()) {
            // The wrapper's closer was left out and the next call's opener, or the end of a generation that stopped by
            // itself, shows that the call is whole.
            self.found.closers_supplied += 1;
        } else {
            return Err("tool call is missing </tool_call>".to_owned());
        }
        Ok(())
    }

    /// Reads `<parameter=NAME>VALUE</parameter>`; `Ok(false)` when a `</tool_call>` after it closes the call.
    fn read_parameter(&mut self, rest: &str, tool: Option<&Value>) -> Result<bool, String> {
        let parameter = parameter_name(rest)?;
        self.offset += "<parameter=".len() + parameter.len() + 1;
        let (value, value_end, call_closed) = self.parameter_text()?;
        let declared = declared_type(tool, parameter);
        let parsed = parameter_value(value, declared, self.options.recovery, &mut self.found);
        self.store_argument(parameter, parsed)?;
        self.offset += value_end + "</parameter>".len();
        if call_closed {
            self.close_after_parameter();
        }
        Ok(!call_closed)
    }

    /// The text of the parameter at the offset without its edge newlines, its length up to `</parameter>`, and
    /// whether a `</tool_call>` follows that closes the call.
    fn parameter_text(&self) -> Result<(&'a str, usize, bool), String> {
        let text = self.text;
        let (value_end, call_closed) =
            find_parameter_end(&text[self.offset..], self.closes_call && !self.bare)
                .ok_or("tool parameter is incomplete")?;
        let mut value = &text[self.offset..self.offset + value_end];
        value = value.strip_prefix('\n').unwrap_or(value);
        value = value.strip_suffix('\n').unwrap_or(value);
        Ok((value, value_end, call_closed))
    }

    fn store_argument(&mut self, parameter: &str, parsed: Value) -> Result<(), String> {
        if self
            .arguments
            .insert(parameter.to_owned(), parsed)
            .is_some()
        {
            return Err(format!("duplicate tool parameter: {parameter}"));
        }
        Ok(())
    }

    /// `</parameter>` and then `</tool_call>`: the `</function>` was left out.
    fn close_after_parameter(&mut self) {
        self.skip_space();
        self.offset += "</tool_call>".len();
        self.found.closers_supplied += 1;
    }
}

/// The name in `<parameter=NAME>` at the start of `rest`.
fn parameter_name(rest: &str) -> Result<&str, String> {
    let after = rest
        .strip_prefix("<parameter=")
        .ok_or("tool call has an invalid parameter or is incomplete")?;
    let end = after.find('>').ok_or("tool parameter name is incomplete")?;
    let parameter = &after[..end];
    if parameter.is_empty() {
        return Err("tool parameter name is empty".to_owned());
    }
    Ok(parameter)
}

/// Whether `tail` starts the next call: `<tool_call>` and then `<function=NAME>`.
pub(super) fn starts_next_call(tail: &str) -> bool {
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

/// The shell tool of a Codex-style agent: `exec_command {cmd}`, `shell_command {command}` or `shell {command: [..]}`.
pub(super) fn patch_shell(tools: &[Value]) -> Option<PatchShell> {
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
        let Some(tool) = find_tool(tools, tool_name) else {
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
    /// The patch text is the parameter that holds `*** Begin Patch` (else the first one); the call becomes the heredoc
    /// form.
    pub(super) fn rewrite(&self, arguments: &Map<String, Value>) -> (String, Value) {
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

impl Kinds {
    pub(super) fn of(declared: Option<&Value>) -> Self {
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
    pub(super) fn structured(self) -> bool {
        !self.string && (self.array || self.object)
    }

    pub(super) fn fits(self, value: &Value) -> bool {
        (self.array && value.is_array()) || (self.object && value.is_object())
    }
}
