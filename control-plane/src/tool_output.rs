//! Complete Qwen tool-call parsing for the pinned Strata chat-template format.
//! A call is publishable only after its function and outer call delimiters close.

use serde_json::{Map, Value, json};

#[derive(Debug, PartialEq)]
pub enum Segment {
    Text(String),
    Call { name: String, arguments: Value },
}

pub struct Incremental<'a> {
    tools: &'a [Value],
    buffer: String,
    in_call: bool,
    after_call: bool,
}

impl<'a> Incremental<'a> {
    pub fn new(tools: &'a [Value]) -> Self {
        Self {
            tools,
            buffer: String::new(),
            in_call: false,
            after_call: false,
        }
    }

    pub fn feed(&mut self, delta: &str) -> Result<Vec<Segment>, String> {
        self.buffer.push_str(delta);
        let mut out = Vec::new();
        loop {
            if self.after_call && !self.in_call {
                self.buffer = self.buffer.trim_start_matches('\n').to_owned();
                if !self.buffer.is_empty() {
                    self.after_call = false;
                }
            }
            if self.in_call {
                if self.buffer.len() > 16 * 1024 * 1024 {
                    return Err("tool call exceeds the 16 MiB streaming buffer".into());
                }
                let mut search = 0;
                let mut completed = None;
                while let Some(relative) = self.buffer[search..].find("</tool_call>") {
                    let end = search + relative + "</tool_call>".len();
                    let candidate = format!("<tool_call>{}", &self.buffer[..end]);
                    if let Ok(mut parsed) = parse_complete(&candidate, self.tools)
                        && parsed.len() == 1
                        && matches!(parsed[0], Segment::Call { .. })
                    {
                        completed = Some((end, parsed.remove(0)));
                        break;
                    }
                    search = end;
                }
                let Some((end, call)) = completed else {
                    break;
                };
                out.push(call);
                self.buffer.drain(..end);
                self.in_call = false;
                self.after_call = true;
            } else if let Some(start) = self.buffer.find("<tool_call>") {
                let prefix = self.buffer[..start].trim_end_matches('\n');
                if !prefix.is_empty() {
                    out.push(Segment::Text(prefix.to_owned()));
                }
                self.buffer.drain(..start + "<tool_call>".len());
                self.in_call = true;
            } else {
                let mut safe = self.buffer.len() - held_tag_prefix(&self.buffer, "<tool_call>");
                while safe > 0 && self.buffer.as_bytes()[safe - 1] == b'\n' {
                    safe -= 1;
                }
                if safe > 0 {
                    out.push(Segment::Text(self.buffer[..safe].to_owned()));
                    self.buffer.drain(..safe);
                }
                break;
            }
        }
        Ok(out)
    }

    pub fn finish(mut self) -> Result<Vec<Segment>, String> {
        if self.in_call {
            return Err("generation ended inside a tool call".into());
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

pub fn parse_complete(mut text: &str, tools: &[Value]) -> Result<Vec<Segment>, String> {
    let mut segments = Vec::new();
    while let Some(start) = text.find("<tool_call>") {
        let prefix = text[..start].trim_end_matches('\n');
        if !prefix.is_empty() {
            segments.push(Segment::Text(prefix.to_owned()));
        }
        let (call, consumed) = parse_call(&text[start + "<tool_call>".len()..], tools)?;
        segments.push(call);
        text = &text[start + "<tool_call>".len() + consumed..];
        text = text.trim_start_matches('\n');
    }
    if !text.is_empty() {
        segments.push(Segment::Text(text.to_owned()));
    }
    Ok(segments)
}

fn parse_call(text: &str, tools: &[Value]) -> Result<(Segment, usize), String> {
    let mut offset = text.len() - text.trim_start().len();
    let rest = &text[offset..];
    let rest = rest
        .strip_prefix("<function=")
        .ok_or("tool call needs <function=NAME>")?;
    let name_end = rest
        .find('>')
        .ok_or("tool call function name is incomplete")?;
    let name = &rest[..name_end];
    if name.is_empty() {
        return Err("tool call function name is empty".to_owned());
    }
    let tool = tools
        .iter()
        .find(|tool| tool.get("name").and_then(Value::as_str) == Some(name));
    // The model sometimes calls `apply_patch` as a function although the agent declared none (Codex runs patches as
    // `apply_patch <<'PATCH'` through its shell tool): run it that way instead of failing the stream, which the agent
    // would only retry into the same call until the turn dies.
    let patch_shell = if tool.is_none() && name == "apply_patch" { patch_shell(tools) } else { None };
    if tool.is_none() && patch_shell.is_none() {
        return Err(format!("undeclared function in tool call: {name}"));
    }
    offset += "<function=".len() + name_end + 1;
    let mut arguments = Map::new();
    loop {
        offset += text[offset..].len() - text[offset..].trim_start().len();
        let rest = &text[offset..];
        if let Some(after) = rest.strip_prefix("</function>") {
            offset += "</function>".len();
            offset += after.len() - after.trim_start().len();
            if !text[offset..].starts_with("</tool_call>") {
                return Err("tool call is missing </tool_call>".to_owned());
            }
            offset += "</tool_call>".len();
            if let Some(shell) = &patch_shell {
                let (name, arguments) = shell.rewrite(&arguments);
                return Ok((Segment::Call { name, arguments }, offset));
            }
            return Ok((
                Segment::Call {
                    name: name.to_owned(),
                    arguments: Value::Object(arguments),
                },
                offset,
            ));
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
        let value_end =
            find_parameter_end(&text[offset..]).ok_or("tool parameter is incomplete")?;
        let mut value = &text[offset..offset + value_end];
        value = value.strip_prefix('\n').unwrap_or(value);
        value = value.strip_suffix('\n').unwrap_or(value);
        let declared = tool
            .and_then(|tool| tool.get("parameters"))
            .and_then(|value| value.get("properties"))
            .and_then(|value| value.get(parameter))
            .and_then(|value| value.get("type"));
        let parsed = parameter_value(value, declared);
        if arguments.insert(parameter.to_owned(), parsed).is_some() {
            return Err(format!("duplicate tool parameter: {parameter}"));
        }
        offset += value_end + "</parameter>".len();
    }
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
    let property = |tool: &Value, name: &str| tool.get("parameters")?.get("properties")?.get(name).and_then(|p| p.get("type")).cloned();
    for (tool_name, argument, argv) in [("exec_command", "cmd", false), ("shell_command", "command", false), ("shell", "command", true)] {
        let Some(tool) = tools.iter().find(|tool| tool.get("name").and_then(Value::as_str) == Some(tool_name)) else { continue };
        if let Some(kind) = property(tool, argument) {
            let is_array = kind == "array";
            if is_array == argv {
                return Some(PatchShell { tool: tool_name.to_owned(), argument, argv });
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
        let script = format!("apply_patch <<'PATCH'\n{}\nPATCH", patch.trim_end_matches('\n'));
        let value = if self.argv { json!([ "bash", "-lc", script ]) } else { Value::String(script) };
        (self.tool.clone(), json!({ self.argument: value }))
    }
}

fn parameter_value(raw: &str, declared: Option<&Value>) -> Value {
    let text = || Value::String(raw.to_owned());
    if declared.is_some_and(|kind| kind == "string") {
        return text();
    }
    let parsed = serde_json::from_str(raw).unwrap_or_else(|_| text());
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

fn find_parameter_end(text: &str) -> Option<usize> {
    let mut search = 0;
    while let Some(relative) = text[search..].find("</parameter>") {
        let at = search + relative;
        let after = text[at + "</parameter>".len()..].trim_start();
        if after.starts_with("<parameter=") || after.starts_with("</function>") {
            return Some(at);
        }
        search = at + 1;
    }
    None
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
        let output = format!("<tool_call>\n<function=apply_patch>\n<parameter=input>\n{patch}\n</parameter>\n</function>\n</tool_call>");
        let exec = [json!({"name":"exec_command","parameters":{"properties":{"cmd":{"type":"string"},"workdir":{"type":"string"}}}})];
        assert_eq!(
            parse_complete(&output, &exec).unwrap(),
            vec![Segment::Call { name: "exec_command".into(), arguments: json!({"cmd": format!("apply_patch <<'PATCH'\n{patch}\nPATCH")}) }]
        );
        let shell = [json!({"name":"shell","parameters":{"properties":{"command":{"type":"array"}}}})];
        assert_eq!(
            parse_complete(&output, &shell).unwrap(),
            vec![Segment::Call { name: "shell".into(), arguments: json!({"command": ["bash", "-lc", format!("apply_patch <<'PATCH'\n{patch}\nPATCH")]}) }]
        );
        // a declared apply_patch is left alone, and with no shell tool the call is still an error
        let declared = [json!({"name":"apply_patch","parameters":{"properties":{"input":{"type":"string"}}}})];
        assert_eq!(
            parse_complete(&output, &declared).unwrap(),
            vec![Segment::Call { name: "apply_patch".into(), arguments: json!({"input": patch}) }]
        );
        let none = [json!({"name":"write_stdin","parameters":{"properties":{"chars":{"type":"string"}}}})];
        assert!(parse_complete(&output, &none).unwrap_err().contains("undeclared function"));
    }

    #[test]
    fn other_undeclared_functions_still_fail() {
        let exec = [json!({"name":"exec_command","parameters":{"properties":{"cmd":{"type":"string"}}}})];
        let output = "<tool_call>\n<function=nope>\n<parameter=x>\n1\n</parameter>\n</function>\n</tool_call>";
        assert!(parse_complete(output, &exec).unwrap_err().contains("undeclared function in tool call: nope"));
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
}
