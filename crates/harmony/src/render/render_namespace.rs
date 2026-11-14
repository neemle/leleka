//! Harmony prompt renderer: assembles system, developer, user, assistant and tool messages into the gpt-oss prompt,
//! and renders the tool namespace (TypeScript-like definitions of tools and their parameters) with an output buffer.

use super::{
    HarmonyError, Message, Out, RenderOptions, Role, SENTINELS, Tool, ToolCall, Value, as_concat_str, err, render_type,
    required_names, to_json, truthy,
};

pub(super) fn render_namespace(name: &str, tools: &[Tool]) -> Result<String, HarmonyError> {
    let mut out = format!("## {name}\n\nnamespace {name} {{\n\n");
    for tool in tools {
        render_tool_definition(&mut out, tool)?;
    }
    out.push_str(&format!("}} // namespace {name}"));
    Ok(out)
}

fn render_tool_definition(out: &mut String, tool: &Tool) -> Result<(), HarmonyError> {
    if let Some(description) = &tool.description {
        out.push_str(&format!("// {description}\n"));
    }
    out.push_str(&format!("type {} = ", tool.name));
    let props = tool.parameters.get("properties");
    if truthy(Some(&tool.parameters)) && truthy(props) {
        let props = props
            .and_then(Value::as_object)
            .ok_or_else(|| err("tool parameters: properties must be an object"))?;
        let required = required_names(&tool.parameters)?;
        out.push_str("(_: {\n");
        let last = props.len() - 1;
        for (i, (param, spec)) in props.iter().enumerate() {
            render_tool_parameter(out, param, spec, required.contains(param))?;
            out.push_str(if i != last { ",\n" } else { "\n" });
        }
        out.push_str("}) => any;\n\n");
    } else {
        out.push_str("() => any;\n\n");
    }
    Ok(())
}

fn render_tool_parameter(out: &mut String, param: &str, spec: &Value, required: bool) -> Result<(), HarmonyError> {
    if truthy(spec.get("description")) {
        out.push_str(&format!(
            "// {}\n",
            as_concat_str(&spec["description"], "a description")?
        ));
    }
    out.push_str(param);
    if !required {
        out.push('?');
    }
    out.push_str(": ");
    out.push_str(&render_type(spec)?);
    if let Some(default) = spec.get("default") {
        render_parameter_default(out, spec, default)?;
    }
    Ok(())
}

fn render_parameter_default(out: &mut String, spec: &Value, default: &Value) -> Result<(), HarmonyError> {
    if truthy(spec.get("enum")) {
        out.push_str(", // default: ");
        out.push_str(&as_concat_str(default, "a default")?);
    } else if truthy(spec.get("oneOf")) {
        out.push_str("// default: ");
        out.push_str(&as_concat_str(default, "a default")?);
    } else {
        out.push_str(", // default: ");
        out.push_str(&to_json(default));
    }
    Ok(())
}

impl Out {
    pub(super) fn new(sentinel: bool) -> Self {
        Self {
            s: String::new(),
            sentinel,
        }
    }

    pub(super) fn lit(&mut self, template: &str) {
        if self.sentinel {
            let mut mapped = template.to_owned();
            for (character, marker) in SENTINELS {
                mapped = mapped.replace(marker, &character.to_string());
            }
            self.s.push_str(&mapped);
        } else {
            self.s.push_str(template);
        }
    }

    pub(super) fn text(&mut self, caller_text: &str) {
        if self.sentinel {
            self.s.extend(caller_text.chars().map(|c| {
                if SENTINELS.iter().any(|(s, _)| *s == c) {
                    '\u{FFFD}'
                } else {
                    c
                }
            }));
        } else {
            self.s.push_str(caller_text);
        }
    }
}
/// Render `messages` and `tools` as the gpt-oss prompt.
pub fn render(
    messages: &[Message],
    tools: &[Tool],
    options: &RenderOptions,
) -> Result<String, HarmonyError> {
    let mut out = Out::new(options.sentinel_markers);
    write_system_message(&mut out, tools, options);
    // the first system or developer message carries the developer instructions
    let (developer, rest) = split_developer(messages);
    write_developer_message(&mut out, &developer, tools)?;

    let mut last_tool_call: Option<String> = None;
    for (index, message) in rest.iter().enumerate() {
        let is_last = index + 1 == rest.len();
        render_message(&mut out, message, is_last, options, &mut last_tool_call)?;
    }
    if options.add_generation_prompt {
        out.lit("<|start|>assistant");
    }
    Ok(out.s)
}

fn write_system_message(out: &mut Out, tools: &[Tool], options: &RenderOptions) {
    out.lit("<|start|>system<|message|>");
    out.text(
        options
            .model_identity
            .as_deref()
            .unwrap_or("You are ChatGPT, a large language model trained by OpenAI."),
    );
    out.lit("\nKnowledge cutoff: 2024-06\n");
    if options.omit_date {
        out.lit("\n");
    } else {
        out.text(&format!("Current date: {}\n\n", options.current_date));
    }
    out.text(&format!("Reasoning: {}\n\n", options.reasoning_effort));
    out.lit("# Valid channels: analysis, commentary, final. Channel must be included for every message.");
    if !tools.is_empty() {
        out.lit("\nCalls to these tools must go to the commentary channel: 'functions'.");
    }
    out.lit("<|end|>");
}

fn split_developer(messages: &[Message]) -> (String, &[Message]) {
    match messages.first() {
        Some(m) if matches!(m.role, Role::Developer | Role::System) => {
            (m.content.clone().unwrap_or_default(), &messages[1..])
        }
        _ => (String::new(), messages),
    }
}

fn write_developer_message(out: &mut Out, developer: &str, tools: &[Tool]) -> Result<(), HarmonyError> {
    if developer.is_empty() && tools.is_empty() {
        return Ok(());
    }
    out.lit("<|start|>developer<|message|>");
    if !developer.is_empty() {
        out.lit("# Instructions\n\n");
        out.text(developer);
    }
    if !tools.is_empty() {
        out.lit("\n\n# Tools\n\n");
        out.text(&render_namespace("functions", tools)?);
    }
    out.lit("<|end|>");
    Ok(())
}

fn render_message(
    out: &mut Out,
    message: &Message,
    is_last: bool,
    options: &RenderOptions,
    last_tool_call: &mut Option<String>,
) -> Result<(), HarmonyError> {
    match message.role {
        Role::Assistant => render_assistant(out, message, is_last, options, last_tool_call)?,
        Role::Tool => render_tool_reply(out, message, last_tool_call.as_deref())?,
        Role::User => render_user(out, message)?,
        // later system or developer messages are not rendered, as in the template
        Role::System | Role::Developer => {}
    }
    Ok(())
}

fn render_assistant(
    out: &mut Out,
    message: &Message,
    is_last: bool,
    options: &RenderOptions,
    last_tool_call: &mut Option<String>,
) -> Result<(), HarmonyError> {
    if let Some(call) = message.tool_calls.first() {
        render_tool_call(out, message, call)?;
        *last_tool_call = Some(call.name.clone());
        return Ok(());
    }
    let content = read_assistant_text(message)?;
    let closing = is_last && !options.add_generation_prompt;
    render_final(out, message, content, closing);
    if !closing {
        *last_tool_call = None;
    }
    Ok(())
}

/// The content of an assistant message without a tool call; the thinking must not forge channel markers.
fn read_assistant_text(message: &Message) -> Result<&str, HarmonyError> {
    let content = message
        .content
        .as_deref()
        .ok_or_else(|| err("an assistant message needs content"))?;
    if let Some(thinking) = &message.thinking
        && (thinking.contains("<|channel|>analysis<|message|>")
            || thinking.contains("<|channel|>final<|message|>"))
    {
        return Err(err("thinking must not contain channel markers"));
    }
    Ok(content)
}

/// The assistant's answer: the closing message of the conversation ends in `<|return|>`, any other in `<|end|>`.
fn render_final(out: &mut Out, message: &Message, content: &str, closing: bool) {
    if closing {
        if let Some(thinking) = &message.thinking {
            out.lit("<|start|>assistant<|channel|>analysis<|message|>");
            out.text(thinking);
            out.lit("<|end|>");
        }
        out.lit("<|start|>assistant<|channel|>final<|message|>");
        out.text(content);
        out.lit("<|return|>");
    } else {
        out.lit("<|start|>assistant<|channel|>final<|message|>");
        out.text(content);
        out.lit("<|end|>");
    }
}

fn render_tool_call(out: &mut Out, message: &Message, call: &ToolCall) -> Result<(), HarmonyError> {
    let content = message.content.as_deref().filter(|c| !c.is_empty());
    let thinking = message.thinking.as_deref().filter(|c| !c.is_empty());
    match (content, thinking) {
        (Some(_), Some(_)) => {
            return Err(err(
                "an assistant message with tool calls cannot have both content and thinking",
            ));
        }
        (Some(text), None) | (None, Some(text)) => {
            out.lit("<|start|>assistant<|channel|>analysis<|message|>");
            out.text(text);
            out.lit("<|end|>");
        }
        (None, None) => {}
    }
    out.lit("<|start|>assistant to=functions.");
    out.text(&call.name);
    out.lit("<|channel|>commentary ");
    out.text(call.content_type.as_deref().unwrap_or("json"));
    out.lit("<|message|>");
    out.text(&to_json(&call.arguments));
    out.lit("<|call|>");
    Ok(())
}

fn render_tool_reply(out: &mut Out, message: &Message, last_tool_call: Option<&str>) -> Result<(), HarmonyError> {
    let Some(name) = last_tool_call else {
        return Err(err(
            "a tool message needs an earlier assistant message with a tool call",
        ));
    };
    let content = message
        .content
        .as_deref()
        .ok_or_else(|| err("a tool message needs content"))?;
    out.lit("<|start|>functions.");
    out.text(name);
    out.lit(" to=assistant<|channel|>commentary<|message|>");
    out.text(&to_json(&Value::String(content.to_owned())));
    out.lit("<|end|>");
    Ok(())
}

fn render_user(out: &mut Out, message: &Message) -> Result<(), HarmonyError> {
    out.lit("<|start|>user<|message|>");
    out.text(
        message
            .content
            .as_deref()
            .ok_or_else(|| err("a user message needs content"))?,
    );
    out.lit("<|end|>");
    Ok(())
}
