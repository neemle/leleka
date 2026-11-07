//! Supported text subset of the pinned Strata Qwen chat template.
//! The no-tool path and a representative tool continuation are byte-for-byte
//! checked against upstream golden cases. Tool definitions are adapted from
//! Responses function objects.
use serde_json::Value;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Role {
    System,
    Developer,
    User,
    Assistant,
}

#[derive(Clone, Copy, Debug)]
pub struct Message<'a> {
    pub role: Role,
    pub content: &'a str,
    pub reasoning: Option<&'a str>,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Effort {
    None,
    Low,
    Medium,
    High,
    #[default]
    XHigh,
}

const XHIGH: &str = "Reasoning effort is set to xhigh. Please think carefully through the task, validate key \
    assumptions, consider plausible alternatives, and prioritize correctness, consistency, and clarity in the final \
    answer.";
const LOW: &str = "Reasoning effort is set to low. Keep your thinking brief and focused, moving directly to the \
    conclusion without unnecessary elaboration.";

pub fn render(messages: &[Message<'_>], effort: Effort) -> Result<String, &'static str> {
    render_with_tools(messages, effort, &[])
}

const TOOLS_FOOTER: &str = "\
\n</tools>\n\nIf you choose to call a function ONLY reply in the following format with NO suffix:\n\
\n<tool_call>\n<function=example_function_name>\n<parameter=example_parameter_1>\nvalue_1\n\
</parameter>\n<parameter=example_parameter_2>\nThis is the value for the second parameter\nthat can \
span\nmultiple lines\n</parameter>\n</function>\n</tool_call>\n\n<IMPORTANT>\nReminder:\n- Function \
calls MUST follow the specified format: an inner <function=...></function> block must be nested \
within <tool_call></tool_call> XML tags\n- Required parameters MUST be specified\n- You may provide \
optional reasoning for your function call in natural language BEFORE the function call, but NOT \
after\n- If there is no function call available, answer the question like normal with your current \
knowledge and do not tell the user about function calls\n</IMPORTANT>";

/// The index of the first message that is not system or developer; those must all come first and a user message
/// must come last.
fn first_non_system(messages: &[Message<'_>]) -> Result<usize, &'static str> {
    if messages.is_empty() {
        return Err("prompt needs a message");
    }
    let first_non_system = messages
        .iter()
        .position(|message| !matches!(message.role, Role::System | Role::Developer))
        .unwrap_or(messages.len());
    if first_non_system == messages.len()
        || messages[first_non_system..]
            .iter()
            .any(|message| matches!(message.role, Role::System | Role::Developer))
    {
        return Err("system and developer messages must be at the beginning");
    }
    if messages
        .last()
        .is_none_or(|message| message.role != Role::User)
    {
        return Err("generation needs a final user message");
    }
    Ok(first_non_system)
}

/// One tool definition as the template prints it.
fn push_tool(prompt: &mut String, tool: &Value) -> Result<(), &'static str> {
    let name = tool
        .get("name")
        .and_then(Value::as_str)
        .ok_or("tool needs a name")?;
    prompt.push('\n');
    prompt.push_str("{\"type\": \"function\", \"function\": {\"name\": ");
    prompt.push_str(&serde_json::to_string(name).expect("string JSON"));
    if let Some(description) = tool.get("description").and_then(Value::as_str) {
        prompt.push_str(", \"description\": ");
        prompt.push_str(&serde_json::to_string(description).expect("string JSON"));
    }
    if let Some(parameters) = tool.get("parameters") {
        prompt.push_str(", \"parameters\": ");
        write_template_json(parameters, prompt);
    }
    if let Some(strict) = tool.get("strict") {
        prompt.push_str(", \"strict\": ");
        write_template_json(strict, prompt);
    }
    prompt.push_str("}}");
    Ok(())
}

/// The `# Tools` section of the system block.
fn push_tools(prompt: &mut String, instruction: &str, tools: &[Value]) -> Result<(), &'static str> {
    if !instruction.is_empty() {
        prompt.push_str("\n\n");
    }
    prompt.push_str("# Tools\n\nYou have access to the following functions:\n\n<tools>");
    for tool in tools {
        push_tool(prompt, tool)?;
    }
    prompt.push_str(TOOLS_FOOTER);
    Ok(())
}

/// The system block: effort instruction, tool section and the joined system messages.
fn push_system_block(
    prompt: &mut String,
    instruction: &str,
    system: &str,
    tools: &[Value],
) -> Result<(), &'static str> {
    if instruction.is_empty() && system.is_empty() && tools.is_empty() {
        return Ok(());
    }
    prompt.push_str("<|im_start|>system\n");
    prompt.push_str(instruction);
    if !tools.is_empty() {
        push_tools(prompt, instruction, tools)?;
    }
    if !system.is_empty() && (!instruction.is_empty() || !tools.is_empty()) {
        prompt.push_str("\n\n");
    }
    prompt.push_str(system);
    prompt.push_str("<|im_end|>\n");
    Ok(())
}

/// The user and assistant turns after the system block.
fn push_turns(prompt: &mut String, turns: &[Message<'_>]) {
    for message in turns {
        match message.role {
            Role::User => {
                prompt.push_str("<|im_start|>user\n");
                prompt.push_str(message.content.trim());
                prompt.push_str("<|im_end|>\n");
            }
            Role::Assistant => {
                prompt.push_str("<|im_start|>assistant\n<think>\n");
                prompt.push_str(message.reasoning.unwrap_or("").trim());
                prompt.push_str("\n</think>\n\n");
                prompt.push_str(message.content.trim());
                prompt.push_str("<|im_end|>\n");
            }
            Role::System | Role::Developer => unreachable!(),
        }
    }
}

pub fn render_with_tools(
    messages: &[Message<'_>],
    effort: Effort,
    tools: &[Value],
) -> Result<String, &'static str> {
    let first_non_system = first_non_system(messages)?;
    let system = messages[..first_non_system]
        .iter()
        .map(|message| message.content.trim())
        .filter(|content| !content.is_empty())
        .collect::<Vec<_>>()
        .join("\n");
    let instruction = match effort {
        Effort::None | Effort::Medium => "",
        Effort::Low => LOW,
        Effort::High | Effort::XHigh => XHIGH,
    };
    let mut prompt = String::new();
    push_system_block(&mut prompt, instruction, &system, tools)?;
    push_turns(&mut prompt, &messages[first_non_system..]);
    prompt.push_str("<|im_start|>assistant\n<think>\n");
    if effort == Effort::None {
        prompt.push_str("\n</think>\n\n");
    }
    Ok(prompt)
}

/// The keys of a JSON-schema-like object in template order: `type` first when the object has one.
fn template_keys(fields: &serde_json::Map<String, Value>) -> Vec<&String> {
    let mut keys = fields.keys().collect::<Vec<_>>();
    if fields.contains_key("type") {
        let priority = |key: &str| match key {
            "type" => 0,
            "properties" => 1,
            "required" => 2,
            "items" => 3,
            "enum" => 4,
            "description" => 5,
            "additionalProperties" => 6,
            _ => 7,
        };
        keys.sort_by_key(|key| (priority(key), key.as_str()));
    }
    keys
}

fn write_template_json(value: &Value, output: &mut String) {
    match value {
        Value::Object(fields) => {
            output.push('{');
            for (index, key) in template_keys(fields).into_iter().enumerate() {
                if index > 0 {
                    output.push_str(", ");
                }
                output.push_str(&serde_json::to_string(key).expect("object key JSON"));
                output.push_str(": ");
                write_template_json(&fields[key], output);
            }
            output.push('}');
        }
        Value::Array(items) => {
            output.push('[');
            for (index, item) in items.iter().enumerate() {
                if index > 0 {
                    output.push_str(", ");
                }
                write_template_json(item, output);
            }
            output.push(']');
        }
        _ => output.push_str(&value.to_string()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::{Value, json};

    fn golden_cases() -> Vec<Value> {
        serde_json::from_str(include_str!("../../../engine/strata/serve/chat_golden.json")).unwrap()
    }

    fn golden_messages(case: &Value) -> Vec<Message<'_>> {
        case["messages"]
            .as_array()
            .unwrap()
            .iter()
            .map(|message| Message {
                role: match message["role"].as_str().unwrap() {
                    "system" => Role::System,
                    "developer" => Role::Developer,
                    "user" => Role::User,
                    "assistant" => Role::Assistant,
                    role => panic!("unsupported role: {role}"),
                },
                content: message["content"].as_str().unwrap(),
                reasoning: message["reasoning_content"].as_str(),
            })
            .collect::<Vec<_>>()
    }

    fn assert_text_case_matches(golden: &[Value], name: &str) {
        let case = golden.iter().find(|case| case["name"] == name).unwrap();
        let messages = golden_messages(case);
        let effort = if name == "thinking disabled" {
            Effort::None
        } else {
            Effort::XHigh
        };
        assert_eq!(
            render(&messages, effort).unwrap(),
            case["rendered"],
            "{name}"
        );
    }

    #[test]
    fn text_prompt_matches_upstream_golden_bytes() {
        let golden = golden_cases();
        for name in [
            "single user",
            "system + user",
            "multi-turn",
            "assistant with thinking",
            "unicode content",
            "empty user",
            "whitespace and newlines",
            "thinking disabled",
        ] {
            assert_text_case_matches(&golden, name);
        }
    }

    fn weather_messages() -> [Message<'static>; 4] {
        [
            Message {
                role: Role::User,
                content: "Weather in Oslo?",
                reasoning: None,
            },
            Message {
                role: Role::Assistant,
                content: "<tool_call>\n<function=get_weather>\n<parameter=city>\nOslo\n</parameter>\n\
                    </function>\n</tool_call>",
                reasoning: None,
            },
            Message {
                role: Role::User,
                content: "<tool_response>\n{\"temp\": 3}\n</tool_response>",
                reasoning: None,
            },
            Message {
                role: Role::User,
                content: "And in Bergen?",
                reasoning: None,
            },
        ]
    }

    #[test]
    fn representative_tool_prompt_matches_upstream_golden_bytes() {
        let golden = golden_cases();
        let case = golden
            .iter()
            .find(|case| case["name"] == "tool call and response")
            .unwrap();
        let function = &case["tools"][0]["function"];
        let tools = [json!({
            "type":"function", "name":function["name"], "description":function["description"],
            "parameters":function["parameters"]
        })];
        let messages = weather_messages();
        assert_eq!(
            render_with_tools(&messages, Effort::XHigh, &tools).unwrap(),
            case["rendered"]
        );
    }

    #[test]
    fn rejects_unrepresentable_message_order() {
        let system = Message {
            role: Role::System,
            content: "rules",
            reasoning: None,
        };
        let user = Message {
            role: Role::User,
            content: "question",
            reasoning: None,
        };
        assert!(render(&[user, system], Effort::XHigh).is_err());
        assert!(render(&[system], Effort::XHigh).is_err());
    }
}
