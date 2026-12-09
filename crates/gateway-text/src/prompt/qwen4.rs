use super::{ChatInput, Effort, Json, OnceLock, Plain, Renderer, chat_tool};

#[cfg(test)]
use super::ChatDialect;
#[cfg(test)]
#[path = "qwen4_tests.rs"]
mod tests;

pub const QWEN4_TEMPLATE: &str = include_str!("../../../../third_party/strata/serve/qwen4/chat_template.jinja");

pub fn qwen4() -> &'static Renderer {
    static QWEN4: OnceLock<Renderer> = OnceLock::new();
    QWEN4.get_or_init(|| {
        Renderer::new(&without_generation_tags(QWEN4_TEMPLATE)).expect("the Qwen4 chat template compiles")
    })
}

fn without_generation_tags(source: &str) -> String {
    source
        .replace("{%- generation -%}", "{#- generation -#}")
        .replace("{%- endgeneration -%}", "{#- endgeneration -#}")
}

pub fn render_qwen4(messages: &[Json], effort: Effort, tools: &[Plain]) -> Result<String, String> {
    let last_role = messages.last().and_then(|message| message.get("role"));
    if !matches!(last_role, Some(Json::String(role)) if role == "user" || role == "tool") {
        return Err("generation needs a final user message or tool result".into());
    }
    let tools = tools.iter().map(chat_tool).collect::<Result<Vec<_>, _>>()?;
    qwen4().render(&ChatInput {
        messages,
        tools: (!tools.is_empty()).then_some(&tools),
        add_generation_prompt: true,
        kwargs: effort_kwargs(effort),
    })
}

fn effort_kwargs(effort: Effort) -> Vec<(&'static str, Json)> {
    let word = match effort {
        Effort::None => return vec![("enable_thinking", Json::Bool(false))],
        Effort::Low => "low",
        Effort::Medium | Effort::High => "high",
        Effort::XHigh => "xhigh",
    };
    vec![("reasoning_effort", Json::str(word))]
}

pub fn tool_call_object(call_id: &str, name: &str, arguments: Json) -> Json {
    let function = Json::object([("name", Json::str(name)), ("arguments", arguments)]);
    Json::object([("id", Json::str(call_id)), ("type", Json::str("function")), ("function", function)])
}

pub fn with_tool_calls(message: Json, calls: &[Json]) -> Json {
    match message {
        Json::Object(mut fields) if !calls.is_empty() => {
            fields.push(("tool_calls".to_owned(), Json::Array(calls.to_vec())));
            Json::Object(fields)
        }
        other => other,
    }
}

pub fn tool_result_message(call_id: &str, content: &str) -> Json {
    Json::object([
        ("role", Json::str("tool")),
        ("tool_call_id", Json::str(call_id)),
        ("content", Json::str(content)),
    ])
}
