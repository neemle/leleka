//! The system messages a request adds before its input: instructions, tool-choice rules, parallel-call limit and the
//! text-format requirement.

use crate::responses::message::Owned;
use crate::responses::request::{CreateRequest, TextFormat};
use leleka_gateway_text::prompt::Role;
use leleka_tokenizer::LiteralMarks;

/// Pushes, in the order of the original rendering: the instructions, the forced or required tool rule, the
/// allowed-tools rule, the single-call rule and the text-format rule.
pub(super) fn push_system_messages(owned: &mut Vec<Owned>, request: &CreateRequest, marks: &LiteralMarks) {
    let mark = |text: &str| marks.mark(text).into_owned();
    if let Some(instructions) = &request.instructions {
        owned.push(Owned::new(Role::System, mark(instructions), None));
    }
    push_tool_choice_rule(owned, request, mark);
    push_allowed_tools_rule(owned, request, mark);
    if request.parallel_tool_calls == Some(false) && !request.tools_disabled() && !request.tools.is_empty() {
        owned.push(Owned::new(
            Role::System,
            "Use at most one tool call in this response.".to_owned(),
            None,
        ));
    }
    push_text_format_rule(owned, request, mark);
}

fn push_tool_choice_rule(owned: &mut Vec<Owned>, request: &CreateRequest, mark: impl Fn(&str) -> String) {
    if let Some(name) = request.forced_tool() {
        let kind = if request
            .tool_choice
            .as_ref()
            .is_some_and(|choice| choice["type"] == "custom")
        {
            "custom tool"
        } else {
            "function"
        };
        owned.push(Owned::new(
            Role::System,
            mark(&format!(
                "Call exactly one {kind} in this response: {name}. Do not call any other tool."
            )),
            None,
        ));
    } else if request.tools_required() {
        owned.push(Owned::new(
            Role::System,
            "Call at least one tool in this response.".to_owned(),
            None,
        ));
    }
}

fn push_allowed_tools_rule(owned: &mut Vec<Owned>, request: &CreateRequest, mark: impl Fn(&str) -> String) {
    if let Some(allowed) = request.allowed_tools() {
        owned.push(Owned::new(
            Role::System,
            if allowed.is_empty() {
                "Do not call any tools in this response.".to_owned()
            } else {
                mark(&format!(
                    "Only these tools may be called in this response: {}. Do not call any other tool.",
                    serde_json::to_string(allowed).expect("selector serialization")
                ))
            },
            None,
        ));
    }
}

fn push_text_format_rule(owned: &mut Vec<Owned>, request: &CreateRequest, mark: impl Fn(&str) -> String) {
    if let Some(options) = &request.text {
        let instruction = match &options.format {
            TextFormat::Text => None,
            TextFormat::JsonObject => Some(JSON_OBJECT_RULE.to_owned()),
            TextFormat::JsonSchema { schema, .. } => Some(format!("{JSON_SCHEMA_RULE}
JSON Schema: {schema}")),
        };
        if let Some(mut instruction) = instruction {
            if !request.tools_disabled() && !request.tools.is_empty() {
                instruction.push_str(WITH_TOOLS_NOTE);
            }
            owned.push(Owned::new(Role::System, mark(&instruction), None));
        }
    }
}

const JSON_OBJECT_RULE: &str =
    "Return exactly one JSON object as your final text response. Do not add Markdown fences or commentary.";
const JSON_SCHEMA_RULE: &str = concat!(
    "Return exactly one JSON object matching this JSON Schema as your final text response. ",
    "Do not add Markdown fences or commentary."
);
const WITH_TOOLS_NOTE: &str = concat!(
    " Function calls still use the tool-call format; this JSON requirement applies to your final text answer ",
    "after any necessary tool results."
);
