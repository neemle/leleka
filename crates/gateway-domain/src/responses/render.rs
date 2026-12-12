//! The Responses input as a prompt: instructions, replayed messages, tool calls and outputs, pictures and the
//! tool declarations, rendered through the model's chat template.

mod instructions;
mod replay;

use crate::responses::effort::requested_effort;
use crate::responses::message::{Owned, mark_json};
use crate::responses::request::CreateRequest;
use leleka_gateway_text::{
    prompt::{self, ChatDialect, Role},
    response_tools::Catalog,
};
use leleka_tokenizer::{LiteralMarks, PreType};
use serde_json::Value;

pub fn chat_dialect(pre: PreType) -> ChatDialect {
    match pre {
        PreType::Qwen35 => ChatDialect::FlashNext,
        PreType::Qwen4 => ChatDialect::Qwen4,
    }
}

/// The rendered prompt and the sources of its pictures, in prompt order.
///
/// Control-token text inside a message is text: every string that comes from the client (instructions, message text,
/// reasoning, tool-call arguments, tool outputs, tool descriptions and schemas) goes through
/// [`LiteralMarks::mark`] before the template runs, and the tokenizer encodes the marks as ordinary text
/// ([`Tokenizer::encode_marked`]). The markers this function and the template write themselves (`<tool_call>`,
/// `<tool_response>`, the template's turn and `<think>` markers) stay literal.
pub fn render_request_with<S>(
    request: &CreateRequest,
    dialect: ChatDialect,
    marks: &LiteralMarks,
    template_span: impl FnOnce() -> S,
) -> Result<(String, Vec<String>), String> {
    let mut owned = Vec::<Owned>::new();
    instructions::push_system_messages(&mut owned, request, marks);
    if let Some(input) = request.input.as_str() {
        owned.push(Owned::new(Role::User, marks.mark(input).into_owned(), None));
    } else {
        let items = request.input.as_array().ok_or("input must be a string or array")?;
        replay::replay_items(&mut owned, items, dialect, marks)?;
    }
    if dialect == ChatDialect::FlashNext {
        // The pinned Qwen template only accepts leading instruction messages.
        // Keep all instruction text and its order/authority; never demote a late
        // developer instruction (including approval criteria) into user content.
        owned.sort_by_key(|o| !matches!(o.role, Role::System | Role::Developer));
    }
    render_messages(&owned, request, dialect, marks, template_span)
}

/// The template over the ordered messages, with the tool declarations of the request.
fn render_messages<S>(
    owned: &[Owned],
    request: &CreateRequest,
    dialect: ChatDialect,
    marks: &LiteralMarks,
    template_span: impl FnOnce() -> S,
) -> Result<(String, Vec<String>), String> {
    let catalog = Catalog::new(&request.tools)?;
    let flat: Vec<Value> = if request.tools_disabled() {
        Vec::new()
    } else {
        catalog.flat.iter().map(|tool| mark_json(marks, tool)).collect()
    };
    let _template = template_span();
    let requested = requested_effort(request).map_err(|(_, message)| message.to_owned())?;
    let effort = requested.unwrap_or(dialect.default_effort());
    match dialect {
        ChatDialect::FlashNext => {
            let messages: Vec<_> = owned.iter().map(Owned::as_message).collect();
            prompt::render_with_images(&messages, effort, &flat)
        }
        ChatDialect::Qwen4 => {
            let messages: Vec<_> = owned.iter().map(Owned::template_json).collect();
            let images = owned.iter().flat_map(Owned::image_sources).collect();
            prompt::render_qwen4(&messages, effort, &flat).map(|prompt| (prompt, images))
        }
    }
}
