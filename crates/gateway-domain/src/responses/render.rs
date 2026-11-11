//! The Responses input as a prompt: instructions, replayed messages, tool calls and outputs, pictures and the
//! tool declarations, rendered through the model's chat template.

mod instructions;
mod replay;

use crate::responses::effort::reasoning_effort;
use crate::responses::message::{Owned, mark_json};
use crate::responses::request::CreateRequest;
use leleka_gateway_text::{
    prompt::{self, Message, Role},
    response_tools::Catalog,
};
use leleka_tokenizer::LiteralMarks;
use serde_json::Value;

/// The rendered prompt and the sources of its pictures, in prompt order.
///
/// Control-token text inside a message is text: every string that comes from the client (instructions, message text,
/// reasoning, tool-call arguments, tool outputs, tool descriptions and schemas) goes through
/// [`LiteralMarks::mark`] before the template runs, and the tokenizer encodes the marks as ordinary text
/// ([`Tokenizer::encode_marked`]). The markers this function and the template write themselves (`<tool_call>`,
/// `<tool_response>`, the template's turn and `<think>` markers) stay literal.
pub fn render_request_with<S>(
    request: &CreateRequest,
    marks: &LiteralMarks,
    template_span: impl FnOnce() -> S,
) -> Result<(String, Vec<String>), String> {
    let mut owned = Vec::<Owned>::new();
    instructions::push_system_messages(&mut owned, request, marks);
    if let Some(input) = request.input.as_str() {
        owned.push(Owned::new(Role::User, marks.mark(input).into_owned(), None));
    } else {
        let items = request.input.as_array().ok_or("input must be a string or array")?;
        replay::replay_items(&mut owned, items, marks)?;
    }
    // The pinned Qwen template only accepts leading instruction messages.
    // Keep all instruction text and its order/authority; never demote a late
    // developer instruction (including approval criteria) into user content.
    owned.sort_by_key(|o| !matches!(o.role, Role::System | Role::Developer));
    render_messages(&owned, request, marks, template_span)
}

/// The template over the ordered messages, with the tool declarations of the request.
fn render_messages<S>(
    owned: &[Owned],
    request: &CreateRequest,
    marks: &LiteralMarks,
    template_span: impl FnOnce() -> S,
) -> Result<(String, Vec<String>), String> {
    let messages = owned
        .iter()
        .map(|o| Message {
            role: o.role,
            content: &o.content,
            reasoning: o.reasoning.as_deref(),
            parts: o.parts.as_deref(),
        })
        .collect::<Vec<_>>();
    let catalog = Catalog::new(&request.tools)?;
    let flat: Vec<Value> = if request.tools_disabled() {
        Vec::new()
    } else {
        catalog.flat.iter().map(|tool| mark_json(marks, tool)).collect()
    };
    let _template = template_span();
    prompt::render_with_images(
        &messages,
        reasoning_effort(request).map_err(|(_, message)| message.to_owned())?,
        &flat,
    )
}
