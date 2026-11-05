//! Moved out of the parent module by STRA-338: fn without_empty_turns, fn render_with_images, fn render_via_template.

#[allow(unused_imports)]
use super::*;

/// The typed counterpart of [`without_empty_assistant_turns`].
pub(super) fn without_empty_turns<'a>(messages: &[Message<'a>]) -> Vec<Message<'a>> {
    messages
        .iter()
        .enumerate()
        .filter(|(index, message)| {
            index + 1 == messages.len() || keep_empty_turns() || !message.is_empty_assistant_turn()
        })
        .map(|(_, message)| *message)
        .collect()
}

/// [`render_with_tools`] and the sources of the pictures the prompt contains, in prompt order (`images_of`).
pub fn render_with_images(
    messages: &[Message<'_>],
    effort: Effort,
    tools: &[Plain],
) -> Result<(String, Vec<String>), String> {
    if messages.is_empty() {
        return Err("prompt needs a message".into());
    }
    // The template never sees a completed empty assistant turn (`without_empty_assistant_turns`); the checks below and the native
    // renderer work on the same list.
    let kept = without_empty_turns(messages);
    let messages = kept.as_slice();
    let first_non_system = messages
        .iter()
        .position(|message| !matches!(message.role, Role::System | Role::Developer))
        .unwrap_or(messages.len());
    if first_non_system == messages.len()
        || messages[first_non_system..]
            .iter()
            .any(|message| matches!(message.role, Role::System | Role::Developer))
    {
        return Err("system and developer messages must be at the beginning".into());
    }
    if messages
        .last()
        .is_none_or(|message| message.role != Role::User)
    {
        return Err("generation needs a final user message".into());
    }
    if !reference_render() && messages.iter().all(|message| message.parts.is_none()) {
        let tools = tools.iter().map(chat_tool).collect::<Result<Vec<_>, _>>()?;
        return render_native(messages, effort, &tools).map(|prompt| (prompt, Vec::new()));
    }
    render_via_template(messages, effort, tools)
}

/// The whole conversation through the Jinja template (the reference the native renderer is tested against).
pub(super) fn render_via_template(
    messages: &[Message<'_>],
    effort: Effort,
    tools: &[Plain],
) -> Result<(String, Vec<String>), String> {
    let chat: Vec<Json> = messages
        .iter()
        .map(|message| {
            let content = match message.parts {
                None => Json::str(message.content),
                Some(parts) => Json::Array(
                    parts
                        .iter()
                        .map(|part| match part {
                            Part::Text(text) => Json::object([
                                ("type", Json::str("text")),
                                ("text", Json::str(text)),
                            ]),
                            Part::Image(source) => Json::object([
                                ("type", Json::str("image")),
                                ("source", Json::str(source)),
                            ]),
                        })
                        .collect(),
                ),
            };
            let mut fields = vec![
                ("role".to_owned(), Json::str(message.role.name())),
                ("content".to_owned(), content),
            ];
            if let Some(reasoning) = message.reasoning {
                fields.push(("reasoning_content".to_owned(), Json::str(reasoning)));
            }
            Json::Object(fields)
        })
        .collect();
    let images = messages
        .iter()
        .flat_map(|message| message.parts.unwrap_or(&[]))
        .filter_map(|part| match part {
            Part::Image(source) => Some(source.clone()),
            Part::Text(_) => None,
        })
        .collect();
    let tools = tools.iter().map(chat_tool).collect::<Result<Vec<_>, _>>()?;
    pinned()
        .render(&ChatInput {
            messages: &chat,
            tools: (!tools.is_empty()).then_some(&tools),
            add_generation_prompt: true,
            kwargs: effort.kwargs(),
        })
        .map(|prompt| (prompt, images))
}
