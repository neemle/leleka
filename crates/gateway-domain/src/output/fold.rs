//! The events of a finished generation as the items of a response.

use super::event::OutputEvent;
use crate::responses::output::OutputItem;

/// The output items of the events and the tokens the reasoning took. A call gets the id `call_<response>_<index>`,
/// where `index` counts the answer events (text and calls) of the response.
pub fn output_items(events: Vec<OutputEvent>, response_id: &str) -> (Vec<OutputItem>, u64) {
    let mut items = Vec::new();
    let mut reasoning_tokens = 0;
    for event in events {
        if let OutputEvent::Reasoned { tokens, .. } = &event {
            reasoning_tokens = *tokens;
        }
        let answers = items
            .iter()
            .filter(|item| !matches!(item, OutputItem::Reasoning { .. }))
            .count();
        items.extend(build_item(event, response_id, answers));
    }
    (items, reasoning_tokens)
}

/// The item an event adds to the response; `index` is the number of answer items before it.
fn build_item(event: OutputEvent, response_id: &str, index: usize) -> Option<OutputItem> {
    match event {
        OutputEvent::ReasoningDelta(_) => None,
        OutputEvent::Reasoned { text, complete, .. } => Some(OutputItem::Reasoning {
            deltas: vec![text],
            complete,
        }),
        OutputEvent::Text(text) => Some(OutputItem::Text { deltas: vec![text] }),
        OutputEvent::Call { name, arguments } => Some(OutputItem::FunctionCall {
            name,
            call_id: format!("call_{}_{}", &response_id[5..], index),
            argument_deltas: vec![arguments.to_string()],
        }),
    }
}
