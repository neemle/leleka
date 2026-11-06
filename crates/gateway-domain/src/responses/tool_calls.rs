//! Reading the model's answer text back into Responses items: the text and the tool calls (with the experimental
//! recovery of drifted forms, when the caller turns it on). The reasoning block and the decoding of generated ids
//! are `crate::output`; this reads an answer that is already text, as the golden tests and the tool corpus do.

use crate::responses::output::OutputItem;
use crate::responses::request::CreateRequest;
use leleka_gateway_text::{
    response_tools::Catalog,
    tool_output::{self, Segment},
};
use serde_json::Value;

/// `options.natural_stop`: the generation ended by itself and not at the token limit, so a call that ends the text on
/// `</function>` is whole. The notes say which calls were accepted beyond the template form; the caller logs them.
pub fn parse_output_items_with(
    request: &CreateRequest,
    output: String,
    id: &str,
    options: tool_output::Options,
) -> Result<(Vec<OutputItem>, tool_output::Notes), String> {
    if request.tools.is_empty() {
        let items = vec![OutputItem::Text {
            deltas: vec![output],
        }];
        return Ok((items, tool_output::Notes::default()));
    }
    let catalog = Catalog::new(&request.tools)?;
    let parsed = tool_output::parse_with(&output, &catalog.flat, options)?;
    let notes = parsed.notes;
    let mut items = parsed
        .segments
        .into_iter()
        .enumerate()
        .map(|(index, segment)| segment_item(segment, id, index))
        .collect::<Vec<_>>();
    if items.is_empty() {
        items.push(OutputItem::Text {
            deltas: vec![String::new()],
        });
    }
    Ok((items, notes))
}

/// The output item of one parsed segment; a call gets the id `call_<response>_<index>`.
fn segment_item(segment: Segment, id: &str, index: usize) -> OutputItem {
    match segment {
        Segment::Text(text) => OutputItem::Text { deltas: vec![text] },
        Segment::Call { name, arguments } => OutputItem::FunctionCall {
            name,
            call_id: format!("call_{}_{}", &id[5..], index),
            argument_deltas: vec![arguments.to_string()],
        },
    }
}

/// The request's tool declarations in the form the parser reads; none when the request declares no tools.
pub fn flat_tools(request: &CreateRequest) -> Vec<Value> {
    Catalog::new(&request.tools)
        .map(|catalog| catalog.flat)
        .unwrap_or_default()
}
