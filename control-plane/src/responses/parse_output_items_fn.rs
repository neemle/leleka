//! Reading the model's output: the wrappers that give the domain parsers the process-wide tool-call recovery flag and
//! write the log lines for calls accepted beyond the template form.

#[allow(unused_imports)]
use super::*;

#[cfg(test)]
pub(super) fn parse_output_items(
    request: &CreateRequest,
    output: String,
    id: &str,
) -> Result<Vec<OutputItem>, String> {
    parse_output_items_after(request, output, id, false)
}

/// `natural_stop`: the generation ended by itself and not at the token limit, so a call that ends the text on
/// `</function>` is whole.
pub(super) fn parse_output_items_after(
    request: &CreateRequest,
    output: String,
    id: &str,
    natural_stop: bool,
) -> Result<Vec<OutputItem>, String> {
    let (items, notes) = parse_output_items_with(request, output, id, tool_options(natural_stop))?;
    log_tool_notes(&notes);
    Ok(items)
}

/// A tool call that was accepted although the template form was not followed is never silent: it is logged here.
pub(super) fn log_tool_notes(notes: &tool_output::Notes) {
    if !notes.is_empty() {
        crate::elog!("tool call accepted beyond the template form ({notes})");
    }
}

#[cfg(test)]
pub(super) fn decode_generation(
    tokenizer: &dyn TextCodec,
    ids: &[u32],
    reasoning: bool,
    finish: Finish,
) -> Result<DecodedGeneration, String> {
    decode_generation_with(tokenizer, ids, reasoning, finish, &[])
}

/// `tools`: the flat declarations of the request, to tell a call the reasoning ends on from one it only quotes.
pub(super) fn decode_generation_with(
    tokenizer: &dyn TextCodec,
    ids: &[u32],
    reasoning: bool,
    finish: Finish,
    tools: &[Value],
) -> Result<DecodedGeneration, String> {
    let on_call = || {
        crate::elog!(
            "tool call accepted beyond the template form (written inside the reasoning, no </think>)"
        );
    };
    decode_generation_noted(
        tokenizer,
        ids,
        reasoning,
        finish,
        tools,
        tool_options(true),
        on_call,
    )
}

pub(super) fn decoded_items(
    request: &CreateRequest,
    decoded: DecodedGeneration,
    id: &str,
    natural_stop: bool,
) -> Result<(Vec<OutputItem>, u64), String> {
    let mut items = Vec::new();
    let mut reasoning_incomplete = false;
    if let Some((text, complete)) = decoded.reasoning {
        items.push(OutputItem::Reasoning {
            deltas: vec![text],
            complete,
        });
        reasoning_incomplete = !complete;
    }
    if !reasoning_incomplete {
        items.extend(parse_output_items_after(
            request,
            decoded.answer,
            id,
            natural_stop,
        )?);
    }
    Ok((items, decoded.reasoning_tokens))
}
