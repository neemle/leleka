//! Reading tool calls out of the model's text: the process-wide switch of the experimental recovery, and the wrappers
//! that give the domain parsers that switch and write the log lines for calls accepted beyond the template form.

#[allow(unused_imports)]
use super::*;
use leleka_gateway_domain::output::{AtEndPlan, OutputDecoder, OutputError, OutputEvent};

/// EXPERIMENTAL `tool_call_recovery` (config key or `STRATA_TOOL_CALL_RECOVERY`): off unless `main` turns it on at
/// start.
static TOOL_CALL_RECOVERY: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

/// Turn the experimental recovery of drifted tool-call forms on or off for the rest of the process.
pub fn set_tool_call_recovery(on: bool) {
    TOOL_CALL_RECOVERY.store(on, Ordering::Relaxed);
}

/// Whether the experimental recovery of drifted tool-call forms is on.
pub(super) fn tool_call_recovery() -> bool {
    TOOL_CALL_RECOVERY.load(Ordering::Relaxed)
}

/// What the reading at the end of a generation needs for this request and model family.
pub(super) fn at_end_plan<C: TextCodec + ?Sized>(request: &CreateRequest, codec: &C) -> AtEndPlan {
    AtEndPlan {
        reasoning: reasoning_enabled(request, codec.family()),
        tools: (!request.tools.is_empty()).then(|| flat_tools(request)),
        recovery: tool_call_recovery(),
        keep_raw: debug_failed_output(),
    }
}

/// End the generation and log what was accepted beyond the template form; a refused call is logged with the
/// debug copy of the output when `STRATA_DEBUG_FAILED_OUTPUT` is on.
pub(super) fn finish_output(
    decoder: &mut OutputDecoder<'_>,
    finish: Finish,
) -> Result<Vec<OutputEvent>, OutputError> {
    let events = decoder.finish(finish);
    if decoder.accepted_call_in_reasoning() {
        crate::elog!(
            "tool call accepted beyond the template form (written inside the reasoning, no </think>)"
        );
    }
    match &events {
        Ok(_) => log_tool_notes(decoder.notes()),
        Err(OutputError::Parse(_)) => log_failed_output(decoder.split_text()),
        Err(OutputError::Decode(_)) => {}
    }
    events
}

fn log_failed_output(split: Option<(Option<&str>, &str)>) {
    if let Some((reasoning, answer)) = split {
        let text = format!("reasoning={reasoning:?} answer={answer:?}");
        crate::elog!("failed output (STRATA_DEBUG_FAILED_OUTPUT): {text:?}");
    }
}

/// How tool calls are read: `natural_stop` as the generation ended, recovery as configured.
pub(super) fn tool_options(natural_stop: bool) -> tool_output::Options {
    tool_output::Options {
        natural_stop,
        recovery: tool_call_recovery(),
    }
}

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
