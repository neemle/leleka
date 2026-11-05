//! Moved out of the parent module by STRA-338: fn parse_output_items, fn parse_output_items_after, fn flat_tools, fn log_tool_notes, fn reasoning_effort, fn reasoning_enabled ....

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

/// `natural_stop`: the generation ended by itself and not at the token limit, so a call that ends the text on `</function>` is whole.
pub(super) fn parse_output_items_after(
    request: &CreateRequest,
    output: String,
    id: &str,
    natural_stop: bool,
) -> Result<Vec<OutputItem>, String> {
    if request.tools.is_empty() {
        return Ok(vec![OutputItem::Text {
            deltas: vec![output],
        }]);
    }
    let catalog = Catalog::new(&request.tools)?;
    let parsed = tool_output::parse_with(&output, &catalog.flat, tool_options(natural_stop))?;
    log_tool_notes(&parsed.notes);
    let mut items = parsed
        .segments
        .into_iter()
        .enumerate()
        .map(|(index, segment)| match segment {
            Segment::Text(text) => OutputItem::Text { deltas: vec![text] },
            Segment::Call { name, arguments } => OutputItem::FunctionCall {
                name,
                call_id: format!("call_{}_{}", &id[5..], index),
                argument_deltas: vec![arguments.to_string()],
            },
        })
        .collect::<Vec<_>>();
    if items.is_empty() {
        items.push(OutputItem::Text {
            deltas: vec![String::new()],
        });
    }
    Ok(items)
}

/// The request's tool declarations in the form the parser reads; none when the request declares no tools.
pub(super) fn flat_tools(request: &CreateRequest) -> Vec<Value> {
    Catalog::new(&request.tools)
        .map(|catalog| catalog.flat)
        .unwrap_or_default()
}

/// A tool call that was accepted although the template form was not followed is never silent: it is logged here.
pub(super) fn log_tool_notes(notes: &tool_output::Notes) {
    if !notes.is_empty() {
        crate::elog!("tool call accepted beyond the template form ({notes})");
    }
}

pub(super) fn reasoning_effort(
    request: &CreateRequest,
) -> Result<Effort, (&'static str, &'static str)> {
    let Some(value) = &request.reasoning else {
        return Ok(Effort::XHigh);
    };
    let fields = value
        .as_object()
        .ok_or(("reasoning", "reasoning must be an object"))?;
    if fields
        .keys()
        .any(|key| !matches!(key.as_str(), "effort" | "summary"))
    {
        return Err(("reasoning", "only effort and summary are supported"));
    }
    if fields
        .get("summary")
        .is_some_and(|value| !value.is_null() && value != "auto" && value != "none")
    {
        return Err((
            "reasoning.summary",
            "only auto, none or null is supported; this runtime returns raw reasoning content with an empty summary",
        ));
    }
    match fields.get("effort") {
        None | Some(Value::Null) => Ok(Effort::XHigh),
        Some(Value::String(effort)) => match effort.as_str() {
            "none" => Ok(Effort::None),
            // The template has no "minimal"; the closest instruction it has is the brief one.
            "minimal" | "low" => Ok(Effort::Low),
            "medium" => Ok(Effort::Medium),
            "high" => Ok(Effort::High),
            "xhigh" => Ok(Effort::XHigh),
            _ => Err((
                "reasoning.effort",
                "use none, minimal, low, medium, high or xhigh",
            )),
        },
        _ => Err(("reasoning.effort", "effort must be a string or null")),
    }
}

/// Whether the output starts inside a reasoning block that ends with `</think>`. gpt-oss always reasons.
pub(super) fn reasoning_enabled(request: &CreateRequest, family: Family) -> bool {
    family == Family::GptOss || reasoning_effort(request).is_ok_and(|effort| effort != Effort::None)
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
    let bytes = decode_all(tokenizer, ids)?;
    if !reasoning {
        return Ok(DecodedGeneration {
            answer: String::from_utf8_lossy(&bytes).into_owned(),
            reasoning: None,
            reasoning_tokens: 0,
        });
    }
    let marker = b"</think>";
    let boundary = bytes.windows(marker.len()).position(|part| part == marker);
    let Some(boundary) = boundary else {
        if finish != Finish::Length {
            // The model stopped by itself without closing its reasoning. If the text ends on whole tool calls of declared
            // tools, the reasoning is what comes before them and they are the answer; otherwise the turn is malformed.
            // (The calls were already streamed as reasoning text; the reasoning item here ends before them.)
            let text = String::from_utf8_lossy(&bytes);
            if let Some(at) = tool_output::calls_at_end(&text, tools, tool_options(true)) {
                crate::elog!(
                    "tool call accepted beyond the template form (written inside the reasoning, no </think>)"
                );
                let mut consumed = 0;
                let mut reasoning_tokens = 0;
                let mut decoder = tokenizer.decoder();
                for id in ids {
                    if consumed >= at {
                        break;
                    }
                    consumed += decoder.push(*id)?.len();
                    reasoning_tokens += 1;
                }
                return Ok(DecodedGeneration {
                    answer: text[at..].to_owned(),
                    reasoning: Some((text[..at].to_owned(), true)),
                    reasoning_tokens,
                });
            }
            return Err("reasoning ended without </think>".into());
        }
        return Ok(DecodedGeneration {
            answer: String::new(),
            reasoning: Some((String::from_utf8_lossy(&bytes).into_owned(), false)),
            reasoning_tokens: ids.len() as u64,
        });
    };
    let mut consumed = 0;
    let mut reasoning_tokens = 0;
    let mut decoder = tokenizer.decoder();
    for id in ids {
        consumed += decoder.push(*id)?.len();
        reasoning_tokens += 1;
        if consumed >= boundary + marker.len() {
            break;
        }
    }
    Ok(DecodedGeneration {
        answer: String::from_utf8_lossy(&bytes[boundary + marker.len()..])
            .trim_start_matches('\n')
            .to_owned(),
        reasoning: Some((
            String::from_utf8_lossy(&bytes[..boundary]).into_owned(),
            true,
        )),
        reasoning_tokens,
    })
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
