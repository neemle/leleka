//! Reading the model's output back into Responses items: the text, the reasoning block that ends with `</think>`
//! and the tool calls (with the experimental recovery of drifted forms, when the caller turns it on).

use crate::codec::{TextCodec, decode_all};
use crate::responses::output::OutputItem;
use crate::responses::request::CreateRequest;
use leleka_gateway_text::{
    response_tools::Catalog,
    tool_output::{self, Segment},
};
use leleka_worker_protocol::Finish;
use serde_json::Value;

pub struct DecodedGeneration {
    pub answer: String,
    pub reasoning: Option<(String, bool)>,
    pub reasoning_tokens: u64,
}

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

/// `tools`: the flat declarations of the request, to tell a call the reasoning ends on from one it only quotes.
pub fn decode_generation_noted(
    tokenizer: &dyn TextCodec,
    ids: &[u32],
    reasoning: bool,
    finish: Finish,
    tools: &[Value],
    natural_options: tool_output::Options,
    on_call_in_reasoning: impl FnOnce(),
) -> Result<DecodedGeneration, String> {
    let bytes = decode_all(tokenizer, ids)?;
    if !reasoning {
        return Ok(DecodedGeneration {
            answer: String::from_utf8_lossy(&bytes).into_owned(),
            reasoning: None,
            reasoning_tokens: 0,
        });
    }
    let boundary = bytes
        .windows(THINK_END.len())
        .position(|part| part == THINK_END);
    let Some(boundary) = boundary else {
        let unclosed = Unclosed {
            finish,
            tools,
            natural_options,
        };
        return decode_unclosed(tokenizer, ids, &bytes, unclosed, on_call_in_reasoning);
    };
    decode_closed(tokenizer, ids, &bytes, boundary)
}

const THINK_END: &[u8] = b"</think>";

/// The text has a `</think>` at byte `boundary`: the reasoning before it, the answer after it.
fn decode_closed<T: TextCodec + ?Sized>(
    tokenizer: &T,
    ids: &[u32],
    bytes: &[u8],
    boundary: usize,
) -> Result<DecodedGeneration, String> {
    let end = boundary + THINK_END.len();
    let mut consumed = 0;
    let mut reasoning_tokens = 0;
    let mut decoder = tokenizer.decoder();
    for id in ids {
        consumed += decoder.push(*id)?.len();
        reasoning_tokens += 1;
        if consumed >= end {
            break;
        }
    }
    Ok(DecodedGeneration {
        answer: String::from_utf8_lossy(&bytes[end..])
            .trim_start_matches('\n')
            .to_owned(),
        reasoning: Some((
            String::from_utf8_lossy(&bytes[..boundary]).into_owned(),
            true,
        )),
        reasoning_tokens,
    })
}

/// How the generation ended when the reasoning never closed.
struct Unclosed<'a> {
    finish: Finish,
    tools: &'a [Value],
    natural_options: tool_output::Options,
}

/// The text has no `</think>`.
fn decode_unclosed<T: TextCodec + ?Sized>(
    tokenizer: &T,
    ids: &[u32],
    bytes: &[u8],
    unclosed: Unclosed<'_>,
    on_call_in_reasoning: impl FnOnce(),
) -> Result<DecodedGeneration, String> {
    if unclosed.finish == Finish::Length {
        return Ok(DecodedGeneration {
            answer: String::new(),
            reasoning: Some((String::from_utf8_lossy(bytes).into_owned(), false)),
            reasoning_tokens: ids.len() as u64,
        });
    }
    // The model stopped by itself without closing its reasoning. If the text ends on whole tool calls of declared
    // tools, the reasoning is what comes before them and they are the answer; otherwise the turn is malformed.
    // (The calls were already streamed as reasoning text; the reasoning item here ends before them.)
    let text = String::from_utf8_lossy(bytes);
    let Some(at) = tool_output::calls_at_end(&text, unclosed.tools, unclosed.natural_options)
    else {
        return Err("reasoning ended without </think>".into());
    };
    on_call_in_reasoning();
    let reasoning_tokens = tokens_before(tokenizer, ids, at)?;
    Ok(DecodedGeneration {
        answer: text[at..].to_owned(),
        reasoning: Some((text[..at].to_owned(), true)),
        reasoning_tokens,
    })
}

/// The tokens whose text lies before byte `at`.
fn tokens_before<T: TextCodec + ?Sized>(
    tokenizer: &T,
    ids: &[u32],
    at: usize,
) -> Result<u64, String> {
    let mut consumed = 0;
    let mut tokens = 0;
    let mut decoder = tokenizer.decoder();
    for id in ids {
        if consumed >= at {
            break;
        }
        consumed += decoder.push(*id)?.len();
        tokens += 1;
    }
    Ok(tokens)
}
