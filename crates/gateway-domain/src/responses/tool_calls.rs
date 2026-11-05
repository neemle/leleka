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
    Ok((items, notes))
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
    let marker = b"</think>";
    let boundary = bytes.windows(marker.len()).position(|part| part == marker);
    let Some(boundary) = boundary else {
        if finish != Finish::Length {
            // The model stopped by itself without closing its reasoning. If the text ends on whole tool calls of declared
            // tools, the reasoning is what comes before them and they are the answer; otherwise the turn is malformed.
            // (The calls were already streamed as reasoning text; the reasoning item here ends before them.)
            let text = String::from_utf8_lossy(&bytes);
            if let Some(at) = tool_output::calls_at_end(&text, tools, natural_options) {
                on_call_in_reasoning();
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
