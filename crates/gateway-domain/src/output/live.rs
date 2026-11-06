//! The live reading: text and whole tool calls as the bytes arrive.

use super::bytes::{Bytes, ensure_open};
use super::event::{OutputError, OutputEvent};
use super::harmony::HarmonyDecoder;
use super::utf8::drain_utf8;
use leleka_gateway_text::tool_output::{Incremental, Notes, Options, Segment};
use leleka_worker_protocol::Finish;
use serde_json::Value;
use std::sync::Arc;

/// What a live reading needs: the declarations of the request's tools (`None`: no tools, everything is text).
pub struct LivePlan<'a> {
    pub tools: Option<&'a [Value]>,
    /// The experimental recovery of drifted tool-call forms.
    pub recovery: bool,
    /// Keep the text read so far, for the debug copy of a failed output.
    pub keep_raw: bool,
}

/// The decoder of one generation read live: every event of `push` and `finish` is final.
pub struct LiveDecoder<'a> {
    bytes: Bytes,
    pending: Vec<u8>,
    parser: Option<Incremental<'a>>,
    raw: Option<String>,
    no_notes: Notes,
    ended: bool,
}

fn convert_segments(segments: Vec<Segment>) -> Vec<OutputEvent> {
    segments.into_iter().map(OutputEvent::from).collect()
}

impl<'a> LiveDecoder<'a> {
    /// The decoder of a Qwen3.5 generation.
    pub fn qwen(tokenizer: Arc<leleka_tokenizer::Tokenizer>, plan: LivePlan<'a>) -> Self {
        Self::new(Bytes::Qwen(tokenizer), plan)
    }

    /// The decoder of a gpt-oss generation.
    pub fn harmony(decoder: HarmonyDecoder, plan: LivePlan<'a>) -> Self {
        Self::new(Bytes::Harmony(decoder), plan)
    }

    /// A decoder whose id `n` is byte `n` of `script`.
    #[cfg(test)]
    pub(super) fn scripted(script: &str, plan: LivePlan<'a>) -> Self {
        Self::new(Bytes::Script(script.as_bytes().to_vec()), plan)
    }

    fn new(bytes: Bytes, plan: LivePlan<'a>) -> Self {
        let options = Options {
            natural_stop: false,
            recovery: plan.recovery,
        };
        Self {
            bytes,
            pending: Vec::new(),
            parser: plan
                .tools
                .map(|tools| Incremental::with_options(tools, options)),
            raw: plan.keep_raw.then(String::new),
            no_notes: Notes::default(),
            ended: false,
        }
    }

    /// The events one more generated token completes.
    pub fn push(&mut self, id: u32) -> Result<Vec<OutputEvent>, OutputError> {
        ensure_open(self.ended)?;
        let bytes = self.bytes.push(id)?;
        self.pending.extend_from_slice(&bytes);
        let delta = drain_utf8(&mut self.pending, false);
        if delta.is_empty() {
            return Ok(Vec::new());
        }
        if let Some(raw) = self.raw.as_mut() {
            raw.push_str(&delta);
        }
        let Some(parser) = self.parser.as_mut() else {
            return Ok(vec![OutputEvent::Text(delta)]);
        };
        parser
            .feed(&delta)
            .map(convert_segments)
            .map_err(OutputError::Parse)
    }

    /// The generation ended with `finish`: the text and calls that are left.
    pub fn finish(&mut self, finish: Finish) -> Result<Vec<OutputEvent>, OutputError> {
        ensure_open(self.ended)?;
        self.ended = true;
        let tail = self.bytes.drain_tail();
        self.pending.extend_from_slice(&tail);
        let rest = drain_utf8(&mut self.pending, true);
        let Some(parser) = self.parser.as_mut() else {
            return Ok(if rest.is_empty() {
                Vec::new()
            } else {
                vec![OutputEvent::Text(rest)]
            });
        };
        let mut segments = parser.feed(&rest).map_err(OutputError::Parse)?;
        let closing = parser.finish_after(finish != Finish::Length);
        segments.extend(closing.map_err(OutputError::Parse)?);
        Ok(convert_segments(segments))
    }

    /// What was accepted although the template form of a tool call was not followed.
    pub fn notes(&self) -> &Notes {
        self.parser
            .as_ref()
            .map_or(&self.no_notes, Incremental::notes)
    }

    /// The text read so far, when the plan kept it.
    pub fn raw_text(&self) -> Option<&str> {
        self.raw.as_deref()
    }
}
