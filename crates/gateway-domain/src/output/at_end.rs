//! The reading at the end: the answer is read once the generation is over (reasoning, structured output).

use super::bytes::{Bytes, ensure_open};
use super::event::{OutputError, OutputEvent};
use super::harmony::HarmonyDecoder;
use super::reasoning_split::ReasoningSplit;
use super::split::{CallScan, Generation, Split};
use leleka_gateway_text::tool_output::{self, Notes, Options};
use leleka_worker_protocol::Finish;
use serde_json::Value;
use std::sync::Arc;

/// What a reading at the end needs.
pub struct AtEndPlan {
    /// The output starts inside a reasoning block that ends with `</think>`.
    pub reasoning: bool,
    /// Show the reasoning as it arrives (`push` returns `ReasoningDelta` events); off when nobody watches.
    pub preview: bool,
    /// The declarations of the request's tools; `None`: the request declares none and every call stays text.
    pub tools: Option<Vec<Value>>,
    /// The experimental recovery of drifted tool-call forms.
    pub recovery: bool,
    /// Keep the split text for the debug copy of a failed output.
    pub keep_raw: bool,
}

/// The decoder of one generation read at its end: `push` returns only reasoning previews; `finish` returns the events
/// that make up the response.
pub struct AtEndDecoder {
    bytes: Bytes,
    plan: AtEndPlan,
    heard: Vec<u8>,
    /// With reasoning: the bytes the generation had produced after each token.
    ends: Vec<usize>,
    tokens: u64,
    preview: ReasoningSplit,
    notes: Notes,
    call_in_reasoning: bool,
    split_copy: Option<(Option<String>, String)>,
    ended: bool,
}

fn wrap_reasoning_delta(text: String) -> Vec<OutputEvent> {
    if text.is_empty() {
        Vec::new()
    } else {
        vec![OutputEvent::ReasoningDelta(text)]
    }
}

/// An answer has at least one text event, empty if there is nothing else.
fn ensure_text(events: &mut Vec<OutputEvent>) {
    if events.is_empty() {
        events.push(OutputEvent::Text(String::new()));
    }
}

impl AtEndDecoder {
    /// The decoder of a Qwen3.5 generation.
    pub fn qwen(tokenizer: Arc<leleka_tokenizer::Tokenizer>, plan: AtEndPlan) -> Self {
        Self::new(Bytes::Qwen(tokenizer), plan)
    }

    /// The decoder of a gpt-oss generation.
    pub fn harmony(decoder: HarmonyDecoder, plan: AtEndPlan) -> Self {
        Self::new(Bytes::Harmony(decoder), plan)
    }

    /// A decoder whose id `n` is byte `n` of `script`.
    #[cfg(test)]
    pub(super) fn scripted(script: &str, plan: AtEndPlan) -> Self {
        Self::new(Bytes::Script(script.as_bytes().to_vec()), plan)
    }

    fn new(bytes: Bytes, plan: AtEndPlan) -> Self {
        Self {
            bytes,
            plan,
            heard: Vec::new(),
            ends: Vec::new(),
            tokens: 0,
            preview: ReasoningSplit::default(),
            notes: Notes::default(),
            call_in_reasoning: false,
            split_copy: None,
            ended: false,
        }
    }

    /// Keep one more generated token; the reasoning text it completes is returned for display.
    pub fn push(&mut self, id: u32) -> Result<Vec<OutputEvent>, OutputError> {
        ensure_open(self.ended)?;
        let bytes = self.bytes.push(id)?;
        self.tokens += 1;
        self.heard.extend_from_slice(&bytes);
        if !self.plan.reasoning {
            return Ok(Vec::new());
        }
        self.ends.push(self.heard.len());
        if !self.plan.preview {
            return Ok(Vec::new());
        }
        Ok(wrap_reasoning_delta(self.preview.push(&bytes)))
    }

    /// The generation ended with `finish`: the events that make up the response.
    pub fn finish(&mut self, finish: Finish) -> Result<Vec<OutputEvent>, OutputError> {
        ensure_open(self.ended)?;
        self.ended = true;
        let mut events = self.flush_preview(finish);
        let tail = self.bytes.drain_tail();
        self.heard.extend_from_slice(&tail);
        let split = self.cut_generation(finish)?;
        self.keep_split_copy(&split);
        self.call_in_reasoning = split.call_in_reasoning;
        events.extend(self.build_events(split, finish)?);
        Ok(events)
    }

    /// The reasoning text still held back, shown when the generation was cut at the length limit.
    fn flush_preview(&mut self, finish: Finish) -> Vec<OutputEvent> {
        if self.plan.reasoning && self.plan.preview && finish == Finish::Length {
            return wrap_reasoning_delta(self.preview.finish());
        }
        Vec::new()
    }

    fn cut_generation(&self, finish: Finish) -> Result<Split, OutputError> {
        let generation = Generation {
            bytes: &self.heard,
            ends: &self.ends,
            tokens: self.tokens,
        };
        let scan = CallScan {
            tools: self.plan.tools.as_deref(),
            recovery: self.plan.recovery,
        };
        generation.split(self.plan.reasoning, finish, &scan)
    }

    fn keep_split_copy(&mut self, split: &Split) {
        if self.plan.keep_raw {
            let reasoning = split.reasoning.as_ref().map(|(text, _)| text.clone());
            self.split_copy = Some((reasoning, split.answer.clone()));
        }
    }

    /// The reasoning event, then the answer events unless the reasoning was cut.
    fn build_events(
        &mut self,
        split: Split,
        finish: Finish,
    ) -> Result<Vec<OutputEvent>, OutputError> {
        let mut events = Vec::new();
        let mut cut = false;
        if let Some((text, complete)) = split.reasoning {
            cut = !complete;
            events.push(OutputEvent::Reasoned {
                text,
                complete,
                tokens: split.tokens,
            });
        }
        if !cut {
            events.extend(self.read_answer(&split.answer, finish)?);
        }
        Ok(events)
    }

    /// The answer as text and whole calls; a call that is not acceptable is a parse error.
    fn read_answer(
        &mut self,
        answer: &str,
        finish: Finish,
    ) -> Result<Vec<OutputEvent>, OutputError> {
        let mut events = match self.plan.tools.as_deref() {
            None => vec![OutputEvent::Text(answer.to_owned())],
            Some(tools) => {
                let options = Options {
                    natural_stop: finish != Finish::Length,
                    recovery: self.plan.recovery,
                };
                let parsed =
                    tool_output::parse_with(answer, tools, options).map_err(OutputError::Parse)?;
                self.notes = parsed.notes;
                parsed.segments.into_iter().map(OutputEvent::from).collect()
            }
        };
        ensure_text(&mut events);
        Ok(events)
    }

    /// What was accepted although the template form of a tool call was not followed.
    pub fn notes(&self) -> &Notes {
        &self.notes
    }

    /// Calls were accepted although the reasoning never closed.
    pub fn accepted_call_in_reasoning(&self) -> bool {
        self.call_in_reasoning
    }

    /// The reasoning and the answer text as split at the end, when the plan kept them.
    pub fn split_text(&self) -> Option<(Option<&str>, &str)> {
        let (reasoning, answer) = self.split_copy.as_ref()?;
        Some((reasoning.as_deref(), answer))
    }
}
