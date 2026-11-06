//! The reading at the end: the answer is read once the generation is over (reasoning, structured output).

use super::cut::{CallScan, CutGeneration, Generation, cut_text};
use super::event::{OutputError, OutputEvent};
use super::harmony::HarmonyDecoder;
use super::reasoning_preview::ReasoningPreview;
use super::token_bytes::{TokenBytes, ensure_open};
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
    bytes: TokenBytes,
    plan: AtEndPlan,
    heard: Vec<u8>,
    /// With reasoning: the bytes the generation had produced after each token.
    ends: Vec<usize>,
    tokens: u64,
    preview: ReasoningPreview,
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
        Self::new(TokenBytes::Qwen(tokenizer), plan)
    }

    /// The decoder of a gpt-oss generation.
    pub fn harmony(decoder: HarmonyDecoder, plan: AtEndPlan) -> Self {
        Self::new(TokenBytes::Harmony(decoder), plan)
    }

    /// A decoder whose id `n` is byte `n` of `script`.
    #[cfg(test)]
    pub(super) fn scripted(script: &str, plan: AtEndPlan) -> Self {
        Self::new(TokenBytes::script(script), plan)
    }

    /// A decoder whose id `n` is the bytes of `tokens[n]`.
    #[cfg(test)]
    pub(super) fn scripted_tokens(tokens: &[&str], plan: AtEndPlan) -> Self {
        let tokens = tokens.iter().map(|token| token.as_bytes().to_vec());
        Self::new(TokenBytes::Script(tokens.collect()), plan)
    }

    fn new(bytes: TokenBytes, plan: AtEndPlan) -> Self {
        Self {
            bytes,
            plan,
            heard: Vec::new(),
            ends: Vec::new(),
            tokens: 0,
            preview: ReasoningPreview::default(),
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
        let (cut, tokens) = self.cut_generation(finish)?;
        self.keep_split_copy(&cut);
        self.call_in_reasoning = cut.call_in_reasoning;
        events.extend(self.build_events(cut, tokens, finish)?);
        Ok(events)
    }

    /// The reasoning text still held back, shown when the generation was cut at the length limit.
    fn flush_preview(&mut self, finish: Finish) -> Vec<OutputEvent> {
        if self.plan.reasoning && self.plan.preview && finish == Finish::Length {
            return wrap_reasoning_delta(self.preview.finish());
        }
        Vec::new()
    }

    /// The generation cut in two and the tokens its reasoning took.
    fn cut_generation(&self, finish: Finish) -> Result<(CutGeneration, u64), OutputError> {
        let scan = CallScan {
            tools: self.plan.tools.as_deref(),
            recovery: self.plan.recovery,
        };
        let cut = cut_text(&self.heard, self.plan.reasoning, finish, &scan)?;
        let generation = Generation {
            ends: &self.ends,
            tokens: self.tokens,
        };
        let tokens = generation.count_tokens(&cut.extent);
        Ok((cut, tokens))
    }

    fn keep_split_copy(&mut self, cut: &CutGeneration) {
        if self.plan.keep_raw {
            let reasoning = cut.reasoning.as_ref().map(|(text, _)| text.clone());
            self.split_copy = Some((reasoning, cut.answer.clone()));
        }
    }

    /// The reasoning event, then the answer events unless the reasoning was cut.
    fn build_events(
        &mut self,
        cut: CutGeneration,
        tokens: u64,
        finish: Finish,
    ) -> Result<Vec<OutputEvent>, OutputError> {
        let mut events = Vec::new();
        let mut cut_short = false;
        if let Some((text, complete)) = cut.reasoning {
            cut_short = !complete;
            events.push(OutputEvent::Reasoned {
                text,
                complete,
                tokens,
            });
        }
        if !cut_short {
            let (answer, notes) = self.read_answer(&cut.answer, finish)?;
            self.notes = notes;
            events.extend(answer);
        }
        Ok(events)
    }

    /// The answer as text and whole calls, and what was accepted beyond the template form; a call that is not
    /// acceptable is a parse error.
    fn read_answer(
        &self,
        answer: &str,
        finish: Finish,
    ) -> Result<(Vec<OutputEvent>, Notes), OutputError> {
        let (mut events, notes) = match self.plan.tools.as_deref() {
            None => (vec![OutputEvent::Text(answer.to_owned())], Notes::default()),
            Some(tools) => {
                let options = Options {
                    natural_stop: finish != Finish::Length,
                    recovery: self.plan.recovery,
                };
                let parsed =
                    tool_output::parse_with(answer, tools, options).map_err(OutputError::Parse)?;
                let events = parsed.segments.into_iter().map(OutputEvent::from);
                (events.collect(), parsed.notes)
            }
        };
        ensure_text(&mut events);
        Ok((events, notes))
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
