//! The reading at the end: the answer is read once the generation is over (reasoning, structured output).

use super::event::{OutputError, OutputEvent};
use super::reasoning_split::ReasoningSplit;
use leleka_gateway_text::tool_output::{self, Notes, Options};
use leleka_worker_protocol::Finish;
use serde_json::Value;

const THINK_END: &[u8] = b"</think>";

/// What a reading at the end needs.
pub struct AtEndPlan {
    /// The output starts inside a reasoning block that ends with `</think>`.
    pub reasoning: bool,
    /// The declarations of the request's tools; `None`: the request declares none and every call stays text.
    pub tools: Option<Vec<Value>>,
    /// The experimental recovery of drifted tool-call forms.
    pub recovery: bool,
    /// Keep the split text for the debug copy of a failed output.
    pub keep_raw: bool,
}

/// The generation cut into its reasoning and its answer.
struct Split {
    reasoning: Option<(String, bool)>,
    answer: String,
    tokens: u64,
}

pub(super) struct AtEndReader {
    plan: AtEndPlan,
    bytes: Vec<u8>,
    /// With reasoning: the bytes the generation had produced after each token.
    ends: Vec<usize>,
    tokens: u64,
    preview: ReasoningSplit,
    notes: Notes,
    call_in_reasoning: bool,
    copy: Option<(Option<String>, String)>,
}

fn lossy(bytes: &[u8]) -> String {
    String::from_utf8_lossy(bytes).into_owned()
}

impl AtEndReader {
    pub(super) fn new(plan: AtEndPlan) -> Self {
        Self {
            plan,
            bytes: Vec::new(),
            ends: Vec::new(),
            tokens: 0,
            preview: ReasoningSplit::default(),
            notes: Notes::default(),
            call_in_reasoning: false,
            copy: None,
        }
    }

    /// Keep the bytes of one more token; the reasoning text they complete is shown at once.
    pub(super) fn push(&mut self, bytes: &[u8]) -> Vec<OutputEvent> {
        self.tokens += 1;
        self.bytes.extend_from_slice(bytes);
        if !self.plan.reasoning {
            return Vec::new();
        }
        self.ends.push(self.bytes.len());
        delta_events(self.preview.push(bytes))
    }

    /// The generation ended; `tail` is what the decoder still held back. The events that make up the response.
    pub(super) fn finish(
        &mut self,
        tail: &[u8],
        finish: Finish,
    ) -> Result<Vec<OutputEvent>, OutputError> {
        let mut events = Vec::new();
        if self.plan.reasoning && finish == Finish::Length {
            events.extend(delta_events(self.preview.finish()));
        }
        self.bytes.extend_from_slice(tail);
        let split = self.split(finish)?;
        if self.plan.keep_raw {
            let reasoning = split.reasoning.as_ref().map(|(text, _)| text.clone());
            self.copy = Some((reasoning, split.answer.clone()));
        }
        let incomplete = matches!(split.reasoning, Some((_, false)));
        if let Some((text, complete)) = split.reasoning {
            let tokens = split.tokens;
            events.push(OutputEvent::Reasoned {
                text,
                complete,
                tokens,
            });
        }
        if !incomplete {
            events.extend(self.read_answer(&split.answer, finish)?);
        }
        Ok(events)
    }

    fn split(&mut self, finish: Finish) -> Result<Split, OutputError> {
        if !self.plan.reasoning {
            return Ok(Split {
                reasoning: None,
                answer: lossy(&self.bytes),
                tokens: 0,
            });
        }
        let boundary = self
            .bytes
            .windows(THINK_END.len())
            .position(|part| part == THINK_END);
        match boundary {
            Some(at) => Ok(self.split_closed(at)),
            None => self.split_unclosed(finish),
        }
    }

    /// The text has a `</think>` at byte `at`: the reasoning before it, the answer after it.
    fn split_closed(&self, at: usize) -> Split {
        let end = at + THINK_END.len();
        Split {
            reasoning: Some((lossy(&self.bytes[..at]), true)),
            answer: lossy(&self.bytes[end..])
                .trim_start_matches('\n')
                .to_owned(),
            tokens: self.tokens_through(end),
        }
    }

    /// The tokens up to the one that brought the text to `end` bytes (all of them if none did).
    fn tokens_through(&self, end: usize) -> u64 {
        let first = self.ends.partition_point(|reached| *reached < end);
        (first + 1).min(self.ends.len()) as u64
    }

    /// The tokens whose text lies before byte `at`.
    fn tokens_before(&self, at: usize) -> u64 {
        if at == 0 {
            return 0;
        }
        self.tokens_through(at)
    }

    /// The text has no `</think>`.
    fn split_unclosed(&mut self, finish: Finish) -> Result<Split, OutputError> {
        if finish == Finish::Length {
            return Ok(Split {
                reasoning: Some((lossy(&self.bytes), false)),
                answer: String::new(),
                tokens: self.tokens,
            });
        }
        // The model stopped by itself without closing its reasoning. If the text ends on whole tool calls of declared
        // tools, the reasoning is what comes before them and they are the answer; otherwise the turn is malformed.
        // (The calls were already shown as reasoning text; the reasoning item ends before them.)
        let text = lossy(&self.bytes);
        let options = self.options(Finish::Stop);
        let tools = self.plan.tools.as_deref().unwrap_or(&[]);
        let Some(at) = tool_output::calls_at_end(&text, tools, options) else {
            return Err(OutputError::Decode(
                "reasoning ended without </think>".into(),
            ));
        };
        self.call_in_reasoning = true;
        Ok(Split {
            reasoning: Some((text[..at].to_owned(), true)),
            answer: text[at..].to_owned(),
            tokens: self.tokens_before(at),
        })
    }

    fn options(&self, finish: Finish) -> Options {
        Options {
            natural_stop: finish != Finish::Length,
            recovery: self.plan.recovery,
        }
    }

    /// The answer as text and whole calls; a call that is not acceptable is a parse error.
    fn read_answer(
        &mut self,
        answer: &str,
        finish: Finish,
    ) -> Result<Vec<OutputEvent>, OutputError> {
        let Some(tools) = self.plan.tools.as_deref() else {
            return Ok(vec![OutputEvent::Text(answer.to_owned())]);
        };
        let parsed = tool_output::parse_with(answer, tools, self.options(finish))
            .map_err(OutputError::Parse)?;
        self.notes = parsed.notes;
        let mut events: Vec<OutputEvent> =
            parsed.segments.into_iter().map(OutputEvent::from).collect();
        if events.is_empty() {
            events.push(OutputEvent::Text(String::new()));
        }
        Ok(events)
    }

    pub(super) fn notes(&self) -> &Notes {
        &self.notes
    }

    pub(super) fn call_in_reasoning(&self) -> bool {
        self.call_in_reasoning
    }

    pub(super) fn copy(&self) -> Option<(Option<&str>, &str)> {
        let (reasoning, answer) = self.copy.as_ref()?;
        Some((reasoning.as_deref(), answer))
    }
}

fn delta_events(text: String) -> Vec<OutputEvent> {
    if text.is_empty() {
        Vec::new()
    } else {
        vec![OutputEvent::ReasoningDelta(text)]
    }
}
