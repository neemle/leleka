//! Cutting a finished generation into its reasoning and its answer, and counting the tokens the reasoning took.

use super::event::OutputError;
use crate::think_marker;
use leleka_gateway_text::tool_output::{self, Options};
use leleka_worker_protocol::Finish;
use serde_json::Value;

/// The generation cut into its reasoning and its answer.
pub(super) struct Split {
    /// The reasoning text and whether the model closed it; `None` when the output did not start in reasoning.
    pub reasoning: Option<(String, bool)>,
    pub answer: String,
    /// The tokens the reasoning took.
    pub tokens: u64,
    /// The text ended on whole calls of declared tools although the reasoning never closed.
    pub call_in_reasoning: bool,
}

/// What is known of a finished generation.
pub(super) struct Generation<'a> {
    pub bytes: &'a [u8],
    /// With reasoning: the bytes the generation had produced after each token.
    pub ends: &'a [usize],
    pub tokens: u64,
}

/// How a call at the end of unclosed reasoning is recognised.
pub(super) struct CallScan<'a> {
    pub tools: Option<&'a [Value]>,
    pub recovery: bool,
}

pub(super) fn decode_lossy(bytes: &[u8]) -> String {
    String::from_utf8_lossy(bytes).into_owned()
}

impl Generation<'_> {
    /// Cut the generation; `reasoning`: the output started inside a reasoning block.
    pub(super) fn split(
        &self,
        reasoning: bool,
        finish: Finish,
        scan: &CallScan<'_>,
    ) -> Result<Split, OutputError> {
        if !reasoning {
            return Ok(self.split_plain());
        }
        match think_marker::find_end(self.bytes) {
            Some(at) => Ok(self.split_closed(at)),
            None => self.split_unclosed(finish, scan),
        }
    }

    fn split_plain(&self) -> Split {
        Split {
            reasoning: None,
            answer: decode_lossy(self.bytes),
            tokens: 0,
            call_in_reasoning: false,
        }
    }

    /// The text has a `</think>` at byte `at`: the reasoning before it, the answer after it.
    fn split_closed(&self, at: usize) -> Split {
        let end = at + think_marker::THINK_END.len();
        Split {
            reasoning: Some((decode_lossy(&self.bytes[..at]), true)),
            answer: decode_lossy(&self.bytes[end..])
                .trim_start_matches('\n')
                .to_owned(),
            tokens: self.count_tokens_through(end),
            call_in_reasoning: false,
        }
    }

    /// The text has no `</think>`: at the length limit the reasoning is cut; after a natural stop the text must end on
    /// whole calls of declared tools, which are then the answer (the reasoning item ends before them).
    fn split_unclosed(&self, finish: Finish, scan: &CallScan<'_>) -> Result<Split, OutputError> {
        let text = decode_lossy(self.bytes);
        if finish == Finish::Length {
            return Ok(Split {
                reasoning: Some((text, false)),
                answer: String::new(),
                tokens: self.tokens,
                call_in_reasoning: false,
            });
        }
        let options = Options {
            natural_stop: true,
            recovery: scan.recovery,
        };
        let tools = scan.tools.unwrap_or(&[]);
        let Some(at) = tool_output::calls_at_end(&text, tools, options) else {
            return Err(OutputError::Decode(
                "reasoning ended without </think>".into(),
            ));
        };
        Ok(Split {
            reasoning: Some((text[..at].to_owned(), true)),
            answer: text[at..].to_owned(),
            tokens: self.count_tokens_before(at),
            call_in_reasoning: true,
        })
    }

    /// The tokens up to the one that brought the text to `end` bytes (all of them if none did).
    fn count_tokens_through(&self, end: usize) -> u64 {
        let first = self.ends.partition_point(|reached| *reached < end);
        (first + 1).min(self.ends.len()) as u64
    }

    /// The tokens whose text lies before byte `at`.
    fn count_tokens_before(&self, at: usize) -> u64 {
        if at == 0 {
            return 0;
        }
        self.count_tokens_through(at)
    }
}
