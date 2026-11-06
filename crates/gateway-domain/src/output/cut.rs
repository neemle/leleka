//! Cutting a finished generation into its reasoning and its answer, and counting the tokens the reasoning took.

use super::event::OutputError;
use crate::think_marker;
use leleka_gateway_text::tool_output::{self, Options};
use leleka_worker_protocol::Finish;
use serde_json::Value;

/// What is known of the tokens of a finished generation.
pub(super) struct Generation<'a> {
    /// With reasoning: the bytes the generation had produced after each token.
    pub ends: &'a [usize],
    pub tokens: u64,
}

/// How a call at the end of unclosed reasoning is recognised.
pub(super) struct CallScan<'a> {
    pub tools: Option<&'a [Value]>,
    pub recovery: bool,
}

/// Which tokens of the generation the reasoning took, as a place in its bytes.
pub(super) enum Extent {
    /// There is no reasoning.
    Nothing,
    /// The tokens up to the one that brought the text to this many bytes.
    Through(usize),
    /// The tokens whose text lies before this byte.
    Before(usize),
    /// All of them.
    All,
}

/// The generation cut into its reasoning and its answer; the tokens the reasoning took are counted from `extent`.
pub(super) struct CutGeneration {
    /// The reasoning text and whether the model closed it; `None` when the output did not start in reasoning.
    pub reasoning: Option<(String, bool)>,
    pub answer: String,
    pub extent: Extent,
    /// The text ended on whole calls of declared tools although the reasoning never closed.
    pub call_in_reasoning: bool,
}

/// The text of bytes that may be cut inside a character: an invalid run becomes one U+FFFD.
pub(super) fn decode_lossy(bytes: &[u8]) -> String {
    String::from_utf8_lossy(bytes).into_owned()
}

/// The reasoning and the answer of the text of a generation that started inside a reasoning block, as the readers cut
/// them; `finish` is how it ended and `tools` the declarations a call at the end of unclosed reasoning is checked
/// against. The tool corpus tests use this, so they cut as the gateway does.
pub fn cut_reasoning_for_corpus(
    text: &str,
    finish: Finish,
    tools: &[Value],
    recovery: bool,
) -> Result<(String, String), String> {
    let scan = CallScan {
        tools: Some(tools),
        recovery,
    };
    let cut = cut_text(text.as_bytes(), true, finish, &scan).map_err(|error| error.to_string())?;
    let reasoning = cut.reasoning.map(|(text, _)| text).unwrap_or_default();
    Ok((reasoning, cut.answer))
}

/// Cut the bytes; `reasoning`: the output started inside a reasoning block.
pub(super) fn cut_text(
    bytes: &[u8],
    reasoning: bool,
    finish: Finish,
    scan: &CallScan<'_>,
) -> Result<CutGeneration, OutputError> {
    if !reasoning {
        return Ok(CutGeneration {
            reasoning: None,
            answer: decode_lossy(bytes),
            extent: Extent::Nothing,
            call_in_reasoning: false,
        });
    }
    match think_marker::find_end(bytes) {
        Some(at) => Ok(cut_closed(bytes, at)),
        None => cut_unclosed(bytes, finish, scan),
    }
}

/// The text has a `</think>` at byte `at`: the reasoning before it, the answer after it.
fn cut_closed(bytes: &[u8], at: usize) -> CutGeneration {
    let end = at + think_marker::THINK_END.len();
    CutGeneration {
        reasoning: Some((decode_lossy(&bytes[..at]), true)),
        answer: decode_lossy(&bytes[end..])
            .trim_start_matches('\n')
            .to_owned(),
        extent: Extent::Through(end),
        call_in_reasoning: false,
    }
}

/// The generation ended at the length limit inside its reasoning: all of it is reasoning, and it is not complete.
fn cut_short(text: String) -> CutGeneration {
    CutGeneration {
        reasoning: Some((text, false)),
        answer: String::new(),
        extent: Extent::All,
        call_in_reasoning: false,
    }
}

/// The text has no `</think>`: at the length limit the reasoning is cut; after a natural stop the text must end on
/// whole calls of declared tools, which are then the answer (the reasoning item ends before them).
fn cut_unclosed(
    bytes: &[u8],
    finish: Finish,
    scan: &CallScan<'_>,
) -> Result<CutGeneration, OutputError> {
    let text = decode_lossy(bytes);
    if finish == Finish::Length {
        return Ok(cut_short(text));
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
    Ok(CutGeneration {
        reasoning: Some((text[..at].to_owned(), true)),
        answer: text[at..].to_owned(),
        extent: Extent::Before(at),
        call_in_reasoning: true,
    })
}

impl Generation<'_> {
    /// The tokens the reasoning took.
    pub(super) fn count_tokens(&self, extent: &Extent) -> u64 {
        match extent {
            Extent::Nothing => 0,
            Extent::Through(end) => self.count_tokens_through(*end),
            Extent::Before(at) => self.count_tokens_before(*at),
            Extent::All => self.tokens,
        }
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
