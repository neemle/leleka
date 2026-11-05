//! `reasoning_budget_tokens` (#123): the most tokens a request may think before the thinking is closed for it.
//!
//! Port of `Service.reasoning_budget` and of the budget part of `Service.run` in `engine/strata/serve/server.py`.
//! The driver is generic over the engine and the tokenizer so the exact control flow (the clean-point rule, the
//! wrap-up, the continuation prompt, the room check) is testable without a model; `tests/reasoning_budget_oracle.rs`
//! replays cases produced by the unmodified Python `Service.run`.

use std::collections::HashSet;
use std::fmt::Write as _;

use serde_json::Value;

/// What closes the thinking when it reaches the budget (the model's own end-of-thinking tag follows the sentence).
pub const REASONING_WRAP_UP: &str =
    "\n\nI have thought about this long enough; time to give my answer.\n</think>\n\n";
const THINK_END: &str = "</think>";

/// An incremental UTF-8 decoder with replacement (`codecs.getincrementaldecoder("utf-8")(errors="replace")`): complete
/// characters come out, a character split across tokens is held until it is whole.
#[derive(Debug, Default)]
pub struct Utf8Stream {
    held: Vec<u8>,
}

/// The part of `OutputParser` the budget depends on: whether the output is still inside the thinking, and the text it
/// holds back (a possible start of `</think>`).
#[derive(Debug)]
struct ReasoningScan {
    reasoning: bool,
    held: String,
}

/// The engine as the loop sees it: tokens for a prompt, at most `max_new` of them. Dropping the iterator is the
/// `gen.close()` (stop and drain).
pub trait TokenEngine {
    fn generate<'a>(
        &'a mut self,
        prompt: &[u32],
        max_new: usize,
    ) -> Box<dyn Iterator<Item = Result<u32, String>> + 'a>;
}

/// The tokenizer as the loop sees it.
pub trait TokenCodec {
    fn token_bytes(&self, id: u32) -> Vec<u8>;
    /// `encode(REASONING_WRAP_UP, parse_special=True)`.
    fn wrap_up_ids(&self) -> Vec<u32>;
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Finish {
    Length,
    Stop,
    Cancel,
}

pub struct RunRequest<'a> {
    pub prompt: &'a [u32],
    pub thinking: bool,
    /// From [`reasoning_budget`]; ignored unless `thinking`.
    pub budget: Option<u64>,
    pub max_new: usize,
    pub stop_ids: &'a HashSet<u32>,
}

#[derive(Debug, PartialEq, Eq)]
pub struct Run {
    pub finish: Finish,
    /// Every counted token: the model's, the stop token, and the wrap-up.
    pub completion_tokens: usize,
    /// Every generated id, stop token and wrap-up included (`raw_ids`).
    pub generated: Vec<u32>,
    /// The thinking tokens when the budget closed it.
    pub wrapped_after: Option<u64>,
    /// What the output parser was fed.
    pub text: String,
}

#[cfg(test)]
mod tests;

mod reasoning_budget;
#[allow(unused_imports)]
pub use reasoning_budget::*;
mod run;
#[allow(unused_imports)]
pub use run::*;
