//! Reasoning-budget wrap-up (issue #123 of the Original): `Service.reasoning_budget` and the
//! budget branch of `Service.run` in `serve/server.py`.
//!
//! A request may cap how many tokens the model spends thinking (`reasoning_budget_tokens`, else
//! the config default). When the thinking reaches the cap at a *clean point* - no part of a
//! `</think>` tag held back, no UTF-8 character split across tokens - generation is stopped, the
//! fixed [`WRAP_UP`] text (which ends the thinking the way the model would) is appended to the
//! output, and generation continues from `prompt + generated + wrap-up`, so the engine keeps the
//! prefix it already holds.
//!
//! [`BudgetTracker`] is the pure decision part: feed it each generated token's bytes, it answers
//! when to wrap up. It reproduces the interplay of the Original's incremental UTF-8 `Detokenizer`
//! and `OutputParser` (state `reasoning`, `buf` = a held prefix of `</think>`).

use serde_json::Value;

use crate::shared::py_repr;

/// What closes the thinking when the budget is reached (`REASONING_WRAP_UP`).
pub const WRAP_UP: &str =
    "\n\nI have thought about this long enough; time to give my answer.\n</think>\n\n";

const THINK_END: &str = "</think>";

/// The value as a whole number, if it is one (floats only when finite, integral and below 1e18).
fn whole_number(value: &Value) -> Option<i128> {
    let Value::Number(n) = value else {
        return None;
    };
    n.as_i64()
        .map(i128::from)
        .or_else(|| n.as_u64().map(i128::from))
        .or_else(|| {
            n.as_f64()
                .filter(|f| f.is_finite() && f.fract() == 0.0 && f.abs() < 1e18)
                .map(|f| f as i128)
        })
}

/// `Service.reasoning_budget`: the request's `reasoning_budget_tokens`, else the config's; `0` or
/// less means no budget (so a request can switch a configured one off); anything that is not a
/// whole number is an error (a 400 in the Original).
pub fn parse_budget(request: Option<&Value>, config_default: Option<&Value>) -> Result<Option<u64>, String> {
    let value = match request {
        Some(v) if !v.is_null() => Some(v),
        _ => config_default.filter(|v| !v.is_null()),
    };
    let Some(value) = value else {
        return Ok(None);
    };
    match whole_number(value) {
        Some(n) if n > 0 => Ok(Some(u64::try_from(n).unwrap_or(u64::MAX))),
        Some(_) => Ok(None),
        None => Err(format!(
            "reasoning_budget_tokens={}: expected a whole number of tokens (0: no budget)",
            py_repr(value)
        )),
    }
}

/// The verdict after one generated token.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Verdict {
    Continue,
    /// Stop now and append [`WRAP_UP`].
    WrapUp,
}

#[derive(Clone, Debug)]
pub struct BudgetTracker {
    budget: u64,
    thought: u64,
    reasoning: bool,
    /// The parser's `buf` in the reasoning state: a held proper prefix of `</think>`.
    held: String,
    /// Bytes of a UTF-8 character not yet complete (`Detokenizer.pending`).
    partial: Vec<u8>,
}

impl BudgetTracker {
    /// `budget` must be positive (a missing budget means no tracker).
    pub fn new(budget: u64) -> Self {
        Self {
            budget,
            thought: 0,
            reasoning: true,
            held: String::new(),
            partial: Vec::new(),
        }
    }

    /// Reasoning tokens counted so far.
    pub fn thought(&self) -> u64 {
        self.thought
    }

    /// Still inside the thinking (before `</think>`).
    pub fn in_reasoning(&self) -> bool {
        self.reasoning
    }

    /// Feed the next generated token's bytes.
    pub fn push(&mut self, token: &[u8]) -> Verdict {
        if !self.reasoning {
            return Verdict::Continue;
        }
        let text = self.decode(token);
        self.held.push_str(&text);
        if let Some(at) = self.held.find(THINK_END) {
            self.held.drain(..at + THINK_END.len());
            self.reasoning = false;
            return Verdict::Continue;
        }
        let keep = hold(&self.held, THINK_END);
        let cut = self.held.len() - keep;
        self.held.drain(..cut);
        self.thought += 1;
        if self.thought >= self.budget && self.held.is_empty() && self.partial.is_empty() {
            Verdict::WrapUp
        } else {
            Verdict::Continue
        }
    }

    /// Incremental UTF-8 decode with replacement characters (Python's
    /// `codecs.getincrementaldecoder("utf-8")(errors="replace")`).
    fn decode(&mut self, token: &[u8]) -> String {
        self.partial.extend_from_slice(token);
        let mut out = String::new();
        loop {
            match std::str::from_utf8(&self.partial) {
                Ok(valid) => {
                    out.push_str(valid);
                    self.partial.clear();
                    return out;
                }
                Err(error) => {
                    let valid = error.valid_up_to();
                    out.push_str(
                        std::str::from_utf8(&self.partial[..valid]).expect("valid prefix"),
                    );
                    match error.error_len() {
                        None => {
                            self.partial.drain(..valid);
                            return out;
                        }
                        Some(bad) => {
                            out.push('\u{FFFD}');
                            self.partial.drain(..valid + bad);
                        }
                    }
                }
            }
        }
    }
}

/// `OutputParser._hold`: the length of the longest suffix of `text` that is a proper prefix of `tag`.
fn hold(text: &str, tag: &str) -> usize {
    (1..tag.len())
        .rev()
        .find(|n| text.ends_with(&tag[..*n]))
        .unwrap_or(0)
}

/// What the wrap-up appends, for the caller to turn into token ids.
pub fn wrap_up_text() -> &'static str {
    WRAP_UP
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn budget_parsing_follows_the_originals_rules() {
        let none = None;
        assert_eq!(parse_budget(none, none), Ok(None));
        assert_eq!(parse_budget(Some(&json!(20)), none), Ok(Some(20)));
        assert_eq!(parse_budget(Some(&json!(20.0)), none), Ok(Some(20)));
        assert_eq!(parse_budget(Some(&json!(0)), Some(&json!(50))), Ok(None));
        assert_eq!(parse_budget(Some(&json!(-3)), none), Ok(None));
        assert_eq!(parse_budget(None, Some(&json!(50))), Ok(Some(50)));
        assert_eq!(
            parse_budget(Some(&json!(null)), Some(&json!(50))),
            Ok(Some(50))
        );
        for bad in [json!(true), json!("5"), json!(2.5), json!([1])] {
            let error = parse_budget(Some(&bad), none).unwrap_err();
            assert!(error.starts_with("reasoning_budget_tokens="), "{error}");
            assert!(error.ends_with("expected a whole number of tokens (0: no budget)"));
        }
        assert_eq!(
            parse_budget(Some(&json!("5")), none).unwrap_err(),
            "reasoning_budget_tokens='5': expected a whole number of tokens (0: no budget)"
        );
    }

    #[test]
    fn wraps_up_at_the_budget_on_a_clean_token() {
        let mut t = BudgetTracker::new(3);
        assert_eq!(t.push(b"a"), Verdict::Continue);
        assert_eq!(t.push(b"b"), Verdict::Continue);
        assert_eq!(t.push(b"c"), Verdict::WrapUp);
        assert_eq!(t.thought(), 3);
    }

    #[test]
    fn a_held_tag_prefix_delays_the_wrap_up() {
        let mut t = BudgetTracker::new(2);
        assert_eq!(t.push(b"x"), Verdict::Continue);
        // the second token ends with "</": held back by the parser, not clean
        assert_eq!(t.push(b"</"), Verdict::Continue);
        assert_eq!(t.push(b"y"), Verdict::WrapUp);
    }

    #[test]
    fn a_split_character_delays_the_wrap_up() {
        let mut t = BudgetTracker::new(1);
        assert_eq!(t.push(&[0xC3]), Verdict::Continue);
        assert_eq!(t.push(&[0xA9]), Verdict::WrapUp);
    }

    #[test]
    fn closing_the_thinking_ends_the_budget() {
        let mut t = BudgetTracker::new(2);
        assert_eq!(t.push(b"a"), Verdict::Continue);
        assert_eq!(t.push(b"</think>"), Verdict::Continue);
        assert!(!t.in_reasoning());
        assert_eq!(t.push(b"b"), Verdict::Continue);
        assert_eq!(t.push(b"c"), Verdict::Continue);
        assert_eq!(t.thought(), 1);
    }

    #[test]
    fn a_tag_split_over_tokens_is_still_found() {
        let mut t = BudgetTracker::new(100);
        for piece in [&b"</"[..], b"thi", b"nk", b">"] {
            let _ = t.push(piece);
        }
        assert!(!t.in_reasoning());
    }

    #[test]
    fn invalid_utf8_becomes_replacement_characters_not_a_stall() {
        let mut t = BudgetTracker::new(2);
        assert_eq!(t.push(&[0xFF]), Verdict::Continue);
        assert_eq!(t.push(&[0xFF]), Verdict::WrapUp);
    }
}
