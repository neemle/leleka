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

/// `Service.reasoning_budget`: the request's `reasoning_budget_tokens`, else the configured default; 0 or less (and an
/// absent budget) mean no budget. An `Err` is the message of the 400.
pub fn reasoning_budget(request: Option<&Value>, default: &Value) -> Result<Option<u64>, String> {
    let from_request = request
        .and_then(Value::as_object)
        .and_then(|object| object.get("reasoning_budget_tokens"))
        .filter(|value| !value.is_null());
    let value = from_request.unwrap_or(default);
    let whole = match value {
        Value::Number(number) => {
            if let Some(unsigned) = number.as_u64() {
                Some(i128::from(unsigned))
            } else if let Some(signed) = number.as_i64() {
                Some(i128::from(signed))
            } else {
                number
                    .as_f64()
                    .filter(|float| float.is_finite() && float.fract() == 0.0)
                    .map(|float| float as i128)
            }
        }
        _ => None,
    };
    match whole {
        Some(count) if count > 0 => Ok(Some(u64::try_from(count).unwrap_or(u64::MAX))),
        Some(_) => Ok(None),
        None => Err(format!(
            "reasoning_budget_tokens={}: expected a whole number of tokens (0: no budget)",
            python_repr(value)
        )),
    }
}

/// Python's `repr()` of a JSON value, for the 400 message. Dict keys come out in serde_json's (sorted) order.
/// Strings with characters outside the categories listed in [`is_printable`] may differ from Python's `isprintable`.
pub fn python_repr(value: &Value) -> String {
    match value {
        Value::Null => "None".into(),
        Value::Bool(true) => "True".into(),
        Value::Bool(false) => "False".into(),
        Value::Number(number) => {
            if let Some(unsigned) = number.as_u64() {
                unsigned.to_string()
            } else if let Some(signed) = number.as_i64() {
                signed.to_string()
            } else {
                float_repr(number.as_f64().unwrap_or(f64::NAN))
            }
        }
        Value::String(text) => string_repr(text),
        Value::Array(items) => {
            let parts: Vec<String> = items.iter().map(python_repr).collect();
            format!("[{}]", parts.join(", "))
        }
        Value::Object(map) => {
            let parts: Vec<String> = map
                .iter()
                .map(|(key, item)| format!("{}: {}", string_repr(key), python_repr(item)))
                .collect();
            format!("{{{}}}", parts.join(", "))
        }
    }
}

fn float_repr(value: f64) -> String {
    if value.is_nan() {
        return "nan".into();
    }
    if value.is_infinite() {
        return if value > 0.0 { "inf" } else { "-inf" }.into();
    }
    if value == 0.0 {
        return if value.is_sign_negative() {
            "-0.0"
        } else {
            "0.0"
        }
        .into();
    }
    let scientific = format!("{value:e}");
    let (mantissa, exponent) = scientific.split_once('e').unwrap_or((&scientific, "0"));
    let exponent: i32 = exponent.parse().unwrap_or(0);
    if (-4..16).contains(&exponent) {
        let positional = format!("{value}");
        if positional.contains('.') {
            positional
        } else {
            format!("{positional}.0")
        }
    } else {
        let sign = if exponent < 0 { '-' } else { '+' };
        format!("{mantissa}e{sign}{:02}", exponent.abs())
    }
}

fn string_repr(text: &str) -> String {
    let quote = if text.contains('\'') && !text.contains('"') {
        '"'
    } else {
        '\''
    };
    let mut out = String::with_capacity(text.len() + 2);
    out.push(quote);
    for c in text.chars() {
        match c {
            '\\' => out.push_str("\\\\"),
            '\t' => out.push_str("\\t"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            c if c == quote => {
                out.push('\\');
                out.push(c);
            }
            c if is_printable(c) => out.push(c),
            c if (c as u32) < 0x100 => {
                let _ = write!(out, "\\x{:02x}", c as u32);
            }
            c if (c as u32) < 0x10000 => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => {
                let _ = write!(out, "\\U{:08x}", c as u32);
            }
        }
    }
    out.push(quote);
    out
}

/// `str.isprintable` for one character, from the categories Rust's standard library cannot name: Cc, Zs/Zl/Zp, the
/// Cf and Co blocks. Unassigned code points (Cn) are treated as printable.
fn is_printable(c: char) -> bool {
    if c == ' ' {
        return true;
    }
    let code = c as u32;
    if c.is_control() {
        return false;
    }
    let separators = matches!(
        code,
        0xA0 | 0x1680 | 0x2000..=0x200A | 0x2028 | 0x2029 | 0x202F | 0x205F | 0x3000
    );
    let format = matches!(
        code,
        0xAD | 0x600..=0x605
            | 0x61C
            | 0x6DD
            | 0x70F
            | 0x8E2
            | 0x180E
            | 0x200B..=0x200F
            | 0x202A..=0x202E
            | 0x2060..=0x2064
            | 0x2066..=0x206F
            | 0xFEFF
            | 0xFFF9..=0xFFFB
            | 0x110BD
            | 0x1BCA0..=0x1BCA3
            | 0x1D173..=0x1D17A
            | 0xE0001
            | 0xE0020..=0xE007F
    );
    let private = matches!(code, 0xE000..=0xF8FF | 0xF0000..=0xFFFFD | 0x100000..=0x10FFFD);
    !(separators || format || private)
}

/// An incremental UTF-8 decoder with replacement (`codecs.getincrementaldecoder("utf-8")(errors="replace")`): complete
/// characters come out, a character split across tokens is held until it is whole.
#[derive(Debug, Default)]
pub struct Utf8Stream {
    held: Vec<u8>,
}

impl Utf8Stream {
    /// A character is split across the tokens so far: its first bytes are held.
    pub fn pending(&self) -> bool {
        !self.held.is_empty()
    }

    pub fn push(&mut self, bytes: &[u8]) -> String {
        self.held.extend_from_slice(bytes);
        let mut out = String::new();
        let mut at = 0;
        loop {
            match std::str::from_utf8(&self.held[at..]) {
                Ok(valid) => {
                    out.push_str(valid);
                    at = self.held.len();
                    break;
                }
                Err(error) => {
                    let good = at + error.valid_up_to();
                    out.push_str(std::str::from_utf8(&self.held[at..good]).unwrap_or_default());
                    match error.error_len() {
                        Some(bad) => {
                            out.push('\u{FFFD}');
                            at = good + bad;
                        }
                        None => {
                            at = good;
                            break;
                        }
                    }
                }
            }
        }
        self.held.drain(..at);
        out
    }
}

/// The part of `OutputParser` the budget depends on: whether the output is still inside the thinking, and the text it
/// holds back (a possible start of `</think>`).
#[derive(Debug)]
struct ReasoningScan {
    reasoning: bool,
    held: String,
}

impl ReasoningScan {
    fn feed(&mut self, delta: &str) {
        if !self.reasoning {
            return;
        }
        self.held.push_str(delta);
        if self.held.contains(THINK_END) {
            self.held.clear();
            self.reasoning = false;
            return;
        }
        let keep = (1..THINK_END.len())
            .rev()
            .find(|&len| self.held.ends_with(&THINK_END[..len]))
            .unwrap_or(0);
        let cut = self.held.len() - keep;
        self.held.drain(..cut);
    }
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

impl TokenCodec for leleka_tokenizer::Tokenizer {
    fn token_bytes(&self, id: u32) -> Vec<u8> {
        self.decode_bytes(&[id]).unwrap_or_default()
    }

    fn wrap_up_ids(&self) -> Vec<u32> {
        self.encode(REASONING_WRAP_UP, true).unwrap_or_default()
    }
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

/// The generation loop of `Service.run`. `cancel` is polled where Python reads `cancel.is_set()`.
pub fn run<E: TokenEngine, C: TokenCodec>(
    engine: &mut E,
    codec: &C,
    request: &RunRequest<'_>,
    cancel: &dyn Fn() -> bool,
) -> Result<Run, String> {
    let mut budget = if request.thinking {
        request.budget
    } else {
        None
    };
    let mut scan = ReasoningScan {
        reasoning: request.thinking,
        held: String::new(),
    };
    let mut detok = Utf8Stream::default();
    let (mut prompt, mut thought, mut n) = (request.prompt.to_vec(), 0u64, 0usize);
    let mut finish = Finish::Length;
    let (mut raw_ids, mut text, mut wrapped_after) = (Vec::new(), String::new(), None);
    loop {
        let mut segment = Vec::new();
        let mut wrap = false;
        {
            let tokens = engine.generate(&prompt, request.max_new.saturating_sub(n));
            for token in tokens {
                let token = token?;
                n += 1;
                if request.stop_ids.contains(&token) {
                    finish = Finish::Stop;
                    raw_ids.push(token);
                    break;
                }
                raw_ids.push(token);
                segment.push(token);
                let delta = detok.push(&codec.token_bytes(token));
                scan.feed(&delta);
                text.push_str(&delta);
                if budget.is_some() && scan.reasoning {
                    thought += 1;
                    // at a clean point: no tag held back, no character split across tokens
                    if thought >= budget.unwrap_or(u64::MAX)
                        && scan.held.is_empty()
                        && !detok.pending()
                    {
                        wrap = true;
                        break;
                    }
                }
            }
        }
        if !wrap || cancel() {
            break;
        }
        budget = None;
        let extra = codec.wrap_up_ids();
        if request
            .max_new
            .saturating_sub(n)
            .saturating_sub(extra.len())
            < 1
        {
            break; // no room left to answer: "length", as without a budget
        }
        wrapped_after = Some(thought);
        for &token in &extra {
            n += 1;
            raw_ids.push(token);
            let delta = detok.push(&codec.token_bytes(token));
            scan.feed(&delta);
            text.push_str(&delta);
        }
        prompt.extend_from_slice(&segment);
        prompt.extend_from_slice(&extra);
    }
    if cancel() {
        finish = Finish::Cancel;
    }
    Ok(Run {
        finish,
        completion_tokens: n,
        generated: raw_ids,
        wrapped_after,
        text,
    })
}

#[cfg(test)]
mod tests;
