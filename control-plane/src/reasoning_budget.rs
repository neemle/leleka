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
mod tests {
    use super::*;
    use serde_json::json;

    fn budget(request: Value, default: Value) -> Result<Option<u64>, String> {
        reasoning_budget(Some(&request), &default)
    }

    #[test]
    fn budget_rules() {
        assert_eq!(budget(json!({}), json!(0)), Ok(None));
        assert_eq!(budget(json!({}), json!(7)), Ok(Some(7)));
        assert_eq!(
            budget(json!({"reasoning_budget_tokens": 5}), json!(7)),
            Ok(Some(5))
        );
        assert_eq!(
            budget(json!({"reasoning_budget_tokens": 0}), json!(7)),
            Ok(None)
        );
        assert_eq!(
            budget(json!({"reasoning_budget_tokens": -3}), json!(7)),
            Ok(None)
        );
        assert_eq!(
            budget(json!({"reasoning_budget_tokens": 4.0}), json!(0)),
            Ok(Some(4))
        );
        assert_eq!(
            budget(json!({"reasoning_budget_tokens": null}), json!(9)),
            Ok(Some(9))
        );
        assert_eq!(reasoning_budget(None, &json!(2)), Ok(Some(2)));
        assert_eq!(
            budget(json!({"reasoning_budget_tokens": 1.5}), json!(0)).unwrap_err(),
            "reasoning_budget_tokens=1.5: expected a whole number of tokens (0: no budget)"
        );
        assert_eq!(
            budget(json!({"reasoning_budget_tokens": true}), json!(0)).unwrap_err(),
            "reasoning_budget_tokens=True: expected a whole number of tokens (0: no budget)"
        );
        assert_eq!(
            budget(json!({"reasoning_budget_tokens": "it's"}), json!(0)).unwrap_err(),
            "reasoning_budget_tokens=\"it's\": expected a whole number of tokens (0: no budget)"
        );
    }

    #[test]
    fn python_float_repr() {
        assert_eq!(float_repr(1e-5), "1e-05");
        assert_eq!(float_repr(2.5e-7), "2.5e-07");
        assert_eq!(float_repr(1e16), "1e+16");
        assert_eq!(float_repr(0.0001), "0.0001");
        assert_eq!(float_repr(123456789.125), "123456789.125");
        assert_eq!(float_repr(2.0), "2.0");
    }

    #[test]
    fn utf8_stream_holds_split_characters() {
        let mut stream = Utf8Stream::default();
        assert_eq!(stream.push(&[0xE4]), "");
        assert!(stream.pending());
        assert_eq!(stream.push(&[0xBD]), "");
        assert_eq!(stream.push(&[0xA0, b'!']), "\u{4f60}!");
        assert!(!stream.pending());
        assert_eq!(stream.push(&[0xFF, b'a']), "\u{FFFD}a");
        assert_eq!(stream.push(&[0xE4, b'a']), "\u{FFFD}a");
    }

    struct Bytes;

    impl TokenCodec for Bytes {
        fn token_bytes(&self, id: u32) -> Vec<u8> {
            vec![id as u8]
        }

        fn wrap_up_ids(&self) -> Vec<u32> {
            REASONING_WRAP_UP.bytes().map(u32::from).collect()
        }
    }

    struct Scripted {
        streams: Vec<Vec<u32>>,
        calls: Vec<(Vec<u32>, usize)>,
    }

    impl TokenEngine for Scripted {
        fn generate<'a>(
            &'a mut self,
            prompt: &[u32],
            max_new: usize,
        ) -> Box<dyn Iterator<Item = Result<u32, String>> + 'a> {
            self.calls.push((prompt.to_vec(), max_new));
            let call = self.calls.len() - 1;
            let stream = self.streams.get(call).cloned().unwrap_or_default();
            Box::new(stream.into_iter().take(max_new).map(Ok))
        }
    }

    fn ids(text: &str) -> Vec<u32> {
        text.bytes().map(u32::from).collect()
    }

    #[test]
    fn wraps_at_the_budget_and_continues_from_the_longer_prompt() {
        let mut engine = Scripted {
            streams: vec![ids("aaaaaaaaaaaaaaaaaaaa"), ids("answer")],
            calls: Vec::new(),
        };
        let stops = HashSet::from([0u32]);
        let request = RunRequest {
            prompt: &[1, 2, 3],
            thinking: true,
            budget: Some(4),
            max_new: 500,
            stop_ids: &stops,
        };
        let run = run(&mut engine, &Bytes, &request, &|| false).unwrap();
        assert_eq!(run.wrapped_after, Some(4));
        assert_eq!(run.finish, Finish::Length);
        assert_eq!(run.text, format!("aaaa{REASONING_WRAP_UP}answer"));
        let extra = Bytes.wrap_up_ids();
        assert_eq!(engine.calls.len(), 2);
        assert_eq!(engine.calls[0], (vec![1, 2, 3], 500));
        let mut second = vec![1, 2, 3];
        second.extend(ids("aaaa"));
        second.extend(&extra);
        assert_eq!(engine.calls[1], (second, 500 - 4 - extra.len()));
        assert_eq!(run.completion_tokens, 4 + extra.len() + 6);
    }

    #[test]
    fn no_wrap_when_thinking_ends_first_or_the_room_is_short() {
        let stops = HashSet::from([0u32]);
        let mut engine = Scripted {
            streams: vec![ids("ab</think>cd")],
            calls: Vec::new(),
        };
        let request = RunRequest {
            prompt: &[],
            thinking: true,
            budget: Some(3),
            max_new: 100,
            stop_ids: &stops,
        };
        let finished = run(&mut engine, &Bytes, &request, &|| false).unwrap();
        assert_eq!(finished.wrapped_after, None);
        assert_eq!(engine.calls.len(), 1);

        let mut engine = Scripted {
            streams: vec![ids("aaaaaaaa")],
            calls: Vec::new(),
        };
        let tight = RunRequest {
            max_new: 3 + Bytes.wrap_up_ids().len(),
            budget: Some(3),
            ..request
        };
        let finished = run(&mut engine, &Bytes, &tight, &|| false).unwrap();
        assert_eq!(finished.wrapped_after, None);
        assert_eq!(finished.completion_tokens, 3);
        assert_eq!(engine.calls.len(), 1);
    }

    #[test]
    fn waits_for_a_clean_point() {
        // the budget (2) is reached while "<" is held back as a possible "</think>" and again inside a 3-byte character
        let mut stream = ids("a<");
        stream.extend([0xE4u32, 0xBD, 0xA0, u32::from(b'x')]);
        let mut engine = Scripted {
            streams: vec![stream, ids("ok")],
            calls: Vec::new(),
        };
        let stops = HashSet::new();
        let request = RunRequest {
            prompt: &[],
            thinking: true,
            budget: Some(2),
            max_new: 200,
            stop_ids: &stops,
        };
        let finished = run(&mut engine, &Bytes, &request, &|| false).unwrap();
        // "a", "<" (held back), 0xE4 and 0xBD (a character split across tokens), 0xA0 (whole, and the "<" before it
        // can no longer start the tag): the first clean point is the fifth token
        assert_eq!(finished.wrapped_after, Some(5));
    }

    #[test]
    fn stop_token_and_cancel() {
        let stops = HashSet::from([7u32]);
        let mut engine = Scripted {
            streams: vec![vec![b'a'.into(), 7, b'b'.into()]],
            calls: Vec::new(),
        };
        let request = RunRequest {
            prompt: &[],
            thinking: false,
            budget: Some(1),
            max_new: 10,
            stop_ids: &stops,
        };
        let stopped = run(&mut engine, &Bytes, &request, &|| false).unwrap();
        assert_eq!(
            (stopped.finish, stopped.completion_tokens),
            (Finish::Stop, 2)
        );
        assert_eq!(stopped.generated, vec![u32::from(b'a'), 7]);
        assert_eq!(stopped.wrapped_after, None);
        let mut engine = Scripted {
            streams: vec![ids("zz")],
            calls: Vec::new(),
        };
        let cancelled = run(&mut engine, &Bytes, &request, &|| true).unwrap();
        assert_eq!(cancelled.finish, Finish::Cancel);
    }
}
