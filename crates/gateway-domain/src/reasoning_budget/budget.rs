//! The budget rules and their token-stream parts: reading `reasoning_budget_tokens` with the Python-compatible 400
//! message (`python_repr`), the incremental UTF-8 decoder over token bytes, the scan that notices when the thinking
//! ends, and the real tokenizer as the loop's `TokenCodec`.

use std::fmt::Write as _;
use super::{REASONING_WRAP_UP, ReasoningScan, TokenCodec, Utf8Stream, Value, think_marker};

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

pub(super) fn float_repr(value: f64) -> String {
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

pub(super) fn string_repr(text: &str) -> String {
    let quote = if text.contains('\'') && !text.contains('"') {
        '"'
    } else {
        '\''
    };
    let mut out = String::with_capacity(text.len() + 2);
    out.push(quote);
    for c in text.chars() {
        push_repr_char(&mut out, c, quote);
    }
    out.push(quote);
    out
}

/// One character of a Python `repr` string: escaped, or as it is when it is printable.
fn push_repr_char(out: &mut String, c: char, quote: char) {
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
        c => push_code_escape(out, c),
    }
}

/// `\xNN`, `\uNNNN` or `\UNNNNNNNN`: the shortest form that holds the code point.
fn push_code_escape(out: &mut String, c: char) {
    let code = c as u32;
    let _ = if code < 0x100 {
        write!(out, "\\x{code:02x}")
    } else if code < 0x10000 {
        write!(out, "\\u{code:04x}")
    } else {
        write!(out, "\\U{code:08x}")
    };
}

/// `str.isprintable` for one character, from the categories Rust's standard library cannot name: Cc, Zs/Zl/Zp, the
/// Cf and Co blocks. Unassigned code points (Cn) are treated as printable.
pub(super) fn is_printable(c: char) -> bool {
    if c == ' ' {
        return true;
    }
    if c.is_control() {
        return false;
    }
    let code = c as u32;
    let private = matches!(code, 0xE000..=0xF8FF | 0xF0000..=0xFFFFD | 0x100000..=0x10FFFD);
    !(is_separator(code) || is_format(code) || private)
}

fn is_separator(code: u32) -> bool {
    matches!(
        code,
        0xA0 | 0x1680 | 0x2000..=0x200A | 0x2028 | 0x2029 | 0x202F | 0x205F | 0x3000
    )
}

fn is_format(code: u32) -> bool {
    matches!(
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
    )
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

impl ReasoningScan {
    pub(super) fn feed(&mut self, delta: &str) {
        if !self.reasoning {
            return;
        }
        self.held.push_str(delta);
        if think_marker::find_end(self.held.as_bytes()).is_some() {
            self.held.clear();
            self.reasoning = false;
            return;
        }
        let keep = think_marker::held_prefix_len(self.held.as_bytes());
        let cut = self.held.len() - keep;
        self.held.drain(..cut);
    }
}

impl TokenCodec for leleka_tokenizer::Tokenizer {
    fn token_bytes(&self, id: u32) -> Vec<u8> {
        self.decode_bytes(&[id]).unwrap_or_default()
    }

    fn wrap_up_ids(&self) -> Vec<u32> {
        self.encode(REASONING_WRAP_UP, true).unwrap_or_default()
    }
}
