//! The typed value of a tool-call parameter: raw text for string parameters, JSON for the others, with repair of the
//! mechanical slips a model makes in an array or object (the `Lenient` reader) and the rule that a string union keeps
//! its text.

use super::{Kinds, Lenient, Map, Notes, Value};

/// `lossy`: also repair what needs a guess (`Options::recovery`).
pub(super) fn parameter_value(
    raw: &str,
    declared: Option<&Value>,
    lossy: bool,
    found: &mut Notes,
) -> Value {
    let text = || Value::String(raw.to_owned());
    if declared.is_some_and(|kind| kind == "string") {
        return text();
    }
    let kinds = Kinds::of(declared);
    let parsed = match serde_json::from_str::<Value>(raw) {
        Ok(parsed) => parsed,
        Err(_) => {
            return python_literal(raw, declared, found)
                .or_else(|| repair_damaged(raw, &kinds, lossy, found))
                .unwrap_or_else(text);
        }
    };
    if let Some(value) = repair_quoted(&parsed, &kinds, lossy, found) {
        return value;
    }
    if string_union_keeps_text(declared, &parsed) {
        return text();
    }
    parsed
}

/// Python's `True`, `False` and `None` for a boolean or nullable parameter. A parameter that may be a string keeps
/// its text.
fn python_literal(raw: &str, declared: Option<&Value>, found: &mut Notes) -> Option<Value> {
    let value = match raw.trim() {
        "True" => Value::Bool(true),
        "False" => Value::Bool(false),
        "None" => Value::Null,
        _ => return None,
    };
    let declared = declared?;
    let kinds = declared.as_array().map_or(std::slice::from_ref(declared), Vec::as_slice);
    let fits = kinds.iter().any(|kind| declares_kind(kind, &value)) && !kinds.iter().any(|kind| kind == "string");
    fits.then(|| {
        found.repaired_arguments += 1;
        value
    })
}

/// A slightly damaged array or object (a trailing comma, single quotes, Python's True/None) is read as written.
fn repair_damaged(raw: &str, kinds: &Kinds, lossy: bool, found: &mut Notes) -> Option<Value> {
    if kinds.structured()
        && let Some(value) = repair_json(raw, lossy).filter(|value| kinds.fits(value))
    {
        found.repaired_arguments += 1;
        return Some(value);
    }
    None
}

/// An array or object written as a JSON string of itself.
fn repair_quoted(parsed: &Value, kinds: &Kinds, lossy: bool, found: &mut Notes) -> Option<Value> {
    if kinds.structured()
        && let Value::String(inner) = parsed
        && matches!(inner.trim_start().chars().next(), Some('[' | '{'))
    {
        let value = serde_json::from_str::<Value>(inner)
            .ok()
            .or_else(|| repair_json(inner, lossy));
        if let Some(value) = value.filter(|value| kinds.fits(value)) {
            found.repaired_arguments += 1;
            return Some(value);
        }
    }
    None
}

/// Qwen's string parameters are raw text, not JSON string literals.
/// A union may opt into another JSON type, but must not turn a nullable
/// string such as 123 into an undeclared number (or strip its quotes).
fn string_union_keeps_text(declared: Option<&Value>, parsed: &Value) -> bool {
    let Some(types) = declared.and_then(Value::as_array) else {
        return false;
    };
    types.iter().any(|kind| kind == "string") && !types.iter().any(|kind| declares_kind(kind, parsed))
}

/// Whether the declared type `kind` is the JSON type of `parsed`.
fn declares_kind(kind: &Value, parsed: &Value) -> bool {
    match kind.as_str() {
        Some("null") => parsed.is_null(),
        Some("boolean") => parsed.is_boolean(),
        Some("number") => parsed.is_number(),
        Some("integer") => parsed.as_f64().is_some_and(|n| n.fract() == 0.0),
        Some("object") => parsed.is_object(),
        Some("array") => parsed.is_array(),
        _ => false,
    }
}

/// A reader for the mechanical slips a model makes inside an array or object argument: a trailing or doubled comma,
/// single quotes, Python's `True`/`False`/`None`, and extra closing brackets at the end. It is only asked about text
/// that is not valid JSON. It never guesses a value and never drops or invents one: a string cut short, an unknown
/// word, a bare string where a member belongs, a missing colon: anything else is not repaired. With `lossy`
/// (`Options::recovery`) it also closes brackets left open at the end of the text and drops a bare string where an
/// object member belongs.
pub(super) fn repair_json(raw: &str, lossy: bool) -> Option<Value> {
    let text = raw.trim();
    if !text.starts_with(['[', '{']) || text.len() > 1 << 20 {
        return None;
    }
    let mut reader = Lenient {
        chars: text.chars().collect(),
        at: 0,
        lossy,
    };
    let value = reader.value(0).ok()?;
    let rest: String = reader.chars[reader.at.min(reader.chars.len())..]
        .iter()
        .collect();
    rest.trim_matches(|c: char| "]}) \t\r\n".contains(c))
        .is_empty()
        .then_some(value)
}

impl Lenient {
    pub(super) fn peek(&mut self) -> Option<char> {
        while self
            .chars
            .get(self.at)
            .is_some_and(|c| matches!(c, ' ' | '\t' | '\r' | '\n'))
        {
            self.at += 1;
        }
        self.chars.get(self.at).copied()
    }

    pub(super) fn string(&mut self) -> Result<String, ()> {
        let quote = self.chars[self.at];
        self.at += 1;
        let mut out = String::new();
        while let Some(&c) = self.chars.get(self.at) {
            self.at += 1;
            if c == quote {
                return Ok(out);
            }
            if c != '\\' {
                out.push(c);
                continue;
            }
            out.push(self.escape()?);
        }
        Err(())
    }

    /// The character an escape stands for; the backslash is already read.
    fn escape(&mut self) -> Result<char, ()> {
        let escape = *self.chars.get(self.at).ok_or(())?;
        self.at += 1;
        Ok(match escape {
            '"' | '\'' | '\\' | '/' => escape,
            'b' => '\u{8}',
            'f' => '\u{c}',
            'n' => '\n',
            'r' => '\r',
            't' => '\t',
            'u' => self.unicode_escape()?,
            _ => return Err(()),
        })
    }

    /// A `\u` escape (the `\u` is already read), joined with the low half when it is a high surrogate.
    fn unicode_escape(&mut self) -> Result<char, ()> {
        let mut unit = self.hex4()?;
        if (0xd800..0xdc00).contains(&unit) {
            // a surrogate pair: U+1F600
            if self.chars.get(self.at) != Some(&'\\') || self.chars.get(self.at + 1) != Some(&'u') {
                return Err(());
            }
            self.at += 2;
            let low = self.hex4()?;
            if !(0xdc00..0xe000).contains(&low) {
                return Err(());
            }
            unit = 0x10000 + ((unit - 0xd800) << 10) + (low - 0xdc00);
        }
        char::from_u32(unit).ok_or(())
    }

    pub(super) fn hex4(&mut self) -> Result<u32, ()> {
        let digits: String = self
            .chars
            .get(self.at..self.at + 4)
            .ok_or(())?
            .iter()
            .collect();
        self.at += 4;
        u32::from_str_radix(&digits, 16).map_err(|_| ())
    }

    pub(super) fn value(&mut self, depth: usize) -> Result<Value, ()> {
        if depth > 64 {
            return Err(());
        }
        match self.peek().ok_or(())? {
            '{' => self.object(depth + 1),
            '[' => self.array(depth + 1),
            '"' | '\'' => self.string().map(Value::String),
            _ => self.bare_word(),
        }
    }

    /// `true`, `False`, `None`, a number ...: a word up to the next separator.
    fn bare_word(&mut self) -> Result<Value, ()> {
        let start = self.at;
        while self
            .chars
            .get(self.at)
            .is_some_and(|c| !c.is_whitespace() && !matches!(c, ',' | ']' | '}' | ':'))
        {
            self.at += 1;
        }
        let word: String = self.chars[start..self.at].iter().collect();
        match word.as_str() {
            "true" | "True" => Ok(Value::Bool(true)),
            "false" | "False" => Ok(Value::Bool(false)),
            "null" | "None" => Ok(Value::Null),
            _ => serde_json::from_str::<Value>(&word)
                .ok()
                .filter(Value::is_number)
                .ok_or(()),
        }
    }

    pub(super) fn object(&mut self, depth: usize) -> Result<Value, ()> {
        self.at += 1;
        let mut members = Map::new();
        loop {
            match self.peek() {
                Some('}') => {
                    self.at += 1;
                    return Ok(Value::Object(members));
                }
                None if self.lossy => return Ok(Value::Object(members)),
                Some(',') => {
                    self.at += 1;
                    continue;
                }
                Some('"' | '\'') => {}
                _ => return Err(()),
            }
            self.member(&mut members, depth)?;
        }
    }

    /// `"key": value` (or, in `lossy` mode, a bare key that is dropped).
    fn member(&mut self, members: &mut Map<String, Value>, depth: usize) -> Result<(), ()> {
        let key = self.string()?;
        match self.peek() {
            Some(':') => {
                self.at += 1;
                let value = self.value(depth)?;
                members.insert(key, value);
            }
            // a bare string where a member belongs is dropped
            Some(',' | '}') | None if self.lossy => {}
            _ => return Err(()),
        }
        Ok(())
    }

    pub(super) fn array(&mut self, depth: usize) -> Result<Value, ()> {
        self.at += 1;
        let mut items = Vec::new();
        loop {
            match self.peek() {
                Some(']') => {
                    self.at += 1;
                    return Ok(Value::Array(items));
                }
                None if self.lossy => return Ok(Value::Array(items)),
                None => return Err(()),
                Some(',') => {
                    self.at += 1;
                    continue;
                }
                Some(_) => {}
            }
            items.push(self.value(depth)?);
            self.item_end()?;
        }
    }

    /// After an array item comes a comma or the closing bracket (or the end of the text, in `lossy` mode).
    fn item_end(&mut self) -> Result<(), ()> {
        match self.peek() {
            Some(',' | ']') => Ok(()),
            None if self.lossy => Ok(()),
            _ => Err(()),
        }
    }
}
