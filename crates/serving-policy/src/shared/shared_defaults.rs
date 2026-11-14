//! Validation and JSON form of the server-wide shared defaults (POST /settings): clean_shared_defaults with the
//! Original error texts, SharedDefaults JSON and sampling conversion, and Python repr helpers for those messages.

use super::{Map, Number, RequestSampling, SharedDefaults, Value, py_float_repr};

impl SharedDefaults {
    pub fn is_empty(&self) -> bool {
        *self == Self::default()
    }

    /// The JSON object `/settings` answers with and persists (`defaults`).
    pub fn to_json(&self) -> Value {
        let mut out = Map::new();
        if let Some(v) = &self.reasoning_effort {
            out.insert("reasoning_effort".into(), Value::String(v.clone()));
        }
        if let Some(v) = self.temperature {
            out.insert("temperature".into(), float_value(v));
        }
        if let Some(v) = self.top_p {
            out.insert("top_p".into(), float_value(v));
        }
        if let Some(v) = self.top_k {
            out.insert("top_k".into(), Value::from(v));
        }
        if let Some(v) = self.seed {
            out.insert("seed".into(), Value::from(v));
        }
        if let Some(v) = self.max_tokens {
            out.insert("max_tokens".into(), Value::from(v));
        }
        if let Some(v) = self.experimental_speed_projection {
            out.insert("experimental_speed_projection".into(), Value::Bool(v));
        }
        Value::Object(out)
    }

    /// The sampling subset the shared settings carry.
    pub fn sampling(&self) -> RequestSampling {
        RequestSampling {
            temperature: self.temperature,
            top_p: self.top_p,
            top_k: self.top_k,
            seed: self.seed,
            ..Default::default()
        }
    }
}

pub(super) fn float_value(v: f64) -> Value {
    Number::from_f64(v).map_or(Value::Null, Value::Number)
}

/// Python's `repr()` of a JSON-ish value, for the Original's error text.
pub fn py_repr(value: &Value) -> String {
    match value {
        Value::Null => "None".into(),
        Value::Bool(true) => "True".into(),
        Value::Bool(false) => "False".into(),
        Value::Number(n) => match n.as_i64() {
            Some(i) => i.to_string(),
            None => match n.as_u64() {
                Some(u) => u.to_string(),
                None => py_float_repr(n.as_f64().unwrap_or(f64::NAN)),
            },
        },
        Value::String(s) => py_str_repr(s),
        Value::Array(items) => format!(
            "[{}]",
            items.iter().map(py_repr).collect::<Vec<_>>().join(", ")
        ),
        Value::Object(map) => format!(
            "{{{}}}",
            map.iter()
                .map(|(k, v)| format!("{}: {}", py_str_repr(k), py_repr(v)))
                .collect::<Vec<_>>()
                .join(", ")
        ),
    }
}

/// One character of a `repr(str)` body quoted with `quote`.
fn push_escaped(out: &mut String, c: char, quote: char) {
    match c {
        '\\' => out.push_str("\\\\"),
        '\n' => out.push_str("\\n"),
        '\r' => out.push_str("\\r"),
        '\t' => out.push_str("\\t"),
        c if c == quote => {
            out.push('\\');
            out.push(c);
        }
        c if (c as u32) < 0x20 || c as u32 == 0x7f => {
            out.push_str(&format!("\\x{:02x}", c as u32));
        }
        c => out.push(c),
    }
}

/// Python's `repr(str)`: single quotes unless the text has a single and no double quote.
pub fn py_str_repr(s: &str) -> String {
    let quote = if s.contains('\'') && !s.contains('"') {
        '"'
    } else {
        '\''
    };
    let mut out = String::new();
    out.push(quote);
    for c in s.chars() {
        push_escaped(&mut out, c, quote);
    }
    out.push(quote);
    out
}

pub(super) fn is_number(v: &Value) -> bool {
    v.is_number()
}

pub(super) fn as_f64(v: &Value) -> Option<f64> {
    v.as_f64()
}

/// An integral number as `i128`, or `None`.
pub(super) fn integral(v: &Value) -> Option<i128> {
    if let Some(i) = v.as_i64() {
        return Some(i128::from(i));
    }
    if let Some(u) = v.as_u64() {
        return Some(i128::from(u));
    }
    let f = v.as_f64()?;
    (f.is_finite() && f.fract() == 0.0 && f.abs() < 1e18).then_some(f as i128)
}

fn set_reasoning_effort(out: &mut SharedDefaults, value: &Value) -> Result<(), String> {
    match value.as_str() {
        Some(e @ ("none" | "low" | "medium" | "high")) => {
            out.reasoning_effort = Some(e.to_owned());
            Ok(())
        }
        _ => Err("reasoning_effort: none, low, medium or high".into()),
    }
}

fn set_float_ranges(out: &mut SharedDefaults, key: &str, value: &Value) -> Result<(), String> {
    match (key, as_f64(value)) {
        ("temperature", Some(t)) if is_number(value) && (0.0..=2.0).contains(&t) => {
            out.temperature = Some(t)
        }
        ("temperature", _) => return Err("temperature: 0..2".into()),
        (_, Some(p)) if is_number(value) && p > 0.0 && p <= 1.0 => out.top_p = Some(p),
        _ => return Err("top_p: 0 < top_p <= 1".into()),
    }
    Ok(())
}

/// A positive integer that fits `u64` (`seed`, `max_tokens`).
fn positive_u64(value: &Value) -> Option<u64> {
    match integral(value) {
        Some(s) if is_number(value) && s > 0 && s <= i128::from(u64::MAX) => Some(s as u64),
        _ => None,
    }
}

fn set_integers(out: &mut SharedDefaults, key: &str, value: &Value) -> Result<(), String> {
    match key {
        "top_k" => match integral(value) {
            Some(k) if is_number(value) && (1..=64).contains(&k) => out.top_k = Some(k as i64),
            _ => return Err("top_k: an integer 1..64".into()),
        },
        "seed" => out.seed = Some(positive_u64(value).ok_or("seed: a positive integer")?),
        _ => out.max_tokens = Some(positive_u64(value).ok_or("max_tokens: a positive integer")?),
    }
    Ok(())
}

/// Apply one non-empty `key: value` of the defaults object.
fn apply_default(out: &mut SharedDefaults, key: &str, value: &Value) -> Result<(), String> {
    match key {
        "reasoning_effort" => set_reasoning_effort(out, value),
        "temperature" | "top_p" => set_float_ranges(out, key, value),
        "top_k" | "seed" | "max_tokens" => set_integers(out, key, value),
        "experimental_speed_projection" => match value.as_bool() {
            Some(b) => {
                out.experimental_speed_projection = Some(b);
                Ok(())
            }
            None => Err("experimental_speed_projection: true or false".into()),
        },
        other => Err(format!("unknown setting {}", py_str_repr(other))),
    }
}

/// `clean_shared_defaults`: `Ok` with only the known, valid keys; `Err` names the first bad one
/// (the message the Original's `ValueError` carries).
pub fn clean_shared_defaults(defaults: &Value) -> Result<SharedDefaults, String> {
    let map = match defaults {
        Value::Null => return Ok(SharedDefaults::default()),
        Value::Object(map) => map,
        _ => return Err("defaults must be an object".into()),
    };
    let mut out = SharedDefaults::default();
    for (key, value) in map {
        if value.is_null() || value.as_str() == Some("") {
            continue;
        }
        apply_default(&mut out, key, value)?;
    }
    Ok(out)
}

pub(super) fn config_error(key: &str, value: &Value, expected: &str) -> String {
    format!(
        "[strata] config sampling.{key}={}: {expected}",
        py_repr(value)
    )
}
