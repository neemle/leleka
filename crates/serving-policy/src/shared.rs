//! The server-wide Chat settings (`POST /settings`), the run config's `sampling` block, and how
//! both are merged under a request. Port of `serve/server.py` `clean_shared_defaults`,
//! `sampling_defaults_from_config`, `Service.with_shared`, `Service.run`'s default merge and
//! the `defaults` part of `GET /props`.
//!
//! Differences from the Original, all on the safe side:
//!
//! * integers wider than `u64` (a `seed`/`max_tokens`/`top_k` Python would keep as a big int)
//!   are rejected;
//! * config `temperature` above 2 is rejected here (the Original accepts any `>= 0` in the
//!   config but the request boundary of this port caps `temperature` at 2, so a larger default
//!   could never be applied);
//! * error text mirrors the Original's for the common cases and is golden-tested.

use leleka_sampler_ref::RequestSampling;
use leleka_sampler_ref::params::py_float_repr;
use serde_json::{Map, Number, Value};

/// The keys `POST /settings` accepts (`SHARED_KEYS`).
pub const SHARED_KEYS: [&str; 7] = [
    "reasoning_effort",
    "temperature",
    "top_p",
    "top_k",
    "seed",
    "max_tokens",
    "experimental_speed_projection",
];

/// `clean_shared_defaults` output: only the keys a client set.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct SharedDefaults {
    pub reasoning_effort: Option<String>,
    pub temperature: Option<f64>,
    pub top_p: Option<f64>,
    pub top_k: Option<i64>,
    pub seed: Option<u64>,
    pub max_tokens: Option<u64>,
    pub experimental_speed_projection: Option<bool>,
}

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

fn float_value(v: f64) -> Value {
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
    out.push(quote);
    out
}

fn is_number(v: &Value) -> bool {
    v.is_number()
}

fn as_f64(v: &Value) -> Option<f64> {
    v.as_f64()
}

/// An integral number as `i128`, or `None`.
fn integral(v: &Value) -> Option<i128> {
    if let Some(i) = v.as_i64() {
        return Some(i128::from(i));
    }
    if let Some(u) = v.as_u64() {
        return Some(i128::from(u));
    }
    let f = v.as_f64()?;
    (f.is_finite() && f.fract() == 0.0 && f.abs() < 1e18).then_some(f as i128)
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
        match key.as_str() {
            "reasoning_effort" => match value.as_str() {
                Some(e @ ("none" | "low" | "medium" | "high")) => {
                    out.reasoning_effort = Some(e.to_owned());
                }
                _ => return Err("reasoning_effort: none, low, medium or high".into()),
            },
            "temperature" => match as_f64(value) {
                Some(t) if is_number(value) && (0.0..=2.0).contains(&t) => {
                    out.temperature = Some(t)
                }
                _ => return Err("temperature: 0..2".into()),
            },
            "top_p" => match as_f64(value) {
                Some(p) if is_number(value) && p > 0.0 && p <= 1.0 => out.top_p = Some(p),
                _ => return Err("top_p: 0 < top_p <= 1".into()),
            },
            "top_k" => match integral(value) {
                Some(k) if is_number(value) && (1..=64).contains(&k) => out.top_k = Some(k as i64),
                _ => return Err("top_k: an integer 1..64".into()),
            },
            "seed" => match integral(value) {
                Some(s) if is_number(value) && s > 0 && s <= i128::from(u64::MAX) => {
                    out.seed = Some(s as u64);
                }
                _ => return Err("seed: a positive integer".into()),
            },
            "max_tokens" => match integral(value) {
                Some(s) if is_number(value) && s > 0 && s <= i128::from(u64::MAX) => {
                    out.max_tokens = Some(s as u64);
                }
                _ => return Err("max_tokens: a positive integer".into()),
            },
            "experimental_speed_projection" => match value.as_bool() {
                Some(b) => out.experimental_speed_projection = Some(b),
                None => return Err("experimental_speed_projection: true or false".into()),
            },
            other => return Err(format!("unknown setting {}", py_str_repr(other))),
        }
    }
    Ok(out)
}

/// The run config's `sampling` block (`sampling_defaults_from_config`).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ConfigSampling {
    pub sampling: RequestSampling,
    pub experimental_speed_projection: Option<bool>,
    /// Keys the Original names at startup and ignores.
    pub ignored: Vec<String>,
}

fn config_error(key: &str, value: &Value, expected: &str) -> String {
    format!(
        "[strata] config sampling.{key}={}: {expected}",
        py_repr(value)
    )
}

/// Parse the config's `sampling` object. A bad value is an error (the Original stops the start).
pub fn sampling_defaults_from_config(block: &Value) -> Result<ConfigSampling, String> {
    let map = match block {
        Value::Null => return Ok(ConfigSampling::default()),
        Value::Object(map) => map,
        _ => return Err("[strata] config sampling: expected an object".into()),
    };
    let mut out = ConfigSampling::default();
    for (key, value) in map {
        if value.is_null() {
            continue;
        }
        let number = is_number(value);
        let f = as_f64(value).filter(|_| number);
        match key.as_str() {
            "temperature" => match f {
                Some(v) if v >= 0.0 => out.sampling.temperature = Some(v),
                _ => {
                    return Err(config_error(
                        key,
                        value,
                        "expected a number >= 0 (0 = greedy)",
                    ));
                }
            },
            "top_p" => match f {
                Some(v) if v > 0.0 && v <= 1.0 => out.sampling.top_p = Some(v),
                _ => return Err(config_error(key, value, "expected 0 < top_p <= 1")),
            },
            "min_p" => match f {
                Some(v) if (0.0..=1.0).contains(&v) => out.sampling.min_p = Some(v),
                _ => return Err(config_error(key, value, "expected 0 <= min_p <= 1")),
            },
            "top_k" => match integral(value) {
                Some(k) if number && (1..=64).contains(&k) => out.sampling.top_k = Some(k as i64),
                _ => {
                    return Err(config_error(
                        key,
                        value,
                        "the sampled path takes an integer 1..64",
                    ));
                }
            },
            "presence_penalty" => match f {
                Some(v) if v >= 0.0 => out.sampling.presence_penalty = Some(v),
                _ => return Err(config_error(key, value, "expected a number >= 0")),
            },
            "frequency_penalty" => match f {
                Some(v) if v >= 0.0 => out.sampling.frequency_penalty = Some(v),
                _ => return Err(config_error(key, value, "expected a number >= 0")),
            },
            "repetition_penalty" => match f {
                Some(v) if v > 0.0 => out.sampling.repetition_penalty = Some(v),
                _ => return Err(config_error(key, value, "expected a number > 0 (1 = off)")),
            },
            "penalty_last_n" => match integral(value) {
                Some(n) if number && (0..=i128::from(i32::MAX)).contains(&n) => {
                    out.sampling.penalty_last_n = Some(n as i64);
                }
                _ => {
                    return Err(config_error(key, value, "expected a non-negative integer"));
                }
            },
            "seed" => match integral(value) {
                Some(s) if number && s > 0 && s <= i128::from(u64::MAX) => {
                    out.sampling.seed = Some(s as u64);
                }
                _ => return Err(config_error(key, value, "expected a positive integer")),
            },
            "experimental_speed_projection" => match value.as_bool() {
                Some(b) => out.experimental_speed_projection = Some(b),
                None => {
                    return Err(config_error(
                        key,
                        value,
                        "expected true or false (the default for requests that leave it out, when the engine has the vector)",
                    ));
                }
            },
            other => out.ignored.push(other.to_owned()),
        }
    }
    // The request boundary of this port refuses temperatures above 2; a default must be usable.
    out.sampling
        .validate_config_defaults()
        .map_err(|e| format!("[strata] config sampling.{}: {}", e.field, e.expected))?;
    Ok(out)
}

/// `Service.set_aliases`: the config's `aliases` - a list of names (or one comma-separated string), like
/// llama-server's `--alias`. Names are trimmed; empty names, the model's own name and duplicates are
/// dropped. `Err` for anything else.
pub fn normalize_aliases(value: &Value, model: &str) -> Result<Vec<String>, String> {
    let names: Vec<String> = match value {
        Value::Null => Vec::new(),
        Value::String(text) => text.split(',').map(str::to_owned).collect(),
        Value::Array(items) if items.iter().all(Value::is_string) => items
            .iter()
            .filter_map(|v| v.as_str().map(str::to_owned))
            .collect(),
        other => {
            return Err(format!(
                "aliases={}: expected a list of model names",
                py_repr(other)
            ));
        }
    };
    let mut out: Vec<String> = Vec::new();
    for name in names {
        let name = name.trim().to_owned();
        if !name.is_empty() && name != model && !out.contains(&name) {
            out.push(name);
        }
    }
    Ok(out)
}

/// The defaults a request starts from: the config block, then the shared settings on top
/// (`{**sampling_defaults, **shared}`). The speed-projection default comes the same way.
pub fn merged_defaults(config: &ConfigSampling, shared: &SharedDefaults) -> MergedDefaults {
    MergedDefaults {
        sampling: RequestSampling::overlay(&config.sampling, &shared.sampling()),
        experimental_speed_projection: shared
            .experimental_speed_projection
            .or(config.experimental_speed_projection),
    }
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct MergedDefaults {
    pub sampling: RequestSampling,
    pub experimental_speed_projection: Option<bool>,
}

impl MergedDefaults {
    /// `default_generation_settings.params` of `GET /props` (llama-server names).
    pub fn props_params(&self, shared: &SharedDefaults) -> Value {
        let mut params = Map::new();
        let s = &self.sampling;
        let mut put = |name: &str, value: Option<Value>| {
            if let Some(v) = value {
                params.insert(name.to_owned(), v);
            }
        };
        put("temperature", s.temperature.map(float_value));
        put("top_p", s.top_p.map(float_value));
        put("top_k", s.top_k.map(Value::from));
        put("min_p", s.min_p.map(float_value));
        put("seed", s.seed.map(Value::from));
        put("repeat_penalty", s.repetition_penalty.map(float_value));
        put("presence_penalty", s.presence_penalty.map(float_value));
        put("frequency_penalty", s.frequency_penalty.map(float_value));
        put("repeat_last_n", s.penalty_last_n.map(Value::from));
        params.insert(
            "n_predict".into(),
            shared.max_tokens.map_or(Value::from(-1), Value::from),
        );
        Value::Object(params)
    }
}

/// `with_shared`, `max_tokens` half: the shared limit when the request has none of its own.
pub fn shared_max_tokens(request_max: Option<u64>, shared: &SharedDefaults) -> Option<u64> {
    match request_max {
        Some(n) if n > 0 => Some(n),
        _ => shared.max_tokens.or(request_max),
    }
}

#[cfg(test)]
mod tests;
