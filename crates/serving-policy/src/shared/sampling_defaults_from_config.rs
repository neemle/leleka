//! Moved out of the parent module by STRA-338: fn sampling_defaults_from_config, fn normalize_aliases, fn merged_defaults, impl MergedDefaults, fn shared_max_tokens.

#[allow(unused_imports)]
use super::*;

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
        let field = Field {
            key,
            value,
            number,
            f: as_f64(value).filter(|_| number),
        };
        apply_field(&mut out, &field)?;
    }
    // The request boundary of this port refuses temperatures above 2; a default must be usable.
    out.sampling
        .validate_config_defaults()
        .map_err(|e| format!("[strata] config sampling.{}: {}", e.field, e.expected))?;
    Ok(out)
}

/// One non-null entry of the `sampling` object with its numeric reading.
struct Field<'a> {
    key: &'a str,
    value: &'a Value,
    number: bool,
    f: Option<f64>,
}

impl Field<'_> {
    fn error(&self, expected: &str) -> String {
        config_error(self.key, self.value, expected)
    }
}

/// Stores one entry in `out`; a key no group knows is listed as ignored.
fn apply_field(out: &mut ConfigSampling, field: &Field<'_>) -> Result<(), String> {
    let handled = range_field(out, field)
        .or_else(|| penalty_field(out, field))
        .or_else(|| integer_field(out, field))
        .or_else(|| flag_field(out, field));
    match handled {
        Some(result) => result,
        None => {
            out.ignored.push(field.key.to_owned());
            Ok(())
        }
    }
}

fn range_field(out: &mut ConfigSampling, field: &Field<'_>) -> Option<Result<(), String>> {
    let f = field.f;
    let stored = match field.key {
        "temperature" => match f {
            Some(v) if v >= 0.0 => {
                out.sampling.temperature = Some(v);
                Ok(())
            }
            _ => Err("expected a number >= 0 (0 = greedy)"),
        },
        "top_p" => match f {
            Some(v) if v > 0.0 && v <= 1.0 => {
                out.sampling.top_p = Some(v);
                Ok(())
            }
            _ => Err("expected 0 < top_p <= 1"),
        },
        "min_p" => match f {
            Some(v) if (0.0..=1.0).contains(&v) => {
                out.sampling.min_p = Some(v);
                Ok(())
            }
            _ => Err("expected 0 <= min_p <= 1"),
        },
        _ => return None,
    };
    Some(stored.map_err(|expected| field.error(expected)))
}

fn penalty_field(out: &mut ConfigSampling, field: &Field<'_>) -> Option<Result<(), String>> {
    let f = field.f;
    let stored = match field.key {
        "presence_penalty" => match f {
            Some(v) if v >= 0.0 => {
                out.sampling.presence_penalty = Some(v);
                Ok(())
            }
            _ => Err("expected a number >= 0"),
        },
        "frequency_penalty" => match f {
            Some(v) if v >= 0.0 => {
                out.sampling.frequency_penalty = Some(v);
                Ok(())
            }
            _ => Err("expected a number >= 0"),
        },
        "repetition_penalty" => match f {
            Some(v) if v > 0.0 => {
                out.sampling.repetition_penalty = Some(v);
                Ok(())
            }
            _ => Err("expected a number > 0 (1 = off)"),
        },
        _ => return None,
    };
    Some(stored.map_err(|expected| field.error(expected)))
}

fn integer_field(out: &mut ConfigSampling, field: &Field<'_>) -> Option<Result<(), String>> {
    let (number, int) = (field.number, integral(field.value));
    let stored = match field.key {
        "top_k" => match int {
            Some(k) if number && (1..=64).contains(&k) => {
                out.sampling.top_k = Some(k as i64);
                Ok(())
            }
            _ => Err("the sampled path takes an integer 1..64"),
        },
        "penalty_last_n" => match int {
            Some(n) if number && (0..=i128::from(i32::MAX)).contains(&n) => {
                out.sampling.penalty_last_n = Some(n as i64);
                Ok(())
            }
            _ => Err("expected a non-negative integer"),
        },
        "seed" => match int {
            Some(s) if number && s > 0 && s <= i128::from(u64::MAX) => {
                out.sampling.seed = Some(s as u64);
                Ok(())
            }
            _ => Err("expected a positive integer"),
        },
        _ => return None,
    };
    Some(stored.map_err(|expected| field.error(expected)))
}

fn flag_field(out: &mut ConfigSampling, field: &Field<'_>) -> Option<Result<(), String>> {
    if field.key != "experimental_speed_projection" {
        return None;
    }
    Some(match field.value.as_bool() {
        Some(b) => {
            out.experimental_speed_projection = Some(b);
            Ok(())
        }
        None => Err(field.error(concat!(
            "expected true or false (the default for requests that leave it out, ",
            "when the engine has the vector)"
        ))),
    })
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
