//! Reading and checking the operator's MCP configuration at start: each server entry (a `command` or a `url`, with
//! the types of its fields) and the settings block (timeouts, result cap, round limit). A bad entry stops the start
//! with a message naming the entry, as the Original does.

use super::{BTreeMap, Map, Settings, Value, falsy, json};

pub(super) fn parse_config(
    name: &str,
    config: &Value,
    location: &str,
) -> Result<Map<String, Value>, String> {
    let Some(object) = config.as_object() else {
        return Err(format!(
            "[strata] {location}: MCP server {} must be an object with \"command\" or \"url\"",
            leleka_serving_policy::shared::py_str_repr(name)
        ));
    };
    let quoted = leleka_serving_policy::shared::py_str_repr(name);
    let prefix = format!("[strata] {location}: MCP server {quoted}");
    let problem = if object.get("url").is_some_and(|v| !falsy(v)) {
        url_problem(object, &prefix)
    } else {
        command_problem(object, &prefix)
    };
    match problem {
        Some(message) => Err(message),
        None => Ok(object.clone()),
    }
}

/// Whether `key` holds a truthy value that is not of the kind `is_kind` accepts.
fn misshapen(object: &Map<String, Value>, key: &str, is_kind: fn(&Value) -> bool) -> bool {
    object.get(key).is_some_and(|v| !falsy(v) && !is_kind(v))
}

/// What is wrong with the entry of a server reached by `url`, if anything.
fn url_problem(object: &Map<String, Value>, prefix: &str) -> Option<String> {
    if object.get("type") == Some(&json!("sse")) {
        return Some(format!(
            concat!(
                "{} uses the old SSE transport (\"type\": \"sse\"); Strata speaks Streamable HTTP - ",
                "most servers offer it at /mcp"
            ),
            prefix
        ));
    }
    misshapen(object, "headers", Value::is_object)
        .then(|| format!("{prefix}: \"headers\" must be an object"))
}

/// What is wrong with the entry of a server started by `command`, if anything.
fn command_problem(object: &Map<String, Value>, prefix: &str) -> Option<String> {
    if object
        .get("command")
        .and_then(Value::as_str)
        .is_none_or(|c| c.trim().is_empty())
    {
        return Some(format!(
            "{prefix} needs \"command\" (a program to start) or \"url\""
        ));
    }
    if misshapen(object, "args", Value::is_array) {
        return Some(format!("{prefix}: \"args\" must be a list"));
    }
    misshapen(object, "env", Value::is_object)
        .then(|| format!("{prefix}: \"env\" must be an object"))
}

/// `{"name": {...}}` with the entries checked; `"disabled": true` leaves one out.
pub fn servers_from(
    block: &Value,
    location: &str,
) -> Result<BTreeMap<String, Map<String, Value>>, String> {
    let mut out = BTreeMap::new();
    match block {
        Value::Null => {}
        Value::Object(map) => {
            for (name, config) in map {
                if config.get("disabled") == Some(&json!(true)) {
                    continue;
                }
                out.insert(name.clone(), parse_config(name, config, location)?);
            }
        }
        _ => {
            return Err(format!(
                "[strata] {location}: the MCP servers must be an object {{\"name\": {{...}}}}"
            ));
        }
    }
    Ok(out)
}

/// The message for a bad `mcp.<key>` setting.
fn bad_setting(key: &str, value: &Value, expected: &str) -> String {
    format!(
        "[strata] config mcp.{key}={}: {expected}",
        leleka_serving_policy::shared::py_repr(value)
    )
}

/// A number of seconds above zero (finite, and a JSON number rather than a string).
fn read_seconds(key: &str, value: &Value) -> Result<f64, String> {
    let number = value.is_number();
    value
        .as_f64()
        .filter(|v| number && *v > 0.0 && v.is_finite())
        .ok_or_else(|| bad_setting(key, value, "expected a number of seconds > 0"))
}

/// A positive integer, written as an integer or as a whole float.
fn read_count(key: &str, value: &Value) -> Result<u64, String> {
    value
        .as_u64()
        .filter(|v| *v >= 1)
        .or_else(|| {
            value
                .as_f64()
                .filter(|f| f.fract() == 0.0 && *f >= 1.0)
                .map(|f| f as u64)
        })
        .ok_or_else(|| bad_setting(key, value, "expected a positive integer"))
}

/// A positive integer as a `usize`, saturating.
fn read_size(key: &str, value: &Value) -> Result<usize, String> {
    Ok(usize::try_from(read_count(key, value)?).unwrap_or(usize::MAX))
}

/// The run config's optional `mcp` block: `timeout_s`, `max_result_chars`, `max_rounds`,
/// `start_timeout_s`.
pub fn settings_from(block: &Value) -> Result<Settings, String> {
    let mut settings = Settings::default();
    let Some(map) = block.as_object() else {
        return Ok(settings);
    };
    for (key, value) in map {
        match key.as_str() {
            "timeout_s" => settings.timeout_s = read_seconds(key, value)?,
            "start_timeout_s" => settings.start_timeout_s = read_seconds(key, value)?,
            "max_result_chars" => settings.max_result_chars = read_size(key, value)?,
            "max_rounds" => settings.max_rounds = read_size(key, value)?,
            other => crate::elog!(
                "config mcp.{other}={}: unknown key, ignored",
                leleka_serving_policy::shared::py_repr(value)
            ),
        }
    }
    Ok(settings)
}
