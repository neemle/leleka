//! Moved out of the parent module by STRA-338: fn check_server, fn servers_from, fn settings_from.

#[allow(unused_imports)]
use super::*;

pub(super) fn check_server(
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
    let truthy = |key: &str| object.get(key).is_some_and(|v| !falsy(v));
    if truthy("url") {
        if object.get("type") == Some(&json!("sse")) {
            return Err(format!(
                "[strata] {location}: MCP server {quoted} uses the old SSE transport (\"type\": \"sse\"); Strata speaks Streamable HTTP - most servers offer it at /mcp"
            ));
        }
        if object
            .get("headers")
            .is_some_and(|h| !falsy(h) && !h.is_object())
        {
            return Err(format!(
                "[strata] {location}: MCP server {quoted}: \"headers\" must be an object"
            ));
        }
        return Ok(object.clone());
    }
    if object
        .get("command")
        .and_then(Value::as_str)
        .is_none_or(|c| c.trim().is_empty())
    {
        return Err(format!(
            "[strata] {location}: MCP server {quoted} needs \"command\" (a program to start) or \"url\""
        ));
    }
    if object
        .get("args")
        .is_some_and(|a| !falsy(a) && !a.is_array())
    {
        return Err(format!(
            "[strata] {location}: MCP server {quoted}: \"args\" must be a list"
        ));
    }
    if object
        .get("env")
        .is_some_and(|e| !falsy(e) && !e.is_object())
    {
        return Err(format!(
            "[strata] {location}: MCP server {quoted}: \"env\" must be an object"
        ));
    }
    Ok(object.clone())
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
                out.insert(name.clone(), check_server(name, config, location)?);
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

/// The run config's optional `mcp` block: `timeout_s`, `max_result_chars`, `max_rounds`,
/// `start_timeout_s`.
pub fn settings_from(block: &Value) -> Result<Settings, String> {
    let mut settings = Settings::default();
    let Some(map) = block.as_object() else {
        return Ok(settings);
    };
    for (key, value) in map {
        let number = value.is_number();
        let bad = |expected: &str| {
            format!(
                "[strata] config mcp.{key}={}: {expected}",
                leleka_serving_policy::shared::py_repr(value)
            )
        };
        match key.as_str() {
            "timeout_s" | "start_timeout_s" => {
                let seconds = value
                    .as_f64()
                    .filter(|v| number && *v > 0.0 && v.is_finite())
                    .ok_or_else(|| bad("expected a number of seconds > 0"))?;
                if key == "timeout_s" {
                    settings.timeout_s = seconds;
                } else {
                    settings.start_timeout_s = seconds;
                }
            }
            "max_result_chars" | "max_rounds" => {
                let count = value
                    .as_u64()
                    .filter(|v| *v >= 1)
                    .or_else(|| {
                        value
                            .as_f64()
                            .filter(|f| f.fract() == 0.0 && *f >= 1.0)
                            .map(|f| f as u64)
                    })
                    .ok_or_else(|| bad("expected a positive integer"))?;
                if key == "max_result_chars" {
                    settings.max_result_chars = usize::try_from(count).unwrap_or(usize::MAX);
                } else {
                    settings.max_rounds = usize::try_from(count).unwrap_or(usize::MAX);
                }
            }
            other => crate::elog!(
                "config mcp.{other}={}: unknown key, ignored",
                leleka_serving_policy::shared::py_repr(value)
            ),
        }
    }
    Ok(settings)
}
