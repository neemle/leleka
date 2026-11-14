//! Validation of the tool declarations in a request: only allowed JSON fields, text and boolean field types,
//! parameter schemas that reference only themselves, and the registration of each function or custom tool under its
//! flattened name. Kept apart from history replay and policy because it only inspects declarations.

use super::{HashMap, Identity, TOOL_LIMIT, Value, alias};

pub(super) fn fields<'a>(
    value: &'a Value,
    allowed: &[&str],
) -> Result<&'a serde_json::Map<String, Value>, &'static str> {
    let object = value.as_object().ok_or("expected_object")?;
    if object.keys().any(|key| !allowed.contains(&key.as_str())) {
        return Err("unsupported_field");
    }
    Ok(object)
}

pub(super) fn optional_text(value: &Value, key: &str) -> Result<(), &'static str> {
    if value.get(key).is_some_and(|v| !v.is_string()) {
        return Err("invalid_text_field");
    }
    Ok(())
}

pub(super) fn local_refs(value: &Value) -> Result<(), &'static str> {
    match value {
        Value::Object(object) => {
            for (key, child) in object {
                if matches!(key.as_str(), "$ref" | "$dynamicRef" | "$recursiveRef")
                    && child
                        .as_str()
                        .is_none_or(|reference| !reference.starts_with('#'))
                {
                    return Err("schema_references_must_be_local");
                }
                local_refs(child)?;
            }
        }
        Value::Array(array) => {
            for child in array {
                local_refs(child)?;
            }
        }
        _ => {}
    }
    Ok(())
}

pub(super) fn add_identity(
    tool: &Value,
    namespace: Option<&str>,
    identities: &mut HashMap<String, Identity>,
) -> Result<(), &'static str> {
    let custom = match tool["type"].as_str() {
        Some("function") => false,
        Some("custom") => true,
        _ => return Err("unsupported_tool_type"),
    };
    check_tool_fields(tool, custom)?;
    let name = tool["name"].as_str().ok_or("tool_name_required")?;
    let flat_name = alias(name, namespace)?;
    let identity = Identity {
        name: name.to_owned(),
        namespace: namespace.map(str::to_owned),
        custom,
    };
    if identities.len() >= TOOL_LIMIT || identities.insert(flat_name, identity).is_some() {
        return Err("tool_limit_or_duplicate_identity");
    }
    Ok(())
}

/// The declared fields of a function or custom tool: allowed keys, text description, object schema.
fn check_tool_fields(tool: &Value, custom: bool) -> Result<(), &'static str> {
    fields(
        tool,
        if custom {
            &["type", "name", "description", "format"]
        } else {
            &["type", "name", "description", "parameters", "strict"]
        },
    )?;
    optional_text(tool, "description")?;
    if tool.get("strict").is_some_and(|v| !v.is_boolean()) {
        return Err("invalid_strict");
    }
    if let Some(schema) = tool.get("parameters") {
        if !schema.is_object() || schema["type"] != "object" {
            return Err("parameters_must_be_object_schema");
        }
        local_refs(schema)?;
    }
    Ok(())
}
