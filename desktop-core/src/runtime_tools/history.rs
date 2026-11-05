//! Moved out of the parent module by STRA-338: fn history, fn completed_item.

#[allow(unused_imports)]
use super::*;

pub(super) fn history(
    input: &Value,
    policy: &ToolPolicy,
    owned: &mut Vec<(Role, String)>,
) -> Result<(), &'static str> {
    if let Some(text) = input.as_str() {
        owned.push((Role::User, text.to_owned()));
        return Ok(());
    }
    let items = input.as_array().ok_or("invalid_input")?;
    if items.is_empty() || items.len() > ITEM_LIMIT {
        return Err("input_item_limit");
    }
    let mut pending: Vec<Pending> = Vec::new();
    let mut seen = HashSet::new();
    let mut item_ids = HashSet::new();
    for item in items {
        if let Some(id) = item.get("id")
            && !item_ids.insert(valid_id(id)?.to_owned())
        {
            return Err("duplicate_item_id");
        }
        let kind = item
            .get("type")
            .map(|v| v.as_str().ok_or("invalid_item_type"))
            .transpose()?
            .unwrap_or("message");
        match kind {
            "message" => {
                fields(item, &["type", "id", "status", "role", "content"])?;
                completed_item(item)?;
                if !pending.is_empty() {
                    return Err("unresolved_tool_history");
                }
                let role = match item["role"].as_str() {
                    Some("system") => Role::System,
                    Some("developer") => Role::Developer,
                    Some("user") => Role::User,
                    Some("assistant") => Role::Assistant,
                    _ => return Err("invalid_role"),
                };
                owned.push((
                    role,
                    content(item.get("content").ok_or("content_required")?, false)?,
                ));
            }
            "function_call" | "custom_tool_call" => {
                let custom = kind == "custom_tool_call";
                fields(
                    item,
                    if custom {
                        &[
                            "type",
                            "id",
                            "status",
                            "call_id",
                            "name",
                            "namespace",
                            "input",
                        ]
                    } else {
                        &[
                            "type",
                            "id",
                            "status",
                            "call_id",
                            "name",
                            "namespace",
                            "arguments",
                        ]
                    },
                )?;
                completed_item(item)?;
                if pending.iter().any(|call| call.output.is_some()) {
                    return Err("call_after_tool_result");
                }
                let id = valid_id(&item["call_id"])?;
                if !seen.insert(id.to_owned()) {
                    return Err("duplicate_call_id");
                }
                let name = policy.identity(item, custom)?;
                let arguments = if custom {
                    json!({"input":item["input"].as_str().ok_or("custom_input_required")?})
                } else {
                    serde_json::from_str(item["arguments"].as_str().ok_or("arguments_required")?)
                        .map_err(|_| "invalid_history_arguments")?
                };
                policy.validated_call(&name, &arguments)?;
                let mut markup = format!("<tool_call>\n<function={name}>\n");
                for (parameter, value) in arguments.as_object().ok_or("arguments_must_be_object")? {
                    alias(parameter, None).map_err(|_| "unsafe_parameter_name")?;
                    markup.push_str(&format!("<parameter={parameter}>\n"));
                    if let Some(text) = value.as_str() {
                        markup.push_str(text);
                    } else {
                        markup.push_str(&value.to_string());
                    }
                    markup.push_str("\n</parameter>\n");
                }
                markup.push_str("</function>\n</tool_call>");
                pending.push(Pending {
                    id: id.to_owned(),
                    custom,
                    markup,
                    output: None,
                });
            }
            "function_call_output" | "custom_tool_call_output" => {
                fields(item, &["type", "id", "status", "call_id", "output"])?;
                completed_item(item)?;
                let id = valid_id(&item["call_id"])?;
                let call = pending
                    .iter_mut()
                    .find(|call| call.id == id)
                    .ok_or("orphan_tool_result")?;
                if call.custom != (kind == "custom_tool_call_output") || call.output.is_some() {
                    return Err("tool_result_identity_or_duplicate");
                }
                call.output = Some(content(item.get("output").ok_or("output_required")?, true)?);
                if pending.iter().all(|call| call.output.is_some()) {
                    let call_text = pending
                        .iter()
                        .map(|call| call.markup.as_str())
                        .collect::<Vec<_>>()
                        .join("\n");
                    let output_text = pending
                        .iter()
                        .map(|call| {
                            format!(
                                "<tool_response>\n{}\n</tool_response>",
                                call.output.as_deref().unwrap_or_default()
                            )
                        })
                        .collect::<Vec<_>>()
                        .join("\n");
                    if let Some((Role::Assistant, text)) = owned.last_mut() {
                        text.truncate(text.trim_end().len());
                        if !text.is_empty() {
                            text.push_str("\n\n");
                        }
                        text.push_str(&call_text);
                    } else {
                        owned.push((Role::Assistant, call_text));
                    }
                    owned.push((Role::User, output_text));
                    pending.clear();
                }
            }
            _ => return Err("unsupported_input_item"),
        }
    }
    if !pending.is_empty() {
        return Err("unresolved_tool_history");
    }
    Ok(())
}

pub(super) fn completed_item(item: &Value) -> Result<(), &'static str> {
    if let Some(id) = item.get("id") {
        valid_id(id)?;
    }
    if item
        .get("status")
        .is_some_and(|status| status != "completed")
    {
        return Err("incomplete_history_item");
    }
    Ok(())
}
