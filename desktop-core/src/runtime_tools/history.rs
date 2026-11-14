//! Replay of the conversation history in a request: messages, earlier tool calls and their outputs are checked and
//! turned into prompt messages, each call is written as tool-call markup, and an output with no matching call, or a
//! call with no output, is refused.

use super::{HashSet, ITEM_LIMIT, Pending, Role, ToolPolicy, Value, alias, content, fields, json, valid_id};

const CUSTOM_CALL_FIELDS: [&str; 7] = [
    "type",
    "id",
    "status",
    "call_id",
    "name",
    "namespace",
    "input",
];
const FUNCTION_CALL_FIELDS: [&str; 7] = [
    "type",
    "id",
    "status",
    "call_id",
    "name",
    "namespace",
    "arguments",
];

/// The replay of an input item list: the messages it owns and the tool calls still waiting for results.
struct Replay<'a> {
    policy: &'a ToolPolicy,
    owned: &'a mut Vec<(Role, String)>,
    pending: Vec<Pending>,
    seen: HashSet<String>,
    item_ids: HashSet<String>,
}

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
    let mut replay = Replay {
        policy,
        owned,
        pending: Vec::new(),
        seen: HashSet::new(),
        item_ids: HashSet::new(),
    };
    for item in items {
        replay.item(item)?;
    }
    if !replay.pending.is_empty() {
        return Err("unresolved_tool_history");
    }
    Ok(())
}

impl Replay<'_> {
    fn item(&mut self, item: &Value) -> Result<(), &'static str> {
        if let Some(id) = item.get("id")
            && !self.item_ids.insert(valid_id(id)?.to_owned())
        {
            return Err("duplicate_item_id");
        }
        let kind = item
            .get("type")
            .map(|v| v.as_str().ok_or("invalid_item_type"))
            .transpose()?
            .unwrap_or("message");
        match kind {
            "message" => self.message(item),
            "function_call" | "custom_tool_call" => self.call(item, kind == "custom_tool_call"),
            "function_call_output" | "custom_tool_call_output" => {
                self.output(item, kind == "custom_tool_call_output")
            }
            _ => Err("unsupported_input_item"),
        }
    }

    fn message(&mut self, item: &Value) -> Result<(), &'static str> {
        fields(item, &["type", "id", "status", "role", "content"])?;
        completed_item(item)?;
        if !self.pending.is_empty() {
            return Err("unresolved_tool_history");
        }
        let role = match item["role"].as_str() {
            Some("system") => Role::System,
            Some("developer") => Role::Developer,
            Some("user") => Role::User,
            Some("assistant") => Role::Assistant,
            _ => return Err("invalid_role"),
        };
        let text = content(item.get("content").ok_or("content_required")?, false)?;
        self.owned.push((role, text));
        Ok(())
    }

    fn call(&mut self, item: &Value, custom: bool) -> Result<(), &'static str> {
        fields(item, call_fields(custom))?;
        completed_item(item)?;
        if self.pending.iter().any(|call| call.output.is_some()) {
            return Err("call_after_tool_result");
        }
        let id = valid_id(&item["call_id"])?;
        if !self.seen.insert(id.to_owned()) {
            return Err("duplicate_call_id");
        }
        let name = self.policy.identity(item, custom)?;
        let arguments = call_arguments(item, custom)?;
        self.policy.validated_call(&name, &arguments)?;
        let markup = call_markup(&name, &arguments)?;
        self.pending.push(Pending {
            id: id.to_owned(),
            custom,
            markup,
            output: None,
        });
        Ok(())
    }

    fn output(&mut self, item: &Value, custom: bool) -> Result<(), &'static str> {
        fields(item, &["type", "id", "status", "call_id", "output"])?;
        completed_item(item)?;
        let id = valid_id(&item["call_id"])?;
        let call = self
            .pending
            .iter_mut()
            .find(|call| call.id == id)
            .ok_or("orphan_tool_result")?;
        if call.custom != custom || call.output.is_some() {
            return Err("tool_result_identity_or_duplicate");
        }
        call.output = Some(content(item.get("output").ok_or("output_required")?, true)?);
        if self.pending.iter().all(|call| call.output.is_some()) {
            self.flush_exchange();
        }
        Ok(())
    }

    /// Every pending call has its result: the calls join the assistant text, the results become a user turn.
    fn flush_exchange(&mut self) {
        let call_text = self
            .pending
            .iter()
            .map(|call| call.markup.as_str())
            .collect::<Vec<_>>()
            .join("\n");
        let output_text = self
            .pending
            .iter()
            .map(|call| {
                format!(
                    "<tool_response>\n{}\n</tool_response>",
                    call.output.as_deref().unwrap_or_default()
                )
            })
            .collect::<Vec<_>>()
            .join("\n");
        if let Some((Role::Assistant, text)) = self.owned.last_mut() {
            text.truncate(text.trim_end().len());
            if !text.is_empty() {
                text.push_str("\n\n");
            }
            text.push_str(&call_text);
        } else {
            self.owned.push((Role::Assistant, call_text));
        }
        self.owned.push((Role::User, output_text));
        self.pending.clear();
    }
}

fn call_fields(custom: bool) -> &'static [&'static str] {
    if custom {
        &CUSTOM_CALL_FIELDS
    } else {
        &FUNCTION_CALL_FIELDS
    }
}

fn call_arguments(item: &Value, custom: bool) -> Result<Value, &'static str> {
    if custom {
        Ok(json!({"input":item["input"].as_str().ok_or("custom_input_required")?}))
    } else {
        serde_json::from_str(item["arguments"].as_str().ok_or("arguments_required")?)
            .map_err(|_| "invalid_history_arguments")
    }
}

/// The tool-call markup of one history call: one parameter block per argument.
fn call_markup(name: &str, arguments: &Value) -> Result<String, &'static str> {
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
    Ok(markup)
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
