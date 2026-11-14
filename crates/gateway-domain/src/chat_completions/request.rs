//! `Request::into_responses`: the checks of the supported Chat subset and the native request it becomes.

use super::{Call, Content, Function, Invalid, Message, Request, Tool, Value, content, invalid, json};

impl Request {
    pub fn into_responses(self) -> Result<(Value, bool, bool), Invalid> {
        self.check_limits()?;
        self.check_unsupported()?;
        self.check_stream_options()?;
        let include_usage = self
            .stream_options
            .is_some_and(|s| s.include_usage == Some(true));
        let input = input_items(self.messages)?;
        let tools = tool_values(self.tools)?;
        let choice = tool_choice(self.tool_choice)?;
        let format = response_format(self.response_format)?;
        let mut request = json!({"model":self.model,"input":input,"stream":self.stream,"store":false,
            "reasoning":{"effort":"none"},"tools":tools});
        let limit = self.max_completion_tokens.or(self.max_tokens);
        let optional = [
            ("max_output_tokens", limit.map(|v| json!(v))),
            ("temperature", self.temperature.map(|v| json!(v))),
            ("top_p", self.top_p.map(|v| json!(v))),
            (
                "parallel_tool_calls",
                self.parallel_tool_calls.map(|v| json!(v)),
            ),
            ("tool_choice", choice),
        ];
        set_present(&mut request, optional);
        if let Some(format) = format {
            request["text"] = json!({"format":format});
        }
        Ok((request, self.stream, include_usage))
    }

    fn check_limits(&self) -> Result<(), Invalid> {
        if self.n.is_some_and(|n| n != 1) {
            return Err(invalid("n", "only n=1 is supported"));
        }
        if self.max_tokens.is_some() && self.max_completion_tokens.is_some() {
            return Err(invalid(
                "max_completion_tokens",
                "specify only one output token limit",
            ));
        }
        if self
            .reasoning_effort
            .as_deref()
            .is_some_and(|e| e != "none")
        {
            return Err(invalid(
                "reasoning_effort",
                "this Chat subset supports only reasoning_effort=none",
            ));
        }
        Ok(())
    }

    fn check_unsupported(&self) -> Result<(), Invalid> {
        if self.store == Some(true) {
            return Err(invalid(
                "store",
                "stored Chat completions are not supported",
            ));
        }
        if self.stop.is_some() {
            return Err(invalid("stop", "custom stop sequences are not supported"));
        }
        if self.logprobs == Some(true) {
            return Err(invalid("logprobs", "log probabilities are not supported"));
        }
        Ok(())
    }

    fn check_stream_options(&self) -> Result<(), Invalid> {
        if !self.stream && self.stream_options.is_some() {
            return Err(invalid(
                "stream_options",
                "stream_options requires stream=true",
            ));
        }
        if self
            .stream_options
            .as_ref()
            .is_some_and(|s| s.include_obfuscation == Some(true))
        {
            return Err(invalid(
                "stream_options",
                "stream obfuscation is not supported",
            ));
        }
        Ok(())
    }
}

fn input_items(messages: Vec<Message>) -> Result<Vec<Value>, Invalid> {
    let mut input = Vec::new();
    for message in messages {
        if message.refusal.is_some() {
            return Err(invalid("messages", "refusal content is not supported"));
        }
        let text = content(message.content, &message.role)?;
        match message.role.as_str() {
            "system" | "developer" | "user" | "assistant" => push_turn(
                &mut input,
                message.role,
                message.tool_call_id,
                message.tool_calls,
                text,
            )?,
            "tool" => push_tool_result(&mut input, message.tool_call_id, message.tool_calls, text)?,
            _ => return Err(invalid("messages", "unsupported message role")),
        }
    }
    Ok(input)
}

/// A system, developer, user or assistant message: its text and the function calls of an assistant.
fn push_turn(
    input: &mut Vec<Value>,
    role: String,
    tool_call_id: Option<String>,
    tool_calls: Option<Vec<Call>>,
    text: Option<Content>,
) -> Result<(), Invalid> {
    if tool_call_id.is_some() || (role != "assistant" && tool_calls.is_some()) {
        return Err(invalid(
            "messages",
            "tool_calls belongs to assistant; tool_call_id belongs to tool",
        ));
    }
    let calls = tool_calls.unwrap_or_default();
    if text.is_none() && calls.is_empty() {
        return Err(invalid(
            "messages",
            "message needs text or assistant tool calls",
        ));
    }
    if let Some(text) = text {
        input.push(json!({"role":role,"content":text.into_value()}));
    }
    for call in calls {
        input.push(function_call_item(call)?);
    }
    Ok(())
}

fn function_call_item(call: Call) -> Result<Value, Invalid> {
    if call.kind != "function" {
        return Err(invalid(
            "messages",
            "only function tool calls are supported",
        ));
    }
    Ok(
        json!({"type":"function_call","call_id":call.id,"name":call.function.name,"arguments":call.function.arguments}),
    )
}

fn push_tool_result(
    input: &mut Vec<Value>,
    tool_call_id: Option<String>,
    tool_calls: Option<Vec<Call>>,
    text: Option<Content>,
) -> Result<(), Invalid> {
    if tool_calls.is_some() {
        return Err(invalid("messages", "tool result cannot declare tool calls"));
    }
    let call_id = tool_call_id.ok_or(invalid("messages", "tool result needs tool_call_id"))?;
    let output = text
        .and_then(Content::text)
        .ok_or(invalid("messages", "tool result needs text"))?;
    input.push(json!({"type":"function_call_output", "call_id":call_id, "output":output}));
    Ok(())
}

fn tool_values(tools: Vec<Tool>) -> Result<Vec<Value>, Invalid> {
    let mut values = Vec::new();
    for tool in tools {
        if tool.kind != "function" {
            return Err(invalid("tools", "only function tools are supported"));
        }
        values.push(function_tool(tool.function));
    }
    Ok(values)
}

fn function_tool(f: Function) -> Value {
    let parameters = f
        .parameters
        .unwrap_or(json!({"type":"object","properties":{}}));
    let mut value = json!({"type":"function","name":f.name,"parameters":parameters});
    if let Some(description) = f.description {
        value["description"] = json!(description);
    }
    if let Some(strict) = f.strict {
        value["strict"] = json!(strict);
    }
    value
}

fn tool_choice(choice: Option<Value>) -> Result<Option<Value>, Invalid> {
    match choice {
        Some(Value::Object(value)) => forced_function(&value).map(Some),
        choice => Ok(choice),
    }
}

fn forced_function(value: &serde_json::Map<String, Value>) -> Result<Value, Invalid> {
    if value.len() != 2 || value.get("type") != Some(&json!("function")) {
        return Err(invalid("tool_choice", "unsupported tool choice"));
    }
    let function = value
        .get("function")
        .and_then(Value::as_object)
        .ok_or(invalid("tool_choice", "forced function needs a name"))?;
    if function.len() != 1 {
        return Err(invalid("tool_choice", "forced function accepts only name"));
    }
    let name = function
        .get("name")
        .and_then(Value::as_str)
        .ok_or(invalid("tool_choice", "forced function needs a name"))?;
    Ok(json!({"type":"function","name":name}))
}

fn response_format(format: Option<Value>) -> Result<Option<Value>, Invalid> {
    match format {
        Some(Value::Object(format)) if format.get("type") == Some(&json!("json_schema")) => {
            json_schema_format(format).map(Some)
        }
        Some(value) => {
            if !value.as_object().is_some_and(|o| o.len() == 1)
                || !matches!(value["type"].as_str(), Some("text" | "json_object"))
            {
                return Err(invalid("response_format", "unsupported response format"));
            }
            Ok(Some(value))
        }
        None => Ok(None),
    }
}

fn json_schema_format(mut format: serde_json::Map<String, Value>) -> Result<Value, Invalid> {
    const NEEDS_SCHEMA: &str = "json_schema format requires a json_schema object";
    if format.len() != 2 {
        return Err(invalid("response_format", NEEDS_SCHEMA));
    }
    let mut schema = format
        .remove("json_schema")
        .and_then(|v| v.as_object().cloned())
        .ok_or(invalid("response_format", NEEDS_SCHEMA))?;
    if schema
        .keys()
        .any(|k| !matches!(k.as_str(), "name" | "schema" | "strict"))
    {
        return Err(invalid(
            "response_format",
            "supported json_schema fields are name, schema and strict",
        ));
    }
    schema.insert("type".into(), json!("json_schema"));
    Ok(Value::Object(schema))
}

/// Sets each field that is present.
fn set_present(request: &mut Value, fields: [(&'static str, Option<Value>); 5]) {
    for (key, value) in fields {
        if let Some(value) = value {
            request[key] = value;
        }
    }
}
