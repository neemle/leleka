//! Moved out of the parent module by STRA-338: impl Request, fn usage, fn call, fn finish, fn identity.

#[allow(unused_imports)]
use super::*;

impl Request {
    pub(super) fn into_responses(self) -> Result<(Value, bool, bool), Invalid> {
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
        let include_usage = self
            .stream_options
            .is_some_and(|s| s.include_usage == Some(true));
        let mut input = Vec::new();
        for message in self.messages {
            if message.refusal.is_some() {
                return Err(invalid("messages", "refusal content is not supported"));
            }
            let text = content(message.content, &message.role)?;
            match message.role.as_str() {
                "system" | "developer" | "user" | "assistant" => {
                    if message.tool_call_id.is_some()
                        || (message.role != "assistant" && message.tool_calls.is_some())
                    {
                        return Err(invalid(
                            "messages",
                            "tool_calls belongs to assistant; tool_call_id belongs to tool",
                        ));
                    }
                    let calls = message.tool_calls.unwrap_or_default();
                    if text.is_none() && calls.is_empty() {
                        return Err(invalid(
                            "messages",
                            "message needs text or assistant tool calls",
                        ));
                    }
                    if let Some(text) = text {
                        input.push(json!({"role":message.role,"content":text.into_value()}));
                    }
                    for call in calls {
                        if call.kind != "function" {
                            return Err(invalid(
                                "messages",
                                "only function tool calls are supported",
                            ));
                        }
                        input.push(json!({"type":"function_call","call_id":call.id,"name":call.function.name,"arguments":call.function.arguments}));
                    }
                }
                "tool" => {
                    if message.tool_calls.is_some() {
                        return Err(invalid("messages", "tool result cannot declare tool calls"));
                    }
                    input.push(json!({"type":"function_call_output", "call_id":message.tool_call_id.ok_or(invalid("messages", "tool result needs tool_call_id"))?, "output":text.and_then(Content::text).ok_or(invalid("messages", "tool result needs text"))?}));
                }
                _ => return Err(invalid("messages", "unsupported message role")),
            }
        }
        let mut tools = Vec::new();
        for tool in self.tools {
            if tool.kind != "function" {
                return Err(invalid("tools", "only function tools are supported"));
            }
            let f = tool.function;
            let mut value = json!({"type":"function","name":f.name,"parameters":f.parameters.unwrap_or(json!({"type":"object","properties":{}}))});
            if let Some(description) = f.description {
                value["description"] = json!(description);
            }
            if let Some(strict) = f.strict {
                value["strict"] = json!(strict);
            }
            tools.push(value);
        }
        let choice = match self.tool_choice {
            Some(Value::Object(value)) => {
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
                Some(
                    json!({"type":"function","name":function.get("name").and_then(Value::as_str).ok_or(invalid("tool_choice", "forced function needs a name"))?}),
                )
            }
            choice => choice,
        };
        let format = match self.response_format {
            Some(Value::Object(mut format))
                if format.get("type") == Some(&json!("json_schema")) =>
            {
                if format.len() != 2 {
                    return Err(invalid(
                        "response_format",
                        "json_schema format requires a json_schema object",
                    ));
                }
                let mut schema = format
                    .remove("json_schema")
                    .and_then(|v| v.as_object().cloned())
                    .ok_or(invalid(
                        "response_format",
                        "json_schema format requires a json_schema object",
                    ))?;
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
                Some(Value::Object(schema))
            }
            Some(value) => {
                if !value.as_object().is_some_and(|o| o.len() == 1)
                    || !matches!(value["type"].as_str(), Some("text" | "json_object"))
                {
                    return Err(invalid("response_format", "unsupported response format"));
                }
                Some(value)
            }
            None => None,
        };
        let mut request = json!({"model":self.model,"input":input,"stream":self.stream,"store":false,
            "reasoning":{"effort":"none"},"tools":tools});
        for (key, value) in [
            (
                "max_output_tokens",
                self.max_completion_tokens
                    .or(self.max_tokens)
                    .map(|v| json!(v)),
            ),
            ("temperature", self.temperature.map(|v| json!(v))),
            ("top_p", self.top_p.map(|v| json!(v))),
            (
                "parallel_tool_calls",
                self.parallel_tool_calls.map(|v| json!(v)),
            ),
            ("tool_choice", choice),
        ] {
            if let Some(value) = value {
                request[key] = value;
            }
        }
        if let Some(format) = format {
            request["text"] = json!({"format":format});
        }
        Ok((request, self.stream, include_usage))
    }
}

pub(super) fn usage(response: &Value) -> Value {
    let u = &response["usage"];
    json!({"prompt_tokens":u["input_tokens"],"completion_tokens":u["output_tokens"],"total_tokens":u["total_tokens"],
        "prompt_tokens_details":{"cached_tokens":u["input_tokens_details"]["cached_tokens"]},
        "completion_tokens_details":{"reasoning_tokens":u["output_tokens_details"]["reasoning_tokens"]}})
}
pub(super) fn call(item: &Value) -> Value {
    json!({"id":item["call_id"],"type":"function","function":{"name":item["name"],"arguments":item["arguments"]}})
}
pub(super) fn finish(response: &Value) -> &'static str {
    if response["status"] == "incomplete" {
        "length"
    } else if response["output"]
        .as_array()
        .is_some_and(|items| items.iter().any(|i| i["type"] == "function_call"))
    {
        "tool_calls"
    } else {
        "stop"
    }
}
pub(super) fn identity(response: &Value, object: &str) -> Value {
    json!({"id":format!("chatcmpl-{}",response["id"].as_str().unwrap_or("unknown")),"object":object,
        "created":response["created_at"],"model":response["model"]})
}
