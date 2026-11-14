//! The hub that owns the configured MCP servers: starts them together, maps the tool names the model sees to their
//! server and own tool name, lists the tools in the chat-template form, runs a tool call with the result cap and the
//! `error:` convention, reports the `GET /mcp` status, and closes the servers.

use super::{
    AnyClock, Arc, BTreeMap, CallOutput, Cancel, Clock, Duration, Hub, Map, McpError, Server, Settings, Status, Value,
    clean, group_thousands, json, result_text,
};

impl Hub {
    pub fn new(servers: BTreeMap<String, Map<String, Value>>, settings: Settings) -> Self {
        Self::with_clock(servers, settings, AnyClock::default())
    }

    /// A hub whose timings come from `clock` (the unit tests pass a manual one).
    pub fn with_clock(servers: BTreeMap<String, Map<String, Value>>, settings: Settings, clock: AnyClock) -> Self {
        Self {
            servers: servers
                .into_iter()
                .map(|(name, config)| Arc::new(Server::new(name, config, settings.clone(), clock.clone())))
                .collect(),
            settings,
            clock,
        }
    }

    /// Start every server concurrently and wait for all of them (npx may download a package first;
    /// callers that must not wait spawn this).
    pub async fn start(&self) {
        let mut tasks = tokio::task::JoinSet::new();
        for server in &self.servers {
            let server = server.clone();
            tasks.spawn(async move { server.start().await });
        }
        while tasks.join_next().await.is_some() {}
    }

    /// tool name the model sees -> (server, the tool's own name). A server that stopped after it
    /// was ready keeps its tools here: a call starts it again.
    pub async fn routes(&self) -> Vec<(String, Arc<Server>, String)> {
        let mut out: Vec<(String, Arc<Server>, String)> = Vec::new();
        for server in &self.servers {
            let state = server.state.lock().await;
            if !matches!(state.status, Status::Ready | Status::Stopped) {
                continue;
            }
            for tool in &state.tools {
                let own = tool["name"].as_str().unwrap_or_default().to_owned();
                let mut name: String = format!("{}__{}", clean(&server.name), clean(&own))
                    .chars()
                    .take(64)
                    .collect();
                let mut n = 2;
                while out.iter().any(|(existing, _, _)| *existing == name) {
                    // two names that differ only in cleaned characters
                    name = format!("{}_{n}", name.chars().take(60).collect::<String>());
                    n += 1;
                }
                out.push((name, server.clone(), own));
            }
        }
        out
    }

    /// The tools in the chat template's form (`{name, description, parameters}`); `exclude`: names
    /// the request brought itself (those win).
    pub async fn template_tools(&self, exclude: &[String]) -> Vec<Value> {
        let mut out = Vec::new();
        for (name, server, own) in self.routes().await {
            if exclude.contains(&name) {
                continue;
            }
            let state = server.state.lock().await;
            let Some(tool) = state.tools.iter().find(|t| t["name"] == own.as_str()) else {
                continue;
            };
            let schema = tool
                .get("inputSchema")
                .filter(|s| s.as_object().is_some_and(|o| !o.is_empty()))
                .cloned()
                .unwrap_or_else(|| json!({"type": "object", "properties": {}}));
            let description = [tool.get("description"), tool.get("title")]
                .into_iter()
                .flatten()
                .filter_map(Value::as_str)
                .find(|s| !s.is_empty())
                .unwrap_or("");
            out.push(json!({"name": name, "description": description, "parameters": schema}));
        }
        out
    }

    /// Run one tool. Errors become text starting with `error:`; only a stop (`cancel`) is an `Err`.
    pub async fn call(
        &self,
        name: &str,
        arguments: Value,
        cancel: Option<Cancel>,
    ) -> Result<CallOutput, McpError> {
        let started = self.clock.now();
        let route = self.routes().await.into_iter().find(|(n, _, _)| n == name);
        let (server, tool) = match &route {
            Some((_, server, tool)) => (Some(server.clone()), tool.clone()),
            None => (None, name.to_owned()),
        };
        let (text, ok) = match &server {
            None => (format!("error: there is no tool named {name:?}"), false),
            Some(server) => self.run_tool(server, &tool, arguments, cancel).await?,
        };
        let (text, full, truncated) = self.cap_text(text);
        Ok(CallOutput {
            ok,
            text,
            chars: full,
            truncated,
            ms: u64::try_from(self.clock.since(started).as_millis()).unwrap_or(u64::MAX),
            server: server.as_ref().map(|s| s.name.clone()),
            tool,
        })
    }

    /// Call `tool` on `server`: the text of the result and whether it succeeded.
    async fn run_tool(
        &self,
        server: &Server,
        tool: &str,
        arguments: Value,
        cancel: Option<Cancel>,
    ) -> Result<(String, bool), McpError> {
        let arguments = if arguments.is_object() {
            arguments
        } else {
            json!({})
        };
        let timeout = Duration::from_secs_f64(self.settings.timeout_s);
        match server.call(tool, arguments, timeout, cancel).await {
            Ok(result) => Ok(tool_outcome(&result)),
            Err(McpError::Cancelled) => Err(McpError::Cancelled),
            Err(error) => Ok((format!("error: {error}"), false)),
        }
    }

    /// The text cut to `max_result_chars`, the length before the cut, and whether it was cut.
    fn cap_text(&self, mut text: String) -> (String, usize, bool) {
        let cap = self.settings.max_result_chars;
        let full = text.chars().count();
        let truncated = cap > 0 && full > cap;
        if truncated {
            text = text.chars().take(cap).collect::<String>()
                + &format!(
                    "\n\n[... truncated: the tool returned {} characters; only the first {} are shown]",
                    group_thousands(full),
                    group_thousands(cap)
                );
        }
        (text, full, truncated)
    }

    /// `GET /mcp`: every server, its state and its tools.
    pub async fn status(&self) -> Value {
        let routes = self.routes().await;
        let mut servers = Vec::new();
        for server in &self.servers {
            let state = server.state.lock().await;
            let tools: Vec<Value> = state
                .tools
                .iter()
                .map(|tool| {
                    let own = tool["name"].as_str().unwrap_or_default();
                    let seen = routes
                        .iter()
                        .find(|(_, s, t)| Arc::ptr_eq(s, server) && t == own)
                        .map_or(own, |(n, _, _)| n.as_str());
                    json!({"name": seen, "tool": own,
                           "description": tool.get("description").and_then(Value::as_str).unwrap_or("")
                               .chars().take(300).collect::<String>()})
                })
                .collect();
            servers.push(json!({"name": server.name, "transport": server.kind,
                "status": state.status.as_str(), "error": state.error, "info": state.info,
                "tools": tools}));
        }
        json!({"servers": servers, "tools": routes.len(),
               "settings": {"timeout_s": self.settings.timeout_s,
                            "max_result_chars": self.settings.max_result_chars,
                            "max_rounds": self.settings.max_rounds}})
    }

    pub async fn close(&self) {
        for server in &self.servers {
            server.close().await;
        }
    }
}

// ------------------------------------------------------------------------------------------------ config

/// Python truthiness of a JSON value (`None`, `""`, `0`, `False`, `[]`, `{}`).
pub(super) fn falsy(value: &Value) -> bool {
    match value {
        Value::Null => true,
        Value::Bool(b) => !b,
        Value::Number(n) => n.as_f64() == Some(0.0),
        Value::String(s) => s.is_empty(),
        Value::Array(a) => a.is_empty(),
        Value::Object(o) => o.is_empty(),
    }
}

/// The text of a tool result; one flagged `isError` becomes text starting with `error:`.
fn tool_outcome(result: &Value) -> (String, bool) {
    let text = result_text(result);
    if !result.get("isError").is_some_and(|v| v == &json!(true)) {
        return (text, true);
    }
    let detail = if text.is_empty() {
        "the tool reported an error".to_owned()
    } else {
        text
    };
    (format!("error: {detail}"), false)
}
