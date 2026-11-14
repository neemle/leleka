//! One MCP server of the hub: chooses the stdio or the HTTP transport from its entry, starts it with the
//! `initialize` handshake and the paged tool listing, retries a failed start at most every 10 s, runs calls on the
//! ready transport, and records the failure that explains a server left out.

use super::{
    AnyClock, Arc, AsyncMutex, Cancel, Clock, Duration, Http, Map, McpError, PROTOCOL, Server, Settings, StartResult,
    State, Status, StdioTransport, Transport, Value, failed, json,
};

impl Server {
    pub(super) fn new(name: String, config: Map<String, Value>, settings: Settings, clock: AnyClock) -> Self {
        let kind = if config
            .get("url")
            .is_some_and(|u| u.as_str().is_some_and(|s| !s.is_empty()))
        {
            "http"
        } else {
            "stdio"
        };
        Self {
            name,
            config,
            kind,
            settings,
            state: AsyncMutex::new(State {
                status: Status::Idle,
                error: None,
                tools: Vec::new(),
                info: Map::new(),
                transport: None,
                last_start: None,
            }),
            clock,
        }
    }

    pub async fn start(&self) -> bool {
        let mut state = self.state.lock().await;
        self.start_locked(&mut state).await
    }

    pub(super) async fn start_locked(&self, state: &mut State) -> bool {
        if let Some(old) = state.transport.take() {
            old.close().await;
        }
        state.status = Status::Starting;
        state.error = None;
        state.last_start = Some(self.clock.now());
        match self.connect().await {
            Ok((transport, tools, info)) => {
                self.log_started(&tools);
                state.tools = tools;
                state.info = info;
                state.transport = Some(transport);
                state.status = Status::Ready;
                true
            }
            Err((error, transport)) => {
                self.record_failure(state, error, transport).await;
                false
            }
        }
    }

    async fn record_failure(
        &self,
        state: &mut State,
        error: McpError,
        transport: Option<Arc<Transport>>,
    ) {
        state.status = Status::Failed;
        state.error = Some(error.to_string());
        state.tools = Vec::new();
        if let Some(transport) = transport {
            transport.close().await;
        }
        crate::elog!(
            "MCP server {:?} did not start: {error}. Its tools are left out; the chat works without them.",
            self.name
        );
    }

    /// Open the transport, say hello and list the tools.
    async fn connect(&self) -> StartResult {
        let timeout = Duration::from_secs_f64(self.settings.start_timeout_s);
        let transport = if self.kind == "http" {
            Ok(Transport::Http(Http::new(&self.config)))
        } else {
            StdioTransport::spawn(&self.name, &self.config)
                .await
                .map(Transport::Stdio)
        };
        let transport = Arc::new(transport.map_err(|e| (e, None))?);
        match handshake(&transport, timeout).await {
            Ok((tools, info)) => Ok((transport, tools, info)),
            Err(error) => Err((error, Some(transport))),
        }
    }

    fn log_started(&self, tools: &[Value]) {
        let names = tools
            .iter()
            .take(8)
            .filter_map(|t| t["name"].as_str())
            .collect::<Vec<_>>()
            .join(", ")
            + if tools.len() > 8 { ", ..." } else { "" };
        crate::elog!(
            "MCP server {:?}: {} tool{}{}",
            self.name,
            tools.len(),
            if tools.len() == 1 { "" } else { "s" },
            if tools.is_empty() {
                String::new()
            } else {
                format!(" ({names})")
            }
        );
    }

    /// The transport of the running server; one that stopped since its last call (a crash, an expired session) is
    /// started again, and one that failed to start is retried at most every 10 s.
    async fn running_transport(&self) -> Result<Arc<Transport>, McpError> {
        let mut state = self.state.lock().await;
        if state.transport.as_ref().is_none_or(|t| !t.alive()) {
            if state.status == Status::Failed
                && state
                    .last_start
                    .is_some_and(|at| self.clock.since(at) < Duration::from_secs(10))
            {
                return Err(failed(format!(
                    "the server is not running ({})",
                    state.error.clone().unwrap_or_else(|| "it stopped".into())
                )));
            }
            crate::elog!("MCP server {:?} had stopped; starting it again", self.name);
            if !self.start_locked(&mut state).await {
                return Err(failed(format!(
                    "the server could not be started again: {}",
                    state.error.clone().unwrap_or_default()
                )));
            }
        }
        Ok(state.transport.clone().expect("started"))
    }

    pub async fn call(
        &self,
        tool: &str,
        arguments: Value,
        timeout: Duration,
        cancel: Option<Cancel>,
    ) -> Result<Value, McpError> {
        let transport = self.running_transport().await?;
        let result = transport
            .request(
                "tools/call",
                json!({"name": tool, "arguments": arguments}),
                timeout,
                cancel,
            )
            .await;
        if let Err(error) = &result
            && !transport.alive()
        {
            let mut state = self.state.lock().await;
            state.status = Status::Stopped;
            state.error = Some(error.to_string());
        }
        result
    }

    pub async fn close(&self) {
        let mut state = self.state.lock().await;
        if let Some(transport) = state.transport.take() {
            transport.close().await;
        }
        if matches!(state.status, Status::Ready | Status::Starting) {
            state.status = Status::Stopped;
        }
    }
}

/// `initialize`, `notifications/initialized` and `tools/list` on a fresh transport.
async fn handshake(
    transport: &Transport,
    timeout: Duration,
) -> Result<(Vec<Value>, Map<String, Value>), McpError> {
    let info = initialize(transport, timeout).await?;
    let tools = list_tools(transport, timeout).await?;
    Ok((tools, info))
}

/// The `initialize` exchange; the server's name, title, version and the protocol it agreed to.
async fn initialize(
    transport: &Transport,
    timeout: Duration,
) -> Result<Map<String, Value>, McpError> {
    let init = transport
        .request(
            "initialize",
            json!({"protocolVersion": PROTOCOL, "capabilities": {},
                   "clientInfo": {"name": "strata", "title": "Strata", "version": "1"}}),
            timeout,
            None,
        )
        .await?;
    let protocol = init
        .get("protocolVersion")
        .and_then(Value::as_str)
        .filter(|p| !p.is_empty())
        .unwrap_or(PROTOCOL)
        .to_owned();
    if let Transport::Http(http) = transport {
        *http.protocol.lock().expect("mcp http") = Some(protocol.clone());
    }
    let mut info = server_info(&init);
    info.insert("protocol".into(), json!(protocol));
    transport.notify("notifications/initialized").await?;
    Ok(info)
}

/// The `serverInfo` of the `initialize` answer, reduced to name, title and version.
fn server_info(init: &Value) -> Map<String, Value> {
    init.get("serverInfo")
        .and_then(Value::as_object)
        .map(|o| {
            o.iter()
                .filter(|(k, _)| matches!(k.as_str(), "name" | "title" | "version"))
                .map(|(k, v)| (k.clone(), v.clone()))
                .collect()
        })
        .unwrap_or_default()
}

/// The named tools of one `tools/list` page.
fn page_tools(page: &Value) -> impl Iterator<Item = Value> + '_ {
    page.get("tools")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .filter(|t| {
            t.get("name")
                .and_then(Value::as_str)
                .is_some_and(|n| !n.is_empty())
        })
        .cloned()
}

/// Every tool the server lists, page by page.
async fn list_tools(transport: &Transport, timeout: Duration) -> Result<Vec<Value>, McpError> {
    let mut tools: Vec<Value> = Vec::new();
    let mut cursor: Option<String> = None;
    for _ in 0..100 {
        // pages; a server that never stops paging is cut off
        let params = cursor
            .as_ref()
            .map_or_else(|| json!({}), |c| json!({"cursor": c}));
        let page = match transport.request("tools/list", params, timeout, None).await {
            Ok(page) => page,
            // a server without tools (prompts/resources only)
            Err(e) if e.to_string().contains("code -32601") && tools.is_empty() => break,
            Err(e) => return Err(e),
        };
        tools.extend(page_tools(&page));
        cursor = page
            .get("nextCursor")
            .and_then(Value::as_str)
            .filter(|c| !c.is_empty())
            .map(str::to_owned);
        if cursor.is_none() {
            break;
        }
    }
    Ok(tools)
}
