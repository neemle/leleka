//! MCP (Model Context Protocol) hub: tools from MCP servers, namespaced `<server>__<tool>`, called
//! on behalf of an agent. Port of `engine/strata/serve/mcp.py`.
//!
//! The operator lists servers in the run config (`mcp_servers`, or Claude Desktop's `mcpServers`
//! block as is, or a separate `mcp_config_file`): a program Strata starts (`command`, `args`,
//! `env`, `cwd`; newline-delimited JSON-RPC 2.0 on its stdin/stdout) or an address (`url`,
//! `headers`; Streamable HTTP, answered as JSON or as an event stream). No MCP SDK is needed.
//!
//! A server that does not start is left out with one log line; one that stops later is started
//! again by its next call (a failed start is retried at most every 10 s). Results reach the model
//! as text capped at `max_result_chars`; a failed call becomes a result starting with `error:` so
//! the model can react.
//!
//! Scope in this server: the hub, its configuration, tool listing and `GET /mcp` status. The
//! Original's chat loop that runs these tools *server-side* inside one chat completion
//! (`run_with_mcp`, `strata_mcp: true`) serves its bundled web page; Responses, Chat Completions and
//! Messages here return tool calls to the client, which executes them (the contract validated in
//! `docs/api-contract.md`), so the loop is deliberately not connected and no endpoint executes MCP
//! tools on a client's behalf.

use std::{
    collections::{BTreeMap, HashMap, VecDeque},
    process::Stdio,
    sync::{
        Arc, Mutex,
        atomic::{AtomicU64, Ordering},
    },
    time::{Duration, Instant},
};

use leleka_obs::time::{AnyClock, Clock};
use serde_json::{Map, Value, json};
use tokio::{
    io::{AsyncBufReadExt, AsyncWriteExt, BufReader},
    process::{Child, ChildStdin, Command},
    sync::{Mutex as AsyncMutex, oneshot, watch},
};

pub const PROTOCOL: &str = "2025-06-18";

/// `DEFAULTS` of the Original: the knobs of the optional `mcp` config block.
#[derive(Clone, Debug, PartialEq)]
pub struct Settings {
    pub timeout_s: f64,
    pub max_result_chars: usize,
    pub max_rounds: usize,
    pub start_timeout_s: f64,
}

#[derive(Clone, Debug, PartialEq)]
pub enum McpError {
    /// A server answered with an error, stopped, or could not be reached.
    Failed(String),
    Timeout(String),
    /// The chat was stopped while the call ran.
    Cancelled,
}

pub type Cancel = watch::Receiver<bool>;

type Slot = oneshot::Sender<Result<Value, McpError>>;

// ------------------------------------------------------------------------------------------------ stdio

struct StdioTransport {
    name: String,
    stdin: Arc<AsyncMutex<Option<ChildStdin>>>,
    child: AsyncMutex<Option<Child>>,
    pid: Option<u32>,
    pending: Arc<Mutex<HashMap<u64, Slot>>>,
    next_id: AtomicU64,
    stderr: Arc<Mutex<VecDeque<String>>>,
    ended: Arc<std::sync::atomic::AtomicBool>,
}

// ------------------------------------------------------------------------------------------------ http

struct Http {
    url: String,
    headers: Vec<(String, String)>,
    client: reqwest::Client,
    session: Mutex<Option<String>>,
    protocol: Mutex<Option<String>>,
    next_id: AtomicU64,
    broken: Mutex<Option<McpError>>,
}

// ------------------------------------------------------------------------------------------------ one server

type StartResult =
    Result<(Arc<Transport>, Vec<Value>, Map<String, Value>), (McpError, Option<Arc<Transport>>)>;

enum Transport {
    Stdio(StdioTransport),
    Http(Http),
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Status {
    Idle,
    Starting,
    Ready,
    Failed,
    Stopped,
}

struct State {
    status: Status,
    error: Option<String>,
    tools: Vec<Value>,
    info: Map<String, Value>,
    transport: Option<Arc<Transport>>,
    last_start: Option<Instant>,
}

pub struct Server {
    pub name: String,
    config: Map<String, Value>,
    kind: &'static str,
    settings: Settings,
    state: AsyncMutex<State>,
    clock: AnyClock,
}

/// One tool call's outcome (`McpHub.call`).
#[derive(Clone, Debug, PartialEq)]
pub struct CallOutput {
    pub ok: bool,
    /// What the model reads, capped.
    pub text: String,
    /// The full length in characters.
    pub chars: usize,
    pub truncated: bool,
    pub ms: u64,
    pub server: Option<String>,
    pub tool: String,
}

pub struct Hub {
    pub servers: Vec<Arc<Server>>,
    settings: Settings,
    /// The clock of the tool-call timings and of the server start stamps; tests move it by hand.
    clock: AnyClock,
}

#[cfg(test)]
mod tests;

mod mcp_settings_errors;
#[allow(unused_imports)]
pub use mcp_settings_errors::*;
mod stdio_transport;
#[allow(unused_imports)]
pub use stdio_transport::*;
mod stdio_message_routing;
#[allow(unused_imports)]
pub use stdio_message_routing::*;
mod http_transport;
#[allow(unused_imports)]
pub use http_transport::*;
mod transport;
#[allow(unused_imports)]
pub use transport::*;
mod server;
#[allow(unused_imports)]
pub use server::*;
mod tool_result_text;
#[allow(unused_imports)]
pub use tool_result_text::*;
mod hub;
#[allow(unused_imports)]
pub use hub::*;
mod parse_config;
#[allow(unused_imports)]
pub use parse_config::*;
