//! The MCP servers the operator configured, as the gateway uses them: status, tool list, one tool call.

use serde_json::Value;

use super::BoxFuture;
use crate::mcp::{CallOutput, Cancel, McpError};

/// What `AppState` holds.
pub type SharedToolHub = std::sync::Arc<dyn ToolHub>;

pub trait ToolHub: Send + Sync {
    /// `GET /mcp`: every server, its state and its tools.
    fn status(&self) -> BoxFuture<'_, Value>;

    /// The tools in the chat template's form; `exclude` names the tools the request brought itself.
    fn template_tools<'a>(&'a self, exclude: &'a [String]) -> BoxFuture<'a, Vec<Value>>;

    /// Run one tool. Tool errors are text in the output; only a stop (`cancel`) is an `Err`.
    fn call<'a>(
        &'a self,
        name: &'a str,
        arguments: Value,
        cancel: Option<Cancel>,
    ) -> BoxFuture<'a, Result<CallOutput, McpError>>;

    /// Stop every server.
    fn close(&self) -> BoxFuture<'_, ()>;
}
