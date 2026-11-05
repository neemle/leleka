//! `ToolHub` over the MCP hub.

use serde_json::Value;

use crate::{
    mcp::{CallOutput, Cancel, Hub, McpError},
    ports::{BoxFuture, ToolHub},
};

impl ToolHub for Hub {
    fn status(&self) -> BoxFuture<'_, Value> {
        Box::pin(Hub::status(self))
    }

    fn template_tools<'a>(&'a self, exclude: &'a [String]) -> BoxFuture<'a, Vec<Value>> {
        Box::pin(Hub::template_tools(self, exclude))
    }

    fn call<'a>(
        &'a self,
        name: &'a str,
        arguments: Value,
        cancel: Option<Cancel>,
    ) -> BoxFuture<'a, Result<CallOutput, McpError>> {
        Box::pin(Hub::call(self, name, arguments, cancel))
    }

    fn close(&self) -> BoxFuture<'_, ()> {
        Box::pin(Hub::close(self))
    }
}
