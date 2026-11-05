use std::sync::Mutex;

use serde_json::{Value, json};

use crate::{
    mcp::{CallOutput, Cancel, McpError},
    ports::{BoxFuture, ToolHub},
};

/// A hub with a fixed tool list whose calls echo their arguments.
pub struct FakeToolHub {
    tools: Vec<String>,
    calls: Mutex<Vec<(String, Value)>>,
}

impl FakeToolHub {
    pub fn new(tools: &[&str]) -> Self {
        Self {
            tools: tools.iter().map(|name| (*name).to_owned()).collect(),
            calls: Mutex::new(Vec::new()),
        }
    }

    pub fn calls(&self) -> Vec<(String, Value)> {
        self.calls.lock().unwrap().clone()
    }
}

impl ToolHub for FakeToolHub {
    fn status(&self) -> BoxFuture<'_, Value> {
        Box::pin(async move {
            let tools: Vec<Value> = self
                .tools
                .iter()
                .map(|name| json!({"name": name}))
                .collect();
            let server = json!({"name": "fake", "status": "ready", "tools": tools});
            json!({"servers": [server], "tools": self.tools.len()})
        })
    }

    fn template_tools<'a>(&'a self, exclude: &'a [String]) -> BoxFuture<'a, Vec<Value>> {
        Box::pin(async move {
            let kept = self.tools.iter().filter(|name| !exclude.contains(name));
            kept.map(|name| json!({"name": name, "description": "", "parameters": {}}))
                .collect()
        })
    }

    fn call<'a>(
        &'a self,
        name: &'a str,
        arguments: Value,
        _cancel: Option<Cancel>,
    ) -> BoxFuture<'a, Result<CallOutput, McpError>> {
        Box::pin(async move {
            let known = self.tools.iter().any(|tool| tool == name);
            let text = if known {
                arguments.to_string()
            } else {
                format!("error: there is no tool named {name:?}")
            };
            self.calls
                .lock()
                .unwrap()
                .push((name.to_owned(), arguments));
            Ok(CallOutput {
                ok: known,
                chars: text.chars().count(),
                text,
                truncated: false,
                ms: 0,
                server: known.then(|| "fake".to_owned()),
                tool: name.to_owned(),
            })
        })
    }

    fn close(&self) -> BoxFuture<'_, ()> {
        Box::pin(async {})
    }
}
