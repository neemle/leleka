//! Portable desktop contracts. Inventory is not an inference capability claim.
pub mod gateway;
pub mod hardware;
pub mod managed_worker;
pub mod node;
pub mod node_connection;
pub mod node_proxy;
pub mod planner;
pub mod pool;
pub mod remote;
pub mod runtime_client;
pub mod runtime_gateway;
pub mod runtime_rpc;
mod runtime_sampling;
pub mod runtime_tool_response;
pub mod runtime_tools;
// Reuse the verified pure Rust template; no control-plane crate/C bridge link.
#[path = "../../control-plane/src/prompt.rs"]
#[allow(dead_code)]
// Native text and experimental daemon tools use Effort::None.
mod runtime_prompt;
#[path = "../../control-plane/src/response_tools.rs"]
#[allow(dead_code)]
mod runtime_tool_catalog;
#[path = "../../control-plane/src/tool_output.rs"]
#[allow(dead_code)]
mod runtime_tool_parser;

mod operation_journal;

pub mod ssh_tunnel;

pub mod remote_install;
