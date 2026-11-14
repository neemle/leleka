//! Portable desktop contracts. Inventory is not an inference capability claim.
pub mod clock;
pub mod env_settings;
pub mod evaluation_measurement;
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
// The verified pure Rust template, tool catalog and tool-call parser come from the leaf crate shared with the gateway
// (no control-plane crate or C bridge link, and no second compile of the same files). Native text and experimental
// daemon tools use Effort::None.
use leleka_gateway_text::prompt as runtime_prompt;
use leleka_gateway_text::response_tools as runtime_tool_catalog;
use leleka_gateway_text::tool_output as runtime_tool_parser;

mod operation_journal;

pub mod ssh_tunnel;

pub mod remote_install;
