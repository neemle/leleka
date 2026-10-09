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
// Reuse the verified pure Rust template; no control-plane crate/C bridge link.
#[path = "../../control-plane/src/prompt.rs"]
#[allow(dead_code)]
// This text-only adapter supports Effort::None; other existing render modes are unused here.
mod runtime_prompt;

mod operation_journal;

pub mod ssh_tunnel;

pub mod remote_install;
