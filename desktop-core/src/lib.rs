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

mod operation_journal;

pub mod ssh_tunnel;

pub mod remote_install;
