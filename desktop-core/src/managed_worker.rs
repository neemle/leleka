//! One trusted local profile. RPC supplies actions, never commands or paths.
use crate::operation_journal::{Entries, Journal};
use crate::{
    gateway::{self, Gateway},
    node::proto::{WorkerCommand, WorkerOperation, WorkerState},
};
use serde::{Deserialize, Serialize};
use std::{
    collections::BTreeMap,
    net::{IpAddr, SocketAddr},
    path::PathBuf,
    process::Stdio,
    sync::{Arc, Mutex},
    time::Duration,
};
use tokio::{
    process::{Child, Command},
    sync::{mpsc, watch},
    task::JoinHandle,
};
use tonic::Status;
#[derive(Clone, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Profile {
    pub schema_version: u32,
    pub id: String,
    pub model: String,
    pub executable: PathBuf,
    pub args: Vec<String>,
    pub endpoint: SocketAddr,
    pub startup_timeout_ms: u64,
    /// Verified adapter capabilities, never inferred from the model name.
    #[serde(default = "default_capabilities")]
    pub capabilities: Vec<String>,
}
#[derive(Clone)]
pub struct Manager(Arc<Owner>);
struct Owner {
    tx: mpsc::Sender<WorkerCommand>,
    records: Records,
    state: watch::Receiver<WorkerState>,
    task: JoinHandle<()>,
    gateway: Gateway,
}
struct History {
    entries: Entries,
    journal: Option<Journal>,
    blocked: bool,
}
type Records = Arc<Mutex<History>>;

mod default_capabilities;
#[allow(unused_imports)]
pub use default_capabilities::*;
mod start;
#[allow(unused_imports)]
pub use start::*;
