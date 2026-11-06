//! [`GrpcBackend`]: the backend contract over a running `leleka-inference`.
//!
//! It **attaches**: [`Backend::load`] returns the model the runtime already reports as loaded, after
//! checking it against what the caller expects (descriptor, load configuration version, effective
//! mode). It never sends a `Load` or `Unload` RPC; the runtime's lifecycle belongs to its operator
//! (`leleka-cli load-mtp`), and an HTTP request must not be able to start a multi-gigabyte load.
//!
//! Every generation re-reads the runtime snapshot and sends the epoch and handle it saw, so a
//! restarted runtime (new epoch, no model) is refused before dispatch instead of being addressed with
//! a stale identity. Nothing is retried: a generation that may have been dispatched is never replayed.
//!
//! The trait is synchronous; calls must come from a thread that may block (a `spawn_blocking` task,
//! never an async task), and `runtime` must be a handle of a runtime that is running.

use std::{
    net::SocketAddr,
    sync::{Arc, Mutex},
};

use leleka_backend_api as api;
use tokio::runtime::Handle;
use tonic::Code;

use crate::{
    client::{RuntimeClient, RuntimeGeneration},
    convert, proto,
};

pub struct GrpcBackend {
    runtime: Handle,
    address: SocketAddr,
    token: String,
    client: Option<RuntimeClient>,
    attached: Option<Attached>,
    /// Shared with the pump task so `cancel` can address the running request.
    active: Arc<Mutex<Option<ActiveRequest>>>,
    /// The prefix-cache summary of the last snapshot a `capabilities` probe read (no extra connection per query).
    prefix_summary: Mutex<Option<String>>,
    /// The runtime's memory-governor report from the last probe (`Backend::memory_report`).
    memory_report: Mutex<Option<String>>,
    /// The runtime's telemetry document from the last probe (`Backend::telemetry_report`).
    telemetry_report: Mutex<Option<String>>,
}

#[derive(Clone)]
struct Attached {
    epoch: String,
    handle: String,
}

#[derive(Clone)]
struct ActiveRequest {
    id: String,
    epoch: String,
}

mod log_status;
mod probe;
#[allow(unused_imports)]
pub use log_status::*;
mod impl_api_backend_for;
#[allow(unused_imports)]
pub use impl_api_backend_for::*;
mod consumer_gone;
#[allow(unused_imports)]
pub use consumer_gone::*;
