//! Experimental loopback gateway. Endpoints must already be managed and ready.
use crate::pool::{AdmissionError, Lease, Pool, ResourceGroup, Worker};
use axum::{
    Json, Router,
    body::{Body, Bytes},
    extract::{DefaultBodyLimit, State},
    http::{HeaderMap, StatusCode},
    response::{IntoResponse, Response},
    routing::{get, post},
};
use futures_util::StreamExt;
use serde::Deserialize;
use serde_json::{Value, json};
use std::{
    collections::{BTreeMap, HashSet, VecDeque},
    net::{IpAddr, SocketAddr},
    sync::{Arc, Mutex},
    time::Duration,
};
use subtle::ConstantTimeEq;

#[derive(Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Config {
    pub schema_version: u32,
    pub listen: SocketAddr,
    pub token_env: String,
    pub queue_limit: usize,
    pub queue_timeout_ms: u64,
    pub request_timeout_ms: u64,
    pub groups: Vec<Group>,
    pub deployments: Vec<Deployment>,
    /// Explicitly permitted members; distinct models never share an implicit alias.
    pub aliases: BTreeMap<String, Vec<String>>,
}
#[derive(Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Group {
    pub id: String,
    pub slots: usize,
    pub available_bytes: u64,
}
#[derive(Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Deployment {
    pub id: String,
    pub model: String,
    pub endpoint: String,
    pub token_env: Option<String>,
    pub group: String,
    pub slots: usize,
    pub request_bytes: u64,
    pub capabilities: Vec<String>,
}
#[derive(Clone)]
pub struct Gateway(Arc<Inner>);
struct Inner {
    config: Config,
    pool: Pool,
    token: String,
    upstream_tokens: Vec<Option<String>>,
    client: reqwest::Client,
    // Bounded process-local ownership, never response text or prompts.
    owners: Mutex<VecDeque<(String, usize)>>,
}
struct InFlight {
    g: Gateway,
    worker: usize,
    lease: Option<Lease>,
    complete: bool,
}
#[derive(Default)]
struct Terminal {
    line: Vec<u8>,
    data: Vec<u8>,
    overflow: bool,
    complete: bool,
    response_id: Option<String>,
}

mod secret;
#[allow(unused_imports)]
pub use secret::*;
mod impl_drop_for_inflight;
#[allow(unused_imports)]
pub use impl_drop_for_inflight::*;
mod responses;
#[allow(unused_imports)]
pub use responses::*;
