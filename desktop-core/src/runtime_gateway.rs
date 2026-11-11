//! Explicit runtime catalog and OpenAI text adapter; compute stays behind gRPC.
use crate::{
    gateway,
    runtime_client::{RuntimeClient, RuntimeGeneration},
    runtime_prompt::{self, Effort, Message, Role},
    runtime_rpc::proto,
};
use axum::{
    Json, Router,
    body::{Body, Bytes},
    extract::{DefaultBodyLimit, State},
    http::{HeaderMap, StatusCode},
    response::{IntoResponse, Response},
    routing::{get, post},
};
use leleka_sampler_ref::params::FixedPoint;
use serde::Deserialize;
use serde_json::{Value, json};
use std::{collections::HashSet, net::SocketAddr, sync::Arc, time::Duration};
use subtle::ConstantTimeEq;
use tokio::sync::Mutex;

#[derive(Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Member {
    pub id: String,
    pub address: SocketAddr,
    pub token_env: String,
    pub artifact_digest: String,
}
#[derive(Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Config {
    pub schema_version: u32,
    pub listen: SocketAddr,
    pub token_env: String,
    pub runtimes: Vec<Member>,
    pub http_pool: Option<gateway::Config>,
    #[serde(default)]
    pub experimental_native_tools: bool,
}
struct MemberState {
    client: Option<RuntimeClient>,
    snapshot: Option<proto::Snapshot>,
    blocked: bool,
}
struct Peer {
    config: Member,
    token: String,
    state: Mutex<MemberState>,
}
struct Inner {
    token: String,
    peers: Vec<Peer>,
    fallback: Option<gateway::Gateway>,
    experimental_native_tools: bool,
}
#[derive(Clone)]
pub struct Registry(Arc<Inner>);
/// Commands can address only members already admitted by operator configuration.
/// UUID and epoch identify uncertain outcomes; lifecycle calls are never replayed.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Control {
    model: String,
    operation_id: String,
    epoch: String,
    mode: Option<String>,
    profile_id: Option<String>,
    handle: Option<String>,
}
struct Trace {
    id: String,
    model: String,
    text: String,
    usage: proto::Usage,
    sequence: u64,
}

#[cfg(test)]
mod tests;

mod credential;
#[allow(unused_imports)]
pub use credential::*;
mod load;
#[allow(unused_imports)]
pub use load::*;
mod response_value;
#[allow(unused_imports)]
pub use response_value::*;
mod buffered_tool_generation;
#[allow(unused_imports)]
pub use buffered_tool_generation::*;
