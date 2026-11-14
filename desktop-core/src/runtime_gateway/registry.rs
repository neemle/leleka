//! The runtime gateway registry and its configuration: reading and validating the member list, reading the bearer
//! token from the environment, bearer authorization, observing each member's snapshot, and the HTTP router.

use super::{
    Arc, Bytes, Config, ConstantTimeEq, Control, DefaultBodyLimit, HashSet, HeaderMap, Inner, IntoResponse, Json,
    MemberState, Mutex, Peer, Registry, Response, Router, RuntimeClient, StatusCode, gateway, get, json, load, models,
    operation, post, proto, responses, status, unload,
};

pub(super) fn credential(name: &str) -> Result<String, String> {
    if name.is_empty() || !name.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_') {
        return Err("invalid_credential_name".into());
    }
    let token = crate::env_settings::credential(name).ok_or("missing_credential")?;
    if token.len() < 32 || token.len() > 4096 || !token.bytes().all(|b| (0x21..=0x7e).contains(&b))
    {
        return Err("invalid_credential".into());
    }
    Ok(token)
}
impl Config {
    pub fn read(path: &std::path::Path) -> Result<Self, String> {
        use std::io::Read;
        let file = std::fs::File::open(path).map_err(|_| "configuration_read_failed")?;
        let mut bytes = Vec::new();
        file.take(1024 * 1024 + 1)
            .read_to_end(&mut bytes)
            .map_err(|_| "configuration_read_failed")?;
        if bytes.len() > 1024 * 1024 {
            return Err("configuration_limit".into());
        }
        let config: Self = serde_json::from_slice(&bytes).map_err(|_| "invalid_configuration")?;
        config.validate()?;
        Ok(config)
    }
    pub fn credential(&self) -> Result<String, String> {
        credential(&self.token_env)
    }
    pub fn validate(&self) -> Result<(), String> {
        self.check_shape()?;
        let ids = self.check_members()?;
        self.check_pool(&ids)
    }
    fn check_shape(&self) -> Result<(), String> {
        if self.schema_version != 1
            || !self.listen.ip().is_loopback()
            || self.listen.port() == 0
            || self.runtimes.is_empty()
            || self.runtimes.len() > 64
        {
            return Err("invalid_daemon_configuration".into());
        }
        Ok(())
    }
    fn check_members(&self) -> Result<HashSet<&String>, String> {
        let mut ids = HashSet::new();
        for m in &self.runtimes {
            let digest = m
                .artifact_digest
                .strip_prefix("sha256:")
                .ok_or("invalid_model_digest")?;
            if !id_syntax_valid(&m.id)
                || !ids.insert(&m.id)
                || !m.address.ip().is_loopback()
                || m.address.port() == 0
                || !digest_valid(digest)
            {
                return Err("invalid_runtime_member".into());
            }
        }
        Ok(ids)
    }
    fn check_pool(&self, ids: &HashSet<&String>) -> Result<(), String> {
        if let Some(pool) = &self.http_pool
            && (pool.listen != self.listen
                || pool.deployments.iter().any(|d| ids.contains(&d.id))
                || pool.aliases.keys().any(|id| ids.contains(id)))
        {
            return Err("conflicting_pool_configuration".into());
        }
        Ok(())
    }
}
fn id_syntax_valid(id: &str) -> bool {
    !id.is_empty()
        && id.len() <= 128
        && id
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b"-_.".contains(&b))
}
fn digest_valid(digest: &str) -> bool {
    digest.len() == 64 && digest.bytes().all(|b| b.is_ascii_hexdigit())
}
impl Registry {
    pub fn new(config: Config) -> Result<Self, String> {
        config.validate()?;
        let experimental_native_tools = config.experimental_native_tools;
        let token = credential(&config.token_env)?;
        let peers = config
            .runtimes
            .into_iter()
            .map(|m| {
                Ok(Peer {
                    token: credential(&m.token_env)?,
                    config: m,
                    state: Mutex::new(MemberState {
                        client: None,
                        snapshot: None,
                        blocked: false,
                    }),
                })
            })
            .collect::<Result<Vec<_>, String>>()?;
        let fallback = config
            .http_pool
            .map(|p| gateway::Gateway::with_token(p, token.clone()))
            .transpose()?;
        Ok(Self(Arc::new(Inner {
            token,
            peers,
            fallback,
            experimental_native_tools,
        })))
    }
    pub(super) fn authorized(&self, h: &HeaderMap) -> bool {
        h.get("authorization")
            .and_then(|v| v.to_str().ok())
            .and_then(|v| v.strip_prefix("Bearer "))
            .is_some_and(|v| bool::from(v.as_bytes().ct_eq(self.0.token.as_bytes())))
    }
    pub(super) async fn observe(&self, index: usize) -> Option<(RuntimeClient, proto::Snapshot)> {
        let peer = &self.0.peers[index];
        let mut state = peer.state.lock().await;
        if state.blocked {
            return None;
        }
        match fetch_snapshot(peer, &state).await {
            Ok((client, snap)) => {
                state.client = Some(client.clone());
                state.snapshot = Some(snap.clone());
                Some((client, snap))
            }
            Err(e) => {
                state.client = None;
                state.snapshot = None;
                state.blocked = blocks_member(e.code());
                None
            }
        }
    }
    pub async fn refresh(&self) {
        futures_util::future::join_all((0..self.0.peers.len()).map(|i| self.observe(i))).await;
    }
    pub fn router(&self) -> Router {
        Router::new()
            .route("/v1/models", get(models))
            .route("/v1/responses", post(responses))
            .route("/runtime/status", get(status))
            .route("/runtime/load", post(load))
            .route("/runtime/unload", post(unload))
            .route("/runtime/operation", post(operation))
            .layer(DefaultBodyLimit::max(1024 * 1024))
            .with_state(self.clone())
    }
}
pub(super) fn control(body: &Bytes) -> Result<Control, &'static str> {
    let c: Control = serde_json::from_slice(body).map_err(|_| "invalid_control_command")?;
    if uuid::Uuid::parse_str(&c.operation_id).is_err() || uuid::Uuid::parse_str(&c.epoch).is_err() {
        return Err("invalid_control_identity");
    }
    Ok(c)
}
pub(super) async fn control_peer(
    r: &Registry,
    c: &Control,
) -> Result<(RuntimeClient, proto::Snapshot), (StatusCode, &'static str)> {
    let i =
        r.0.peers
            .iter()
            .position(|p| p.config.id == c.model)
            .ok_or((StatusCode::NOT_FOUND, "unknown_model"))?;
    let pair = r
        .observe(i)
        .await
        .ok_or((StatusCode::SERVICE_UNAVAILABLE, "runtime_unavailable"))?;
    if pair.1.epoch != c.epoch {
        return Err((StatusCode::CONFLICT, "runtime_epoch_changed"));
    }
    Ok(pair)
}
pub(super) fn operation_value(
    c: &Control,
    result: Result<proto::OperationResult, tonic::Status>,
) -> Response {
    match result {
        Ok(v) => Json(json!({
            "operation_id":c.operation_id,
            "epoch":c.epoch,
            "state":v.state,
            "reason":v.reason,
            "loaded_handle":v.loaded.map(|v|v.handle)
        }))
        .into_response(),
        Err(_) => (
            StatusCode::BAD_GATEWAY,
            Json(json!({
                "operation_id":c.operation_id,
                "epoch":c.epoch,
                "state":"outcome_unknown",
                "error":{"type":"runtime_command_failed"}
            })),
        )
            .into_response(),
    }
}
/// Connects (or reuses the connection) and reads the member's snapshot, refusing a regression or another model.
async fn fetch_snapshot(
    peer: &Peer,
    state: &MemberState,
) -> Result<(RuntimeClient, proto::Snapshot), tonic::Status> {
    let mut client = match &state.client {
        Some(c) => c.clone(),
        None => RuntimeClient::connect(peer.config.address, peer.token.clone()).await?,
    };
    let snap = client.snapshot().await?;
    check_snapshot(peer, state, &snap)?;
    Ok((client, snap))
}
fn check_snapshot(
    peer: &Peer,
    state: &MemberState,
    snap: &proto::Snapshot,
) -> Result<(), tonic::Status> {
    if let Some(prior) = &state.snapshot
        && prior.epoch == snap.epoch
        && prior.sequence > snap.sequence
    {
        return Err(tonic::Status::data_loss("snapshot_regression"));
    }
    if let Some(loaded) = &snap.loaded
        && loaded
            .descriptor
            .as_ref()
            .is_none_or(|d| d.artifact_digest != peer.config.artifact_digest)
    {
        return Err(tonic::Status::data_loss("runtime_model_identity_mismatch"));
    }
    Ok(())
}
/// A failure that needs the operator (credentials, identity, configuration) blocks the member until restart.
fn blocks_member(code: tonic::Code) -> bool {
    matches!(
        code,
        tonic::Code::Unauthenticated
            | tonic::Code::PermissionDenied
            | tonic::Code::DataLoss
            | tonic::Code::FailedPrecondition
            | tonic::Code::InvalidArgument
    )
}
