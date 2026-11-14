//! The pool `Gateway` itself: building it from a `Config` (bearer token and upstream tokens read from the environment,
//! checks of limits, endpoints and aliases), bearer authorization, the catalog of ready models, the response-owner
//! memory, and the `/v1/models` and `/status` handlers.

use super::{
    Arc, Bytes, Config, ConstantTimeEq, DefaultBodyLimit, Duration, Gateway, HashSet, HeaderMap, Inner, IntoResponse,
    IpAddr, Json, Mutex, Pool, ResourceGroup, Response, Router, State, StatusCode, Value, VecDeque, Worker, get, json,
    post, responses,
};

pub(super) fn secret(name: &str) -> Result<String, String> {
    if name.is_empty() || !name.bytes().all(|c| c.is_ascii_alphanumeric() || c == b'_') {
        return Err("invalid credential environment name".into());
    }
    let value = crate::env_settings::credential(name).ok_or("credential environment variable is missing")?;
    if value.len() < 16 || value.len() > 4096 || value.bytes().any(|c| c.is_ascii_control()) {
        return Err("credential must contain 16..4096 non-control bytes".into());
    }
    Ok(value)
}
impl Gateway {
    pub(crate) async fn dispatch(&self, headers: HeaderMap, body: Bytes) -> Response {
        responses(State(self.clone()), headers, body).await
    }
    pub(crate) fn ready_catalog(&self) -> Vec<Value> {
        let ready: HashSet<_> = self
            .0
            .pool
            .snapshot()
            .workers
            .into_iter()
            .filter(|w| w.ready)
            .map(|w| w.id)
            .collect();
        self.0
            .config
            .deployments
            .iter()
            .filter(|d| ready.contains(&d.id))
            .map(|d| json!({"id":d.id,"object":"model","owned_by":"configured-pool"}))
            .chain(
                self.0
                    .config
                    .aliases
                    .iter()
                    .filter(|(_, members)| members.iter().any(|m| ready.contains(m)))
                    .map(|(id, _)| json!({"id":id,"object":"model","owned_by":"configured-pool"})),
            )
            .collect()
    }
    pub fn new(config: Config) -> Result<Self, String> {
        let token = secret(&config.token_env)?;
        Self::with_token(config, token)
    }
    /// Explicit token injection is useful for an embedding host and isolated tests.
    pub fn with_token(config: Config, token: String) -> Result<Self, String> {
        check_limits(&config, &token)?;
        check_endpoints(&config)?;
        check_aliases(&config)?;
        let pool = build_pool(&config)?;
        let upstream_tokens = config
            .deployments
            .iter()
            .map(|d| d.token_env.as_deref().map(secret).transpose())
            .collect::<Result<_, _>>()?;
        let client = reqwest::Client::builder()
            .no_proxy()
            .redirect(reqwest::redirect::Policy::none())
            .connect_timeout(Duration::from_secs(5))
            .build()
            .map_err(|_| "HTTP client initialization failed")?;
        Ok(Self(Arc::new(Inner {
            config,
            pool,
            token,
            upstream_tokens,
            client,
            owners: Mutex::new(VecDeque::new()),
        })))
    }
    pub(crate) fn matches_credential(&self, token: &str) -> bool {
        bool::from(token.as_bytes().ct_eq(self.0.token.as_bytes()))
    }
    pub(crate) fn clear_response_owners(&self) {
        self.0.owners.lock().unwrap().clear();
    }
    pub(crate) fn set_managed_ready(&self, ready: bool) {
        for i in 0..self.0.config.deployments.len() {
            let _ = self.0.pool.set_ready(i, ready);
        }
    }
    pub(crate) fn idle(&self) -> bool {
        let s = self.0.pool.snapshot();
        s.active == 0 && s.queued == 0
    }
    pub fn router(&self) -> Router {
        Router::new()
            .route("/v1/models", get(models))
            .route("/v1/responses", post(responses))
            .route("/pool/status", get(status))
            .layer(DefaultBodyLimit::max(2 * 1024 * 1024))
            .with_state(self.clone())
    }
    pub(super) fn authorized(&self, h: &HeaderMap) -> bool {
        h.get("authorization")
            .and_then(|v| v.to_str().ok())
            .and_then(|s| s.strip_prefix("Bearer "))
            .is_some_and(|s| bool::from(s.as_bytes().ct_eq(self.0.token.as_bytes())))
    }
    pub(super) fn remember(&self, id: String, worker: usize) {
        if id.is_empty() || id.len() > 256 {
            return;
        }
        let mut owners = self.0.owners.lock().unwrap();
        // A collision is ambiguous; sentinel ownership rejects further continuations.
        let owner = owners
            .iter()
            .find(|(key, _)| key == &id)
            .map(|(_, w)| if *w == worker { worker } else { usize::MAX })
            .unwrap_or(worker);
        owners.retain(|(key, _)| key != &id);
        owners.push_back((id, owner));
        if owners.len() > 4096 {
            owners.pop_front();
        }
    }
}
pub(super) fn error(code: StatusCode, kind: &str) -> Response {
    let mut response = (code, Json(json!({"error":{"type":kind,"message":kind}}))).into_response();
    if code == StatusCode::TOO_MANY_REQUESTS {
        response
            .headers_mut()
            .insert("retry-after", "1".parse().unwrap());
    }
    response
}
pub(super) async fn models(State(g): State<Gateway>, h: HeaderMap) -> Response {
    if !g.authorized(&h) {
        return error(StatusCode::UNAUTHORIZED, "unauthorized");
    }
    let ids =
        g.0.config
            .deployments
            .iter()
            .map(|d| d.id.clone())
            .chain(g.0.config.aliases.keys().cloned());
    let data = ids.map(|id| json!({"id":id,"object":"model","owned_by":"configured-pool"}));
    Json(json!({"object":"list","data":data.collect::<Vec<_>>()})).into_response()
}
pub(super) async fn status(State(g): State<Gateway>, h: HeaderMap) -> Response {
    if !g.authorized(&h) {
        return error(StatusCode::UNAUTHORIZED, "unauthorized");
    }
    Json(json!({"schema_version":1,"pool":g.0.pool.snapshot()})).into_response()
}
pub(super) fn required_caps(v: &Value, out: &mut HashSet<&'static str>) {
    match v {
        Value::Array(a) => {
            for v in a {
                required_caps(v, out)
            }
        }
        Value::Object(m) => {
            match m.get("type").and_then(Value::as_str) {
                Some("input_image") => {
                    out.insert("image");
                }
                Some("input_audio") => {
                    out.insert("audio");
                }
                Some("input_file") => {
                    out.insert("file");
                }
                _ => {}
            }
            for v in m.values() {
                required_caps(v, out);
            }
        }
        _ => {}
    }
}

fn check_limits(config: &Config, token: &str) -> Result<(), String> {
    if config.schema_version != 1
        || !config.listen.ip().is_loopback()
        || token.len() < 16
        || config.queue_timeout_ms == 0
        || config.queue_timeout_ms > 3_600_000
        || config.request_timeout_ms == 0
        || config.request_timeout_ms > 86_400_000
        || config.queue_limit > 64
        || config.aliases.len() > 256
    {
        return Err("invalid gateway limits or non-loopback bind".into());
    }
    Ok(())
}

/// A plain `http://loopback-ip:port/` endpoint without credentials, query or fragment.
fn plain_loopback_endpoint(u: &reqwest::Url, ip: IpAddr) -> bool {
    ip.is_loopback()
        && u.scheme() == "http"
        && u.path() == "/"
        && u.query().is_none()
        && u.fragment().is_none()
        && u.username().is_empty()
        && u.password().is_none()
}

fn check_endpoints(config: &Config) -> Result<(), String> {
    let mut endpoints = HashSet::new();
    for d in &config.deployments {
        let u = reqwest::Url::parse(&d.endpoint).map_err(|_| "invalid endpoint")?;
        let ip = u
            .host_str()
            .unwrap_or("")
            .trim_matches(['[', ']'])
            .parse::<IpAddr>()
            .map_err(|_| "endpoint must use a loopback IP")?;
        if !plain_loopback_endpoint(&u, ip)
            || !endpoints.insert(u.to_string())
            || d.model.is_empty()
            || d.id.len() > 128
        {
            return Err("invalid, duplicate or non-loopback endpoint".into());
        }
    }
    Ok(())
}

fn check_aliases(config: &Config) -> Result<(), String> {
    let ids: HashSet<_> = config.deployments.iter().map(|d| d.id.as_str()).collect();
    for (alias, members) in &config.aliases {
        if alias.is_empty()
            || ids.contains(alias.as_str())
            || members.is_empty()
            || members.len() > 256
            || members.iter().any(|m| !ids.contains(m.as_str()))
        {
            return Err("invalid pool alias".into());
        }
    }
    Ok(())
}

fn build_pool(config: &Config) -> Result<Pool, String> {
    let workers = config
        .deployments
        .iter()
        .map(|d| Worker {
            id: d.id.clone(),
            group: d.group.clone(),
            slots: d.slots,
            request_bytes: d.request_bytes,
        })
        .collect();
    let groups = config
        .groups
        .iter()
        .map(|g| ResourceGroup {
            id: g.id.clone(),
            slots: g.slots,
            available_bytes: g.available_bytes,
        })
        .collect();
    Pool::new(workers, groups, config.queue_limit).map_err(|_| "invalid resource capacity".into())
}
