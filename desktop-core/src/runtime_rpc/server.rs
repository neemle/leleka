//! The runtime server: construction, serving, request authorization and slot reservation.

use super::{
    Arc, ConstantTimeEq, EVENT_QUEUE, HashMap, Inner, MAX_IDS, MESSAGE_LIMIT, Message, Mutex, Operation,
    OwnedSemaphorePermit, Request, RuntimeServer, Semaphore, State, Status, TcpListener, Uuid, api, bounded, broadcast,
    cancel_detached, fence, literal_loopback, lock, proto, publish, refusal, uuid, valid_token,
};

/// When `shutdown` resolves: stop admitting work, tell the watchers, and cancel the request in flight.
async fn stop_serving<F: std::future::Future<Output = ()>>(shutdown: F, inner: Arc<Inner>) {
    shutdown.await;
    let active = if let Ok(mut state) = inner.state.lock() {
        state.stopping = true;
        publish(&inner, &mut state);
        state.active.clone()
    } else {
        None
    };
    if let Some(id) = active {
        cancel_detached(inner, id);
    }
}

/// The result recorded for an operation id that was already accepted, if any; a different request under the
/// same id is a conflict.
fn replay_of(
    state: &State,
    id: &str,
    digest: [u8; 32],
) -> Result<Option<proto::OperationResult>, Status> {
    let Some(old) = state.operations.get(id) else {
        return Ok(None);
    };
    if old.digest != digest {
        return Err(refusal(tonic::Code::AlreadyExists, "operation_conflict"));
    }
    Ok(Some(old.result.clone()))
}

/// No new lifecycle operation can start: the ledger is full, another operation or a request is in flight,
/// the sequence is exhausted, or the server is stopping.
fn lifecycle_full(state: &State) -> bool {
    state.operations.len() >= MAX_IDS
        || state.lifecycle_busy
        || state.active.is_some()
        || state.sequence == u64::MAX
        || state.stopping
}

impl State {
    /// Record operation `id` as accepted under the current epoch and return its result.
    fn accept(&mut self, id: &str, digest: [u8; 32]) -> proto::OperationResult {
        let result = proto::OperationResult {
            operation_id: id.to_owned(),
            epoch: self.epoch.clone(),
            state: proto::operation_result::State::Accepted as i32,
            reason: "accepted".into(),
            loaded: None,
        };
        self.operations.insert(
            id.to_owned(),
            Operation {
                digest,
                result: result.clone(),
            },
        );
        result
    }

    /// The state of a server that has just started: a new epoch, nothing loaded, no operations.
    fn fresh() -> Self {
        Self {
            epoch: Uuid::new_v4().to_string(),
            sequence: 1,
            loaded: None,
            capabilities: api::BackendCapabilities::default(),
            operations: HashMap::new(),
            requests: api::RecentIds::default(),
            lifecycle_busy: false,
            active: None,
            stopping: false,
            prefix_cache_json: String::new(),
            memory_json: String::new(),
            telemetry_json: String::new(),
        }
    }
}

impl RuntimeServer {
    pub fn new(backend: Box<dyn api::Backend>, token: String) -> Result<Self, Status> {
        if !valid_token(&token) {
            return Err(Status::invalid_argument("invalid_runtime_credential"));
        }
        if !backend.identity().supports_current_api() {
            return Err(Status::failed_precondition("backend_api_mismatch"));
        }
        let (changes, _) = broadcast::channel(EVENT_QUEUE);
        Ok(Self {
            inner: Arc::new(Inner {
                backend: Mutex::new(backend),
                token,
                state: Mutex::new(State::fresh()),
                changes,
                controls: Arc::new(Semaphore::new(16)),
                watchers: Arc::new(Semaphore::new(16)),
            }),
        })
    }
    pub async fn serve<F>(
        self,
        listener: TcpListener,
        shutdown: F,
    ) -> Result<(), Box<dyn std::error::Error>>
    where
        F: std::future::Future<Output = ()> + Send + 'static,
    {
        literal_loopback(listener.local_addr()?)?;
        let shutdown = stop_serving(shutdown, self.inner.clone());
        tonic::transport::Server::builder()
            .max_concurrent_streams(64)
            .add_service(
                proto::runtime_server::RuntimeServer::new(self)
                    .max_decoding_message_size(MESSAGE_LIMIT)
                    .max_encoding_message_size(MESSAGE_LIMIT),
            )
            // `serve_with_incoming*` ignores the builder's `tcp_nodelay`, and Nagle's algorithm plus the client's
            // delayed ACK holds every small response frame (the accept of a generation, each text delta, the
            // terminal) for up to ~40 ms on loopback: the sockets are accepted here, so set TCP_NODELAY here.
            .serve_with_incoming_shutdown(
                tonic::transport::server::TcpIncoming::from(listener).with_nodelay(Some(true)),
                shutdown,
            )
            .await?;
        Ok(())
    }
    pub(super) fn authorize<T: Message>(
        &self,
        request: &Request<T>,
        limit: usize,
    ) -> Result<OwnedSemaphorePermit, Status> {
        if request
            .remote_addr()
            .is_none_or(|address| !address.ip().is_loopback())
        {
            return Err(Status::permission_denied("loopback_required"));
        }
        let supplied = request
            .metadata()
            .get("authorization")
            .and_then(|v| v.to_str().ok())
            .and_then(|v| v.strip_prefix("Bearer "))
            .unwrap_or("");
        if !bool::from(self.inner.token.as_bytes().ct_eq(supplied.as_bytes())) {
            return Err(Status::unauthenticated("unauthorized"));
        }
        bounded(request.get_ref(), limit)?;
        self.inner
            .controls
            .clone()
            .try_acquire_owned()
            .map_err(|_| refusal(tonic::Code::ResourceExhausted, "control_capacity"))
    }
    pub(super) fn reserve(
        &self,
        id: &str,
        epoch: &str,
        digest: [u8; 32],
    ) -> Result<(proto::OperationResult, bool), Status> {
        uuid(id)?;
        let mut state = lock(&self.inner.state)?;
        fence(&state, epoch)?;
        if let Some(result) = replay_of(&state, id, digest)? {
            return Ok((result, false));
        }
        if lifecycle_full(&state) {
            return Err(refusal(
                tonic::Code::ResourceExhausted,
                "lifecycle_capacity",
            ));
        }
        let result = state.accept(id, digest);
        state.lifecycle_busy = true;
        publish(&self.inner, &mut state);
        Ok((result, true))
    }
}
