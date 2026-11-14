//! The `GrpcBackend` itself: its constructor, the runtime snapshot with its lazy (re)connection, and the mapping of a
//! failed gRPC call to a backend error and a rate-limited warning that never carries request content.

use super::{Arc, Code, GrpcBackend, Handle, Mutex, RuntimeClient, SocketAddr, api, proto};

/// A failed call to the runtime, as one structured warning (rate limited per event by the log layer): the gRPC code and
/// the runtime's own short reason, never request content.
pub(super) fn log_status(event: &str, status: &tonic::Status) {
    leleka_obs::warn(
        "runtime-client",
        event,
        &[
            ("code", format!("{:?}", status.code()).as_str().into()),
            ("reason", status.message().into()),
        ],
    );
}

pub(super) fn error(
    code: api::ErrorCode,
    message: impl Into<String>,
    retryable: bool,
) -> api::BackendError {
    api::BackendError {
        code,
        message: message.into(),
        retryable,
    }
}

/// A transport or protocol failure is `BackendUnavailable` (the caller attaches again); a refusal
/// that proves nothing was accepted keeps its meaning.
pub(super) fn from_status(status: &tonic::Status) -> api::BackendError {
    let proven_unaccepted = status
        .metadata()
        .get("x-leleka-accepted")
        .and_then(|v| v.to_str().ok())
        == Some("false");
    let (code, retryable) = match status.code() {
        Code::InvalidArgument => (api::ErrorCode::InvalidRequest, false),
        Code::FailedPrecondition => (api::ErrorCode::UnsupportedModel, false),
        Code::ResourceExhausted => (api::ErrorCode::ResourceExhausted, proven_unaccepted),
        Code::Unauthenticated | Code::PermissionDenied => (api::ErrorCode::Internal, false),
        Code::Unavailable | Code::DeadlineExceeded | Code::Cancelled | Code::DataLoss => {
            (api::ErrorCode::BackendUnavailable, false)
        }
        _ => (api::ErrorCode::Internal, false),
    };
    error(
        code,
        format!("runtime: {} ({:?})", status.message(), status.code()),
        retryable,
    )
}

impl GrpcBackend {
    pub fn new(runtime: Handle, address: SocketAddr, token: String) -> Self {
        Self {
            runtime,
            address,
            token,
            client: None,
            attached: None,
            active: Arc::new(Mutex::new(None)),
            prefix_summary: Mutex::new(None),
            memory_report: Mutex::new(None),
            telemetry_report: Mutex::new(None),
        }
    }

    /// The current runtime snapshot, connecting first if needed. A failure forgets the connection
    /// so the next call connects again.
    pub(super) fn snapshot(&mut self) -> Result<proto::Snapshot, api::BackendError> {
        if self.client.is_none() {
            let (address, token) = (self.address, self.token.clone());
            let client = match self
                .runtime
                .block_on(RuntimeClient::connect(address, token))
            {
                Ok(client) => client,
                Err(status) => {
                    log_status("connect_failed", &status);
                    return Err(from_status(&status));
                }
            };
            leleka_obs::info(
                "runtime-client",
                "connected",
                &[("engine", address.to_string().as_str().into())],
            );
            self.client = Some(client);
        }
        let client = self.client.as_mut().expect("client was just set");
        match self.runtime.block_on(client.snapshot()) {
            Ok(snapshot) => Ok(snapshot),
            Err(status) => {
                self.client = None;
                log_status("snapshot_failed", &status);
                Err(from_status(&status))
            }
        }
    }
}
