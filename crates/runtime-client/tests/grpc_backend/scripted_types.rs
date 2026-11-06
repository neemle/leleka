//! The token, frame queue and state of the scripted server.

#[allow(unused_imports)]
use super::*;

pub(super) const TOKEN: &str = "synthetic-grpc-backend-token-000000000";
pub(super) type Frames = Vec<Result<Payload, Status>>;

#[derive(Clone)]
pub(super) struct Fake {
    pub(super) state: Arc<Mutex<FakeState>>,
    pub(super) cancels: Arc<AtomicUsize>,
}

pub(super) struct FakeState {
    pub(super) epoch: String,
    pub(super) sequence: u64,
    pub(super) loaded: Option<LoadedModel>,
    pub(super) scripts: Vec<Frames>,
    pub(super) requests: Vec<proto::GenerateRequest>,
    pub(super) cancel_requests: Vec<proto::CancelRequest>,
}

pub(super) struct Server {
    pub(super) address: SocketAddr,
    pub(super) fake: Fake,
    pub(super) stop: Option<tokio::sync::oneshot::Sender<()>>,
    pub(super) task: tokio::task::JoinHandle<()>,
}
