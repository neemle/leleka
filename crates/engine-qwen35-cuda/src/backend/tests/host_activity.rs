//! The host is kept awake exactly while the owner actor has a load or a request in flight.

use super::super::{ErrorCode, OwnerGuard};
use super::*;
use leleka_engine_core::host_activity::{HostActivity, KeepUp, PowerRequests};
use std::thread;

/// Whether the machine is being kept awake right now.
#[derive(Clone, Default)]
struct Awake(Arc<AtomicBool>);

impl Awake {
    fn now(&self) -> bool {
        self.0.load(Ordering::Acquire)
    }
}

impl PowerRequests for Awake {
    fn request(&self, _: KeepUp) -> bool {
        self.0.store(true, Ordering::Release);
        true
    }
    fn release(&self, _: KeepUp) {
        self.0.store(false, Ordering::Release);
    }
}

struct Served {
    proxy: Proxy,
    commands: std::sync::mpsc::Receiver<Command>,
    shared: Arc<Shared>,
    awake: Awake,
}

fn served() -> Served {
    let awake = Awake::default();
    let (tx, commands) = mpsc::sync_channel(QUEUE);
    let shared = Arc::new(Shared {
        ready: AtomicBool::new(true),
        shutdown: AtomicBool::new(false),
        active: Mutex::new(None),
        activity: HostActivity::new(Box::new(awake.clone())),
    });
    Served { proxy: native_proxy(tx, Arc::clone(&shared)), commands, shared, awake }
}

fn refusal() -> BackendError {
    BackendError { code: ErrorCode::ResourceExhausted, message: "no".into(), retryable: false }
}

fn handle() -> LoadedModel {
    loaded_model("h", pinned_model_descriptor(), InferenceMode::Native, MODE_DIGEST.into())
}

#[test]
fn a_load_keeps_the_host_awake_until_its_reply_even_when_it_fails() {
    let Served { mut proxy, commands, awake, .. } = served();
    let seen = awake.clone();
    let owner = thread::spawn(move || {
        let Ok(Command::Load(_, _, reply)) = commands.recv() else { panic!("a load") };
        let during = seen.now();
        reply.send(Err(refusal())).unwrap();
        during
    });
    assert!(proxy.load(pinned_model_descriptor(), native_config()).is_err());
    assert!(owner.join().unwrap(), "awake while the owner loads");
    assert!(!awake.now());
}

#[test]
fn a_refused_request_releases_the_host() {
    let Served { mut proxy, commands, shared, awake } = served();
    let owner = thread::spawn(move || {
        let Ok(Command::Generate(_, _, _, reply)) = commands.recv() else { panic!("a request") };
        reply.send(Err(refusal())).unwrap();
    });
    assert!(proxy.start_generation(&handle(), request()).is_err());
    owner.join().unwrap();
    assert!(!awake.now());
    assert!(shared.active.lock().unwrap().is_none());
}

#[test]
fn a_request_that_cannot_be_sent_releases_the_host() {
    let Served { mut proxy, commands, awake, .. } = served();
    drop(commands);
    assert!(proxy.start_generation(&handle(), request()).is_err());
    assert!(!awake.now());
}

#[test]
fn a_cancelled_request_keeps_the_host_awake_until_the_owner_ends_it() {
    let Served { mut proxy, shared, awake, .. } = served();
    let cancel = proxy.mark_active("synthetic-1").unwrap();
    assert!(awake.now());
    proxy.cancel("synthetic-1").unwrap();
    assert!(cancel.load(Ordering::Acquire) && awake.now(), "the owner is still working");
    drop(ActiveGuard(&shared));
    assert!(!awake.now());
}

#[test]
fn an_owner_that_stops_releases_the_host() {
    let Served { proxy, shared, awake, .. } = served();
    proxy.mark_active("synthetic-1").unwrap();
    drop(OwnerGuard(Arc::clone(&shared)));
    assert!(!awake.now());
}
