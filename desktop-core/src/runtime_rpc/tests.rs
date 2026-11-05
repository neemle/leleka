//! Unit tests of this module (moved out of the file by STRA-338; the test ids are unchanged).

use super::*;
use crate::runtime_client::RuntimeClient;
use std::net::SocketAddr;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
const TOKEN: &str = "synthetic-runtime-test-token-00000000";
struct Mock {
    loads: Arc<AtomicUsize>,
    cancel: Arc<AtomicBool>,
}
fn model() -> api::ModelDescriptor {
    api::ModelDescriptor {
        family: "fixture".into(),
        architecture: "fixture".into(),
        weight_format: "fixture".into(),
        artifact_digest: format!("sha256:{}", "a".repeat(64)),
    }
}
fn config() -> api::RuntimeConfig {
    api::RuntimeConfig {
        load_config_version: 1,
        inference_mode: api::InferenceMode::Native,
        gpu_memory_limit_bytes: Some(1024),
        allow_experimental: false,
    }
}
fn loaded() -> api::LoadedModel {
    api::LoadedModel {
        handle: "fixture-handle".into(),
        descriptor: model(),
        load_config_version: 1,
        effective_mode: api::InferenceMode::Native,
        mode_identity_digest: format!("sha256:{}", "b".repeat(64)),
    }
}
impl api::Backend for Mock {
    fn identity(&self) -> api::BackendIdentity {
        api::BackendIdentity {
            name: "fixture".into(),
            implementation_version: "1".into(),
            api_version: 2,
        }
    }
    fn capabilities(&self) -> api::BackendCapabilities {
        api::BackendCapabilities {
            supported_models: vec![api::SupportedModelTuple {
                family: "fixture".into(),
                architecture: "fixture".into(),
                weight_format: "fixture".into(),
            }],
            max_concurrent_generations: 1,
            supports_cancellation: true,
            supports_tool_call_streaming: false,
        }
    }
    fn load(
        &mut self,
        _model: api::ModelDescriptor,
        config: api::RuntimeConfig,
    ) -> Result<api::LoadedModel, api::BackendError> {
        self.loads.fetch_add(1, Ordering::SeqCst);
        if config.inference_mode != api::InferenceMode::Native {
            return Err(api::BackendError {
                code: api::ErrorCode::UnsupportedModel,
                message: "private-path-must-not-leak".into(),
                retryable: false,
            });
        }
        Ok(loaded())
    }
    fn unload(&mut self, _: api::LoadedModel) -> Result<(), api::BackendError> {
        Ok(())
    }
    fn cancel(&mut self, _: &str) -> Result<(), api::BackendError> {
        self.cancel.store(true, Ordering::SeqCst);
        Ok(())
    }
    fn start_generation(
        &mut self,
        _: &api::LoadedModel,
        request: api::GenerationRequest,
    ) -> Result<api::GenerationStream, api::BackendError> {
        let (sink, stream) = api::GenerationSink::channel();
        let cancelled = self.cancel.clone();
        cancelled.store(false, Ordering::SeqCst);
        std::thread::spawn(move || {
            if request.prompt == "missing" {
                return;
            }
            if request.prompt == "slow-missing" {
                // Ends without a terminal, but only after the client is gone.
                std::thread::sleep(std::time::Duration::from_millis(150));
                return;
            }
            if request.prompt == "wait" {
                while !cancelled.load(Ordering::SeqCst) {
                    std::thread::park_timeout(std::time::Duration::from_millis(2));
                }
                let _ = sink.cancel();
                return;
            }
            let _ = sink.emit(api::GenerationEvent::TextDelta { text: "A".into() });
            let usage = api::Usage {
                input_tokens: 1,
                output_tokens: 1,
                reused_input_tokens: 0,
            };
            let _ = sink.emit(api::GenerationEvent::Usage(usage.clone()));
            let _ = sink.complete(api::FinishReason::Stop, usage);
        });
        Ok(stream)
    }
}
async fn fixture() -> (
    RuntimeClient,
    RuntimeServer,
    tokio::sync::oneshot::Sender<()>,
    tokio::task::JoinHandle<()>,
    Arc<AtomicUsize>,
    Arc<AtomicBool>,
    SocketAddr,
) {
    let loads = Arc::new(AtomicUsize::new(0));
    let cancel = Arc::new(AtomicBool::new(false));
    let server = RuntimeServer::new(
        Box::new(Mock {
            loads: loads.clone(),
            cancel: cancel.clone(),
        }),
        TOKEN.into(),
    )
    .unwrap();
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let address = listener.local_addr().unwrap();
    let (stop, stopped) = tokio::sync::oneshot::channel();
    let owned = server.clone();
    let task = tokio::spawn(async move {
        owned
            .serve(listener, async {
                let _ = stopped.await;
            })
            .await
            .unwrap();
    });
    let client = RuntimeClient::connect(address, TOKEN.into()).await.unwrap();
    (client, server, stop, task, loads, cancel, address)
}
async fn load_fixture(client: &mut RuntimeClient) -> (String, String) {
    let snapshot = client.snapshot().await.unwrap();
    assert!(snapshot.transport_ready && !snapshot.model_ready);
    assert!(snapshot.capabilities.unwrap().models.is_empty());
    let id = Uuid::new_v4().to_string();
    client
        .load(proto::LoadRequest {
            operation_id: id.clone(),
            expected_epoch: snapshot.epoch.clone(),
            model: Some(descriptor_to_proto(&model())),
            config: Some(config_to_proto(&config())),
        })
        .await
        .unwrap();
    for _ in 0..100 {
        let operation = client
            .operation(proto::OperationQuery {
                operation_id: id.clone(),
                expected_epoch: snapshot.epoch.clone(),
            })
            .await
            .unwrap();
        if operation.state == 2 {
            return (snapshot.epoch, operation.loaded.unwrap().handle);
        }
        tokio::time::sleep(std::time::Duration::from_millis(2)).await;
    }
    panic!("fixture_load_timeout")
}
fn request(epoch: &str, handle: &str, prompt: &str) -> proto::GenerateRequest {
    proto::GenerateRequest {
        request_id: Uuid::new_v4().to_string(),
        expected_epoch: epoch.into(),
        handle: handle.into(),
        prompt: prompt.into(),
        max_output_tokens: 2,
        temperature_milli: 0,
        ..Default::default()
    }
}
#[tokio::test(flavor = "current_thread")]
async fn runtime_rpc_load_dedup_preserves_mode_and_generation_order() {
    let (mut client, server, stop, task, loads, _, _) = fixture().await;
    let (epoch, handle) = load_fixture(&mut client).await;
    let command = {
        let state = server.inner.state.lock().unwrap();
        state
            .operations
            .values()
            .next()
            .unwrap()
            .result
            .operation_id
            .clone()
    };
    let load = proto::LoadRequest {
        operation_id: command.clone(),
        expected_epoch: epoch.clone(),
        model: Some(descriptor_to_proto(&model())),
        config: Some(config_to_proto(&config())),
    };
    assert_eq!(client.load(load.clone()).await.unwrap().state, 2);
    assert_eq!(loads.load(Ordering::SeqCst), 1);
    let mut conflict = load;
    conflict.config.as_mut().unwrap().gpu_memory_limit_bytes = Some(2048);
    assert_eq!(
        client.load(conflict).await.unwrap_err().code(),
        tonic::Code::AlreadyExists
    );
    let mut stream = client
        .generate(request(&epoch, &handle, "normal"))
        .await
        .unwrap();
    let mut frames = Vec::new();
    while let Some(frame) = stream.message().await.unwrap() {
        frames.push(frame);
    }
    assert_eq!(
        frames.iter().map(|f| f.sequence).collect::<Vec<_>>(),
        vec![1, 2, 3, 4]
    );
    assert!(matches!(
        frames[0].payload,
        Some(proto::generation_frame::Payload::Accepted(_))
    ));
    assert!(matches!(
        frames[1].payload,
        Some(proto::generation_frame::Payload::Text(_))
    ));
    assert!(matches!(
        frames[2].payload,
        Some(proto::generation_frame::Payload::Usage(_))
    ));
    assert!(matches!(
        frames[3].payload,
        Some(proto::generation_frame::Payload::Terminal(
            proto::Terminal { state: 1, .. }
        ))
    ));
    let mut ple = config();
    ple.allow_experimental = true;
    ple.inference_mode = api::InferenceMode::ExperimentalKarPle {
        profile_id: "unqualified".into(),
    };
    let operation = Uuid::new_v4().to_string();
    client
        .load(proto::LoadRequest {
            operation_id: operation.clone(),
            expected_epoch: epoch.clone(),
            model: Some(descriptor_to_proto(&model())),
            config: Some(config_to_proto(&ple)),
        })
        .await
        .unwrap();
    for _ in 0..100 {
        if client
            .operation(proto::OperationQuery {
                operation_id: operation.clone(),
                expected_epoch: epoch.clone(),
            })
            .await
            .unwrap()
            .state
            == 3
        {
            break;
        }
        tokio::time::sleep(std::time::Duration::from_millis(2)).await;
    }
    let current = client.snapshot().await.unwrap();
    assert!(current.model_ready);
    assert_eq!(current.loaded.unwrap().handle, handle);
    drop(stream);
    drop(client);
    drop(server);
    stop.send(()).unwrap();
    task.await.unwrap();
}
#[tokio::test(flavor = "current_thread")]
async fn runtime_rpc_unconfirmed_terminal_after_client_loss_keeps_slot_owned() {
    let (mut client, server, stop, task, _, _, _) = fixture().await;
    let (epoch, handle) = load_fixture(&mut client).await;
    let mut stream = client
        .generate(request(&epoch, &handle, "slow-missing"))
        .await
        .unwrap();
    assert!(stream.message().await.unwrap().is_some());
    drop(stream);
    tokio::time::sleep(std::time::Duration::from_millis(400)).await;
    let snapshot = client.snapshot().await.unwrap();
    // A synthesized terminal is no completion proof: the slot stays owned
    // and model admission is closed rather than reopened.
    assert!(!snapshot.active_request_id.is_empty());
    assert!(!snapshot.model_ready);
    drop(client);
    drop(server);
    stop.send(()).unwrap();
    task.await.unwrap();
}
fn operation_entry(id: &str, state: proto::operation_result::State) -> Operation {
    Operation {
        digest: [0; 32],
        result: proto::OperationResult {
            operation_id: id.into(),
            epoch: String::new(),
            state: state as i32,
            reason: String::new(),
            loaded: None,
        },
    }
}
#[tokio::test(flavor = "current_thread")]
async fn lifecycle_guard_ends_only_its_own_unresolved_operation() {
    let (client, server, stop, task, _, _, _) = fixture().await;
    let (first, second) = (Uuid::new_v4().to_string(), Uuid::new_v4().to_string());
    {
        // The first worker already published its completion and disarmed
        // nothing yet; a second operation then took the lifecycle gate.
        let mut state = server.inner.state.lock().unwrap();
        state.operations.insert(
            first.clone(),
            operation_entry(&first, proto::operation_result::State::Completed),
        );
        state.operations.insert(
            second.clone(),
            operation_entry(&second, proto::operation_result::State::Accepted),
        );
        state.lifecycle_busy = true;
        state.loaded = Some(loaded());
    }
    // A stale armed guard of the finished first operation must be inert.
    drop(LifecycleGuard {
        inner: server.inner.clone(),
        operation_id: first.clone(),
        armed: true,
    });
    {
        let state = server.inner.state.lock().unwrap();
        assert!(state.lifecycle_busy && state.loaded.is_some());
        assert_eq!(
            state.operations[&second].result.state,
            proto::operation_result::State::Accepted as i32
        );
    }
    // A disarmed guard is inert even for its own unresolved operation.
    drop(LifecycleGuard {
        inner: server.inner.clone(),
        operation_id: second.clone(),
        armed: false,
    });
    assert!(server.inner.state.lock().unwrap().lifecycle_busy);
    // The failed worker's own unresolved operation ends as indeterminate.
    drop(LifecycleGuard {
        inner: server.inner.clone(),
        operation_id: second.clone(),
        armed: true,
    });
    {
        let state = server.inner.state.lock().unwrap();
        assert!(!state.lifecycle_busy && state.loaded.is_none());
        assert_eq!(
            state.operations[&second].result.state,
            proto::operation_result::State::Indeterminate as i32
        );
        assert_eq!(
            state.operations[&second].result.reason,
            "lifecycle_worker_failed"
        );
        assert_eq!(
            state.operations[&first].result.state,
            proto::operation_result::State::Completed as i32
        );
    }
    drop(client);
    drop(server);
    stop.send(()).unwrap();
    task.await.unwrap();
}
#[tokio::test(flavor = "current_thread")]
async fn runtime_rpc_disconnect_cancels_and_missing_terminal_closes_admission() {
    let (mut client, server, stop, task, _, cancelled, _) = fixture().await;
    let (epoch, handle) = load_fixture(&mut client).await;
    let command = request(&epoch, &handle, "wait");
    let mut stream = client.generate(command.clone()).await.unwrap();
    assert!(stream.message().await.unwrap().is_some());
    drop(stream);
    for _ in 0..100 {
        if client
            .snapshot()
            .await
            .unwrap()
            .active_request_id
            .is_empty()
        {
            break;
        }
        tokio::time::sleep(std::time::Duration::from_millis(2)).await;
    }
    assert!(cancelled.load(Ordering::SeqCst));
    assert!(
        client
            .snapshot()
            .await
            .unwrap()
            .active_request_id
            .is_empty()
    );
    assert_eq!(
        client.generate(command).await.err().unwrap().code(),
        tonic::Code::AlreadyExists
    );
    let mut missing = client
        .generate(request(&epoch, &handle, "missing"))
        .await
        .unwrap();
    missing.message().await.unwrap();
    let terminal = missing.message().await.unwrap().unwrap();
    assert!(matches!(
        terminal.payload,
        Some(proto::generation_frame::Payload::Terminal(
            proto::Terminal {
                state: 2,
                retryable: false,
                ..
            }
        ))
    ));
    assert!(missing.message().await.unwrap().is_none());
    let closed = client.snapshot().await.unwrap();
    assert!(!closed.model_ready);
    assert!(!closed.active_request_id.is_empty());
    drop(missing);
    drop(client);
    drop(server);
    stop.send(()).unwrap();
    task.await.unwrap();
}
#[tokio::test(flavor = "current_thread")]
async fn runtime_rpc_accepted_identity_stays_fenced_while_a_full_ledger_rolls_over() {
    let (mut client, server, stop, task, _, _, _) = fixture().await;
    let (epoch, handle) = load_fixture(&mut client).await;
    let accepted = request(&epoch, &handle, "A");
    let other_active = Uuid::new_v4().to_string();
    {
        let mut state = server.inner.state.lock().unwrap();
        let capacity = state.requests.capacity();
        // The accepted identity is the newest of a full ledger.
        for _ in 1..capacity {
            state.requests.insert(&Uuid::new_v4().to_string());
        }
        state.requests.insert(&accepted.request_id);
        assert_eq!(state.requests.len(), capacity);
    }
    // A busy slot or a repeated identity is refused, whatever the ledger holds.
    for active in [None, Some(accepted.request_id.clone()), Some(other_active)] {
        server.inner.state.lock().unwrap().active = active.clone();
        let duplicate = client.generate(accepted.clone()).await.err().unwrap();
        assert_eq!(duplicate.code(), tonic::Code::AlreadyExists);
        assert_eq!(duplicate.message(), "generation_not_replayed");
        assert!(duplicate.metadata().get("x-leleka-accepted").is_none());
        if active.is_some() {
            // A new identity meets the busy slot, not a full ledger, and is proven unaccepted.
            let fresh = client
                .generate(request(&epoch, &handle, "A"))
                .await
                .err()
                .unwrap();
            assert_eq!(fresh.code(), tonic::Code::ResourceExhausted);
            assert_eq!(fresh.metadata().get("x-leleka-accepted").unwrap(), "false");
        }
        let state = server.inner.state.lock().unwrap();
        assert_eq!(state.active, active);
        assert_eq!(state.requests.len(), state.requests.capacity());
        assert!(state.requests.contains(&accepted.request_id));
    }
    drop(client);
    drop(server);
    stop.send(()).unwrap();
    task.await.unwrap();
}
#[tokio::test(flavor = "current_thread")]
async fn runtime_rpc_auth_epoch_bounds_and_operation_capacity() {
    for code in [api::ErrorCode::BackendUnavailable, api::ErrorCode::Internal] {
        assert!(
            backend_status(&api::BackendError {
                code,
                message: "private".into(),
                retryable: true
            })
            .metadata()
            .get("x-leleka-accepted")
            .is_none()
        );
    }
    for code in [
        api::ErrorCode::InvalidRequest,
        api::ErrorCode::UnsupportedModel,
        api::ErrorCode::ResourceExhausted,
    ] {
        assert_eq!(
            backend_status(&api::BackendError {
                code,
                message: "private".into(),
                retryable: true
            })
            .metadata()
            .get("x-leleka-accepted")
            .unwrap(),
            "false"
        );
    }
    let (mut client, server, stop, task, _, _, local_address) = fixture().await;
    let (epoch, handle) = load_fixture(&mut client).await;
    let mut wrong = client.clone();
    assert_eq!(
        RuntimeClient::connect(local_address, "wrong-synthetic-runtime-token-000000".into())
            .await
            .err()
            .unwrap()
            .code(),
        tonic::Code::Unauthenticated
    );
    let mut watches = Vec::new();
    for _ in 0..16 {
        let mut watch = client
            .watch(proto::Cursor {
                epoch: epoch.clone(),
                sequence: 0,
            })
            .await
            .unwrap();
        assert_eq!(watch.message().await.unwrap().unwrap().epoch, epoch);
        watches.push(watch);
    }
    assert_eq!(
        client
            .watch(proto::Cursor {
                epoch: epoch.clone(),
                sequence: 0
            })
            .await
            .err()
            .unwrap()
            .code(),
        tonic::Code::ResourceExhausted
    );
    drop(watches);
    // The client rejects direct nonloopback endpoints before connecting.
    let address = SocketAddr::from(([192, 0, 2, 1], 1));
    assert_eq!(
        RuntimeClient::connect(address, TOKEN.into())
            .await
            .err()
            .unwrap()
            .code(),
        tonic::Code::PermissionDenied
    );
    let old = Uuid::new_v4().to_string();
    assert_eq!(
        wrong
            .generate(request(&old, &handle, "normal"))
            .await
            .err()
            .unwrap()
            .message(),
        "epoch_mismatch"
    );
    let mut huge = request(&epoch, &handle, "normal");
    huge.max_output_tokens = api::MAX_OUTPUT_TOKENS + 1;
    let rejected = client.generate(huge).await.err().unwrap();
    assert_eq!(
        rejected.metadata().get("x-leleka-accepted").unwrap(),
        "false"
    );
    let unknown = client
        .operation(proto::OperationQuery {
            operation_id: Uuid::new_v4().to_string(),
            expected_epoch: old,
        })
        .await
        .unwrap();
    assert_eq!(unknown.state, 4);
    {
        let mut state = server.inner.state.lock().unwrap();
        for _ in state.operations.len()..MAX_IDS {
            let id = Uuid::new_v4().to_string();
            state.operations.insert(
                id.clone(),
                Operation {
                    digest: [0; 32],
                    result: proto::OperationResult {
                        operation_id: id,
                        epoch: epoch.clone(),
                        state: 2,
                        reason: "fixture".into(),
                        loaded: None,
                    },
                },
            );
        }
    }
    assert_eq!(
        server
            .reserve(&Uuid::new_v4().to_string(), &epoch, [1; 32])
            .unwrap_err()
            .code(),
        tonic::Code::ResourceExhausted
    );
    let (id, digest) = {
        let state = server.inner.state.lock().unwrap();
        let (id, op) = state.operations.iter().next().unwrap();
        (id.clone(), op.digest)
    };
    assert!(!server.reserve(&id, &epoch, digest).unwrap().1);
    drop(wrong);
    drop(client);
    drop(server);
    stop.send(()).unwrap();
    task.await.unwrap();
}
