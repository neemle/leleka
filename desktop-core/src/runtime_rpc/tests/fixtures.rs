//! The mock backend, configs and request builders of the runtime RPC tests.

use super::super::*;
use crate::runtime_client::RuntimeClient;
use std::net::SocketAddr;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

pub(in super::super) const TOKEN: &str = "synthetic-runtime-test-token-00000000";

pub(in super::super) struct Mock {
    pub(in super::super) loads: Arc<AtomicUsize>,
    pub(in super::super) cancel: Arc<AtomicBool>,
}

pub(in super::super) fn model() -> api::ModelDescriptor {
    api::ModelDescriptor {
        family: "fixture".into(),
        architecture: "fixture".into(),
        weight_format: "fixture".into(),
        artifact_digest: format!("sha256:{}", "a".repeat(64)),
    }
}

pub(in super::super) fn config() -> api::RuntimeConfig {
    api::RuntimeConfig {
        load_config_version: 1,
        inference_mode: api::InferenceMode::Native,
        gpu_memory_limit_bytes: Some(1024),
        allow_experimental: false,
    }
}

pub(in super::super) fn loaded() -> api::LoadedModel {
    api::LoadedModel {
        handle: "fixture-handle".into(),
        descriptor: model(),
        load_config_version: 1,
        effective_mode: api::InferenceMode::Native,
        mode_identity_digest: format!("sha256:{}", "b".repeat(64)),
    }
}

/// What the mock backend does for a prompt: say nothing, wait for a cancel, or answer and complete.
fn run_script(prompt: &str, sink: api::GenerationSink, cancelled: &AtomicBool) {
    if prompt == "missing" {
        return;
    }
    if prompt == "slow-missing" {
        // Ends without a terminal, but only after the client is gone.
        std::thread::sleep(std::time::Duration::from_millis(150));
        return;
    }
    if prompt == "wait" {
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
        std::thread::spawn(move || run_script(&request.prompt, sink, &cancelled));
        Ok(stream)
    }
}

/// Serves `server` on `listener` until the returned sender fires.
fn serve_in_background(
    server: RuntimeServer,
    listener: TcpListener,
) -> (
    tokio::sync::oneshot::Sender<()>,
    tokio::task::JoinHandle<()>,
) {
    let (stop, stopped) = tokio::sync::oneshot::channel();
    let task = tokio::spawn(async move {
        server
            .serve(listener, async {
                let _ = stopped.await;
            })
            .await
            .unwrap();
    });
    (stop, task)
}

pub(in super::super) async fn fixture() -> (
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
    let (stop, task) = serve_in_background(server.clone(), listener);
    let client = RuntimeClient::connect(address, TOKEN.into()).await.unwrap();
    (client, server, stop, task, loads, cancel, address)
}

pub(in super::super) async fn load_fixture(client: &mut RuntimeClient) -> (String, String) {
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

pub(in super::super) fn request(epoch: &str, handle: &str, prompt: &str) -> proto::GenerateRequest {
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
