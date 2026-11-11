//! Attaching to a loaded runtime, refusing what was not expected, and reconfiguring.

#[allow(unused_imports)]
use super::*;

#[tokio::test(flavor = "multi_thread")]
async fn attach_returns_the_loaded_model_and_never_sends_load() {
    let server = Server::start(Some(loaded("h-1"))).await;
    let backend = server.backend();
    let (_backend, result) = blocking(backend, |b| b.load(descriptor(), config())).await;
    let attached = result.unwrap();
    assert_eq!(attached.handle, "h-1");
    assert_eq!(attached.descriptor, descriptor());
    server.finish().await;
}

#[tokio::test(flavor = "multi_thread")]
async fn reconfigure_reaches_the_runtime_and_returns_the_effective_settings_or_the_refusal() {
    let server = Server::start(Some(loaded("h-1"))).await;
    let backend = server.backend();
    let (backend, attached) = blocking(backend, |b| b.load(descriptor(), config())).await;
    attached.unwrap();
    let (backend, reply) = blocking(backend, |b| b.reconfigure("{\"context_tokens\":65536}")).await;
    assert_eq!(reply.unwrap(), "{\"context_tokens\":65536}");
    let (_backend, refused) = blocking(backend, |b| b.reconfigure("{\"bad\":1}")).await;
    let error = refused.unwrap_err();
    assert_eq!(error.code, leleka_backend_api::ErrorCode::InvalidRequest);
    assert!(
        error.message.contains("context_tokens"),
        "{}",
        error.message
    );
    server.finish().await;
}

#[tokio::test(flavor = "multi_thread")]
async fn attach_refuses_what_it_did_not_expect() {
    // No model loaded: retryable, so the caller waits and tries again.
    let server = Server::start(None).await;
    let (_b, result) = blocking(server.backend(), |b| b.load(descriptor(), config())).await;
    let error = result.unwrap_err();
    assert_eq!(error.code, ErrorCode::BackendUnavailable);
    assert!(error.retryable);

    // A different artifact digest, and a different mode, are not silently accepted.
    server.fake.set_loaded(Some(loaded("h-1")));
    let other = ModelDescriptor {
        artifact_digest: format!("sha256:{}", "0".repeat(64)),
        ..descriptor()
    };
    let (_b, result) = blocking(server.backend(), move |b| b.load(other, config())).await;
    assert_eq!(result.unwrap_err().code, ErrorCode::UnsupportedModel);
    let mtp = RuntimeConfig {
        inference_mode: InferenceMode::ExperimentalMtp {
            profile_id: "qwen4exp-kar-ple-mtp-v1".into(),
        },
        allow_experimental: true,
        ..config()
    };
    let (_b, result) = blocking(server.backend(), move |b| b.load(descriptor(), mtp)).await;
    assert_eq!(result.unwrap_err().code, ErrorCode::UnsupportedModel);
    server.finish().await;
}
