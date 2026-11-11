//! A restarted runtime (new epoch) and an unreachable one.

#[allow(unused_imports)]
use super::*;

#[tokio::test(flavor = "multi_thread")]
async fn a_restarted_runtime_is_refused_before_dispatch_and_reattach_follows_the_new_epoch() {
    let server = Server::start(Some(loaded("h-1"))).await;
    let (backend, attached) = blocking(server.backend(), |b| b.load(descriptor(), config())).await;
    let attached = attached.unwrap();
    let (backend, empty) =
        blocking(backend, |b| b.capabilities().supported_models.is_empty()).await;
    assert!(!empty, "a healthy attached runtime advertises its model");

    let backend = assert_a_restarted_runtime_is_refused(&server, backend, attached).await;
    assert_reattach_follows_the_new_epoch(&server, backend).await;
    server.finish().await;
}

async fn assert_a_restarted_runtime_is_refused(
    server: &Server,
    backend: GrpcBackend,
    attached: LoadedModel,
) -> GrpcBackend {
    // The runtime process restarts and loads the same model again: same handle, new epoch.
    server.fake.restart();
    server.fake.set_loaded(Some(loaded("h-1")));
    let (backend, result) = blocking(backend, move |b| {
        b.start_generation(&attached, request(&id()))
    })
    .await;
    let error = result.err().expect("a stale epoch must not be dispatched");
    assert_eq!(error.code, ErrorCode::BackendUnavailable);
    assert!(error.retryable);
    assert!(server.fake.state.lock().unwrap().requests.is_empty());
    backend
}

async fn assert_reattach_follows_the_new_epoch(server: &Server, backend: GrpcBackend) {
    // The health probe reports the model as gone until the caller attaches again.
    let (backend, empty) =
        blocking(backend, |b| b.capabilities().supported_models.is_empty()).await;
    assert!(empty);
    let (backend, again) = blocking(backend, |b| b.load(descriptor(), config())).await;
    let again = again.unwrap();
    server.fake.push(vec![Ok(terminal(1, "stop", true))]);
    let (_backend, stream) =
        blocking(backend, move |b| b.start_generation(&again, request(&id()))).await;
    assert!(stream.is_ok());
}

#[tokio::test(flavor = "multi_thread")]
async fn an_unreachable_runtime_is_a_retryable_unavailable_and_unload_is_refused() {
    let address = {
        let probe = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        probe.local_addr().unwrap()
    };
    let backend = GrpcBackend::new(tokio::runtime::Handle::current(), address, TOKEN.into());
    let (backend, result) = blocking(backend, |b| b.load(descriptor(), config())).await;
    let error = result.unwrap_err();
    assert_eq!(error.code, ErrorCode::BackendUnavailable);
    let (_backend, result) = blocking(backend, |b| b.unload(loaded("h"))).await;
    assert_eq!(result.unwrap_err().code, ErrorCode::InvalidRequest);
}
