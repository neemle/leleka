//! Streams that end without a terminal, are dropped, or are cancelled explicitly.

#[allow(unused_imports)]
use super::*;

async fn assert_a_stream_has_no_terminal(
    backend: GrpcBackend,
    attached: &LoadedModel,
    case: usize,
) -> GrpcBackend {
    let (b, stream) = {
        let attached = attached.clone();
        blocking(backend, move |b| {
            b.start_generation(&attached, request(&id()))
        })
        .await
    };
    let mut stream = stream.unwrap();
    let (_, terminated) = tokio::task::spawn_blocking(move || drain(&mut stream))
        .await
        .unwrap();
    assert!(
        !terminated,
        "case {case}: no terminal event may be invented"
    );
    b
}

#[tokio::test(flavor = "multi_thread")]
async fn a_stream_that_ends_without_a_terminal_or_with_a_transport_error_has_no_terminal() {
    let server = Server::start(Some(loaded("h-1"))).await;
    server.fake.push(vec![Ok(text("half"))]);
    server
        .fake
        .push(vec![Ok(text("half")), Err(Status::internal("reset"))]);
    // A frame the contract cannot express (unknown finish reason) is not turned into a success.
    server.fake.push(vec![Ok(terminal(1, "weird", true))]);
    let (mut backend, attached) =
        blocking(server.backend(), |b| b.load(descriptor(), config())).await;
    let attached = attached.unwrap();
    for case in 0..3 {
        backend = assert_a_stream_has_no_terminal(backend, &attached, case).await;
    }
    server.finish().await;
}

#[tokio::test(flavor = "multi_thread")]
async fn dropping_the_stream_cancels_the_request_on_the_runtime() {
    let server = Server::start(Some(loaded("h-1"))).await;
    // The runtime stays silent after one delta; the consumer goes away while the pump waits.
    server
        .fake
        .push(vec![Ok(text("a")), Err(Status::aborted("hang"))]);
    let (backend, attached) = blocking(server.backend(), |b| b.load(descriptor(), config())).await;
    let attached = attached.unwrap();
    let (_backend, stream) = blocking(backend, move |b| {
        b.start_generation(&attached, request(&id()))
    })
    .await;
    let mut stream = stream.unwrap();
    let first = tokio::task::spawn_blocking(move || {
        let first = stream.recv();
        drop(stream);
        first
    })
    .await
    .unwrap();
    assert!(matches!(first, Ok(Some(GenerationEvent::TextDelta { .. }))));
    for _ in 0..200 {
        if server.fake.cancels.load(Ordering::SeqCst) > 0 {
            break;
        }
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    assert_eq!(server.fake.cancels.load(Ordering::SeqCst), 1);
    server.finish().await;
}

#[tokio::test(flavor = "multi_thread")]
async fn explicit_cancel_addresses_the_active_request_and_unknown_ids_are_refused() {
    let server = Server::start(Some(loaded("h-1"))).await;
    // The scripted stream never terminates; the request stays active until cancelled.
    server
        .fake
        .push(vec![Ok(text("a")), Err(Status::aborted("hang"))]);
    let (backend, attached) = blocking(server.backend(), |b| b.load(descriptor(), config())).await;
    let attached = attached.unwrap();
    let request_id = id();
    let sent = request(&request_id);
    let (backend, stream) = blocking(backend, move |b| b.start_generation(&attached, sent)).await;
    let _stream = stream.unwrap();
    let wanted = request_id.clone();
    let (backend, result) = blocking(backend, move |b| b.cancel(&wanted)).await;
    result.unwrap();
    let (_backend, result) = blocking(backend, |b| b.cancel("not-the-request")).await;
    assert_eq!(result.unwrap_err().code, ErrorCode::InvalidRequest);
    {
        let state = server.fake.state.lock().unwrap();
        assert_eq!(state.cancel_requests[0].request_id, request_id);
        assert_eq!(state.cancel_requests[0].expected_epoch, state.epoch);
    }
    server.finish().await;
}
