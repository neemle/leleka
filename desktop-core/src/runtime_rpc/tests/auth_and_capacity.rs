//! Auth epoch bounds and operation capacity.

use super::super::*;
use super::fixtures::{TOKEN, fixture, load_fixture, request};
use crate::runtime_client::RuntimeClient;
use std::net::SocketAddr;

/// A backend error with a private message, as the status mapping sees it.
fn private_error(code: api::ErrorCode) -> api::BackendError {
    api::BackendError {
        code,
        message: "private".into(),
        retryable: true,
    }
}

/// Unavailable and internal errors do not prove nonacceptance; validation and capacity errors do.
fn assert_backend_status_proves_acceptance_only_when_certain() {
    for code in [api::ErrorCode::BackendUnavailable, api::ErrorCode::Internal] {
        let status = backend_status(&private_error(code));
        assert!(status.metadata().get("x-leleka-accepted").is_none());
    }
    for code in [
        api::ErrorCode::InvalidRequest,
        api::ErrorCode::UnsupportedModel,
        api::ErrorCode::ResourceExhausted,
    ] {
        let status = backend_status(&private_error(code));
        assert_eq!(status.metadata().get("x-leleka-accepted").unwrap(), "false");
    }
}

/// Sixteen watches are served; the seventeenth is refused until they are dropped.
async fn assert_watch_capacity(client: &mut RuntimeClient, epoch: &str) {
    let mut watches = Vec::new();
    for _ in 0..16 {
        let mut watch = client
            .watch(proto::Cursor {
                epoch: epoch.to_owned(),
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
                epoch: epoch.to_owned(),
                sequence: 0
            })
            .await
            .err()
            .unwrap()
            .code(),
        tonic::Code::ResourceExhausted
    );
    drop(watches);
}

/// Fills the operation ledger up to its capacity with resolved fixture operations.
fn fill_operation_ledger(server: &RuntimeServer, epoch: &str) {
    let mut state = server.inner.state.lock().unwrap();
    for _ in state.operations.len()..MAX_IDS {
        let id = Uuid::new_v4().to_string();
        state.operations.insert(
            id.clone(),
            Operation {
                digest: [0; 32],
                result: proto::OperationResult {
                    operation_id: id,
                    epoch: epoch.to_owned(),
                    state: 2,
                    reason: "fixture".into(),
                    loaded: None,
                },
            },
        );
    }
}

/// A full ledger refuses a new operation but still replays a recorded one.
fn assert_full_ledger_refuses_new_operations(server: &RuntimeServer, epoch: &str) {
    assert_eq!(
        server
            .reserve(&Uuid::new_v4().to_string(), epoch, [1; 32])
            .unwrap_err()
            .code(),
        tonic::Code::ResourceExhausted
    );
    let (id, digest) = {
        let state = server.inner.state.lock().unwrap();
        let (id, op) = state.operations.iter().next().unwrap();
        (id.clone(), op.digest)
    };
    assert!(!server.reserve(&id, epoch, digest).unwrap().1);
}

async fn assert_wrong_token_unauthenticated(local_address: SocketAddr) {
    assert_eq!(
        RuntimeClient::connect(local_address, "wrong-synthetic-runtime-token-000000".into())
            .await
            .err()
            .unwrap()
            .code(),
        tonic::Code::Unauthenticated
    );
}

/// The client rejects direct nonloopback endpoints before connecting.
async fn assert_nonloopback_endpoint_refused() {
    let address = SocketAddr::from(([192, 0, 2, 1], 1));
    assert_eq!(
        RuntimeClient::connect(address, TOKEN.into())
            .await
            .err()
            .unwrap()
            .code(),
        tonic::Code::PermissionDenied
    );
}

/// A request for another epoch is refused; an oversized token budget is proven unaccepted.
async fn assert_stale_epoch_is_refused(wrong: &mut RuntimeClient, handle: &str) -> String {
    let old = Uuid::new_v4().to_string();
    assert_eq!(
        wrong
            .generate(request(&old, handle, "normal"))
            .await
            .err()
            .unwrap()
            .message(),
        "epoch_mismatch"
    );
    old
}

async fn assert_oversize_output_budget_is_refused(
    client: &mut RuntimeClient,
    epoch: &str,
    handle: &str,
) {
    let mut huge = request(epoch, handle, "normal");
    huge.max_output_tokens = api::MAX_OUTPUT_TOKENS + 1;
    let rejected = client.generate(huge).await.err().unwrap();
    assert_eq!(
        rejected.metadata().get("x-leleka-accepted").unwrap(),
        "false"
    );
}

async fn assert_unknown_operation_reported(client: &mut RuntimeClient, old: String) {
    let unknown = client
        .operation(proto::OperationQuery {
            operation_id: Uuid::new_v4().to_string(),
            expected_epoch: old,
        })
        .await
        .unwrap();
    assert_eq!(unknown.state, 4);
}

#[tokio::test(flavor = "current_thread")]
async fn runtime_rpc_auth_epoch_bounds_and_operation_capacity() {
    assert_backend_status_proves_acceptance_only_when_certain();
    let (mut client, server, stop, task, _, _, local_address) = fixture().await;
    let (epoch, handle) = load_fixture(&mut client).await;
    let mut wrong = client.clone();
    assert_wrong_token_unauthenticated(local_address).await;
    assert_watch_capacity(&mut client, &epoch).await;
    assert_nonloopback_endpoint_refused().await;
    let old = assert_stale_epoch_is_refused(&mut wrong, &handle).await;
    assert_oversize_output_budget_is_refused(&mut client, &epoch, &handle).await;
    assert_unknown_operation_reported(&mut client, old).await;
    fill_operation_ledger(&server, &epoch);
    assert_full_ledger_refuses_new_operations(&server, &epoch);
    drop(wrong);
    drop(client);
    drop(server);
    stop.send(()).unwrap();
    task.await.unwrap();
}
