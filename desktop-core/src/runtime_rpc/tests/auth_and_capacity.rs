//! Auth epoch bounds and operation capacity.

use super::super::*;
use super::fixtures::{TOKEN, fixture, load_fixture, request};
use crate::runtime_client::RuntimeClient;
use std::net::SocketAddr;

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
