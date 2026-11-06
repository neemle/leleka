//! Operation lifecycle: terminals, guards, disconnects and the accepted-identity fence.

use super::super::*;
use super::fixtures::{fixture, load_fixture, loaded, request};
use std::sync::atomic::Ordering;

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
