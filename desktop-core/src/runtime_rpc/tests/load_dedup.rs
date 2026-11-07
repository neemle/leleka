//! Load de-duplication keeps the mode and the generation order.

use super::super::*;
use super::fixtures::{config, fixture, load_fixture, model, request};
use crate::runtime_client::{RuntimeClient, RuntimeGeneration};
use std::sync::atomic::{AtomicUsize, Ordering};

/// The id of the one operation the fixture load recorded.
fn recorded_operation_id(server: &RuntimeServer) -> String {
    let state = server.inner.state.lock().unwrap();
    state
        .operations
        .values()
        .next()
        .unwrap()
        .result
        .operation_id
        .clone()
}

/// The frames of a generation, read until the stream ends.
async fn read_frames(stream: &mut RuntimeGeneration) -> Vec<proto::GenerationFrame> {
    let mut frames = Vec::new();
    while let Some(frame) = stream.message().await.unwrap() {
        frames.push(frame);
    }
    frames
}

/// A complete generation is accepted, one text delta, usage, then one completed terminal.
fn assert_complete_generation(frames: &[proto::GenerationFrame]) {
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
}

/// Loads an unqualified experimental mode and waits for the operation to fail.
async fn load_unqualified_mode(client: &mut RuntimeClient, epoch: &str) {
    let mut ple = config();
    ple.allow_experimental = true;
    ple.inference_mode = api::InferenceMode::ExperimentalKarPle {
        profile_id: "unqualified".into(),
    };
    let operation = Uuid::new_v4().to_string();
    client
        .load(proto::LoadRequest {
            operation_id: operation.clone(),
            expected_epoch: epoch.to_owned(),
            model: Some(descriptor_to_proto(&model())),
            config: Some(config_to_proto(&ple)),
        })
        .await
        .unwrap();
    for _ in 0..100 {
        let query = proto::OperationQuery {
            operation_id: operation.clone(),
            expected_epoch: epoch.to_owned(),
        };
        if client.operation(query).await.unwrap().state == 3 {
            break;
        }
        tokio::time::sleep(std::time::Duration::from_millis(2)).await;
    }
}

/// The load is recorded once; the same operation with another config is refused.
async fn assert_load_is_deduplicated(
    client: &mut RuntimeClient,
    loads: &AtomicUsize,
    command: String,
    epoch: &str,
) {
    let load = proto::LoadRequest {
        operation_id: command,
        expected_epoch: epoch.to_owned(),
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
}

#[tokio::test(flavor = "current_thread")]
async fn runtime_rpc_load_dedup_preserves_mode_and_generation_order() {
    let (mut client, server, stop, task, loads, _, _) = fixture().await;
    let (epoch, handle) = load_fixture(&mut client).await;
    let command = recorded_operation_id(&server);
    assert_load_is_deduplicated(&mut client, &loads, command, &epoch).await;
    let mut stream = client
        .generate(request(&epoch, &handle, "normal"))
        .await
        .unwrap();
    assert_complete_generation(&read_frames(&mut stream).await);
    load_unqualified_mode(&mut client, &epoch).await;
    let current = client.snapshot().await.unwrap();
    assert!(current.model_ready);
    assert_eq!(current.loaded.unwrap().handle, handle);
    drop(stream);
    drop(client);
    drop(server);
    stop.send(()).unwrap();
    task.await.unwrap();
}
