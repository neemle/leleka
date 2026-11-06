//! `control-plane/examples/cp_replay/main.rs` with the real gRPC hop: the instant engine sits behind the real
//! `RuntimeServer` and the control plane reaches it through `GrpcBackend` (snapshot RPC, a ~600 KB prompt string over
//! HTTP/2, the event stream back), so the gap between the in-process and the gRPC run is the contract's transport and
//! server-side handling, not the engine.
//!
//! ```text
//! cargo run --release -p strata-desktop-core --example cp_replay_grpc -- TOKENIZER_DIR SESSION.json [same options]
//! ```
#[path = "../../control-plane/examples/cp_replay/main.rs"]
#[allow(dead_code)]
mod replay;

use std::sync::Arc;

use leleka_backend_api as api;
use leleka_runtime_client::{
    backend::GrpcBackend,
    client::RuntimeClient,
    convert::{config_to_proto, descriptor_to_proto},
    proto,
};
use replay::{EngineMarks, InstantBackend};
use strata_desktop_core::runtime_rpc::RuntimeServer;

/// What `leleka-cli load` does: one Load RPC for the current epoch, then wait for readiness.
async fn load_the_model(address: std::net::SocketAddr, token: String) {
    let mut client = RuntimeClient::connect(address, token).await.unwrap();
    let epoch = client.snapshot().await.unwrap().epoch;
    client
        .load(proto::LoadRequest {
            operation_id: uuid_like(),
            expected_epoch: epoch,
            model: Some(descriptor_to_proto(
                &api::scripted::ScriptedEngine::fixture_descriptor(),
            )),
            config: Some(config_to_proto(&api::RuntimeConfig {
                load_config_version: api::LOAD_CONFIG_VERSION,
                inference_mode: api::InferenceMode::Native,
                gpu_memory_limit_bytes: None,
                allow_experimental: false,
            })),
        })
        .await
        .unwrap();
    while !client.snapshot().await.unwrap().model_ready {
        tokio::time::sleep(std::time::Duration::from_millis(10)).await;
    }
}

async fn grpc_backend(marks: Arc<EngineMarks>) -> Box<dyn api::Backend> {
    let token = format!(
        "fixture-runtime-credential-{:x}",
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    );
    let server =
        RuntimeServer::new(Box::new(InstantBackend::new(marks)), token.clone()).expect("server");
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let address = listener.local_addr().unwrap();
    tokio::spawn(async move {
        let _ = server.serve(listener, std::future::pending::<()>()).await;
    });
    load_the_model(address, token.clone()).await;
    Box::new(GrpcBackend::new(
        tokio::runtime::Handle::current(),
        address,
        token,
    ))
}

fn uuid_like() -> String {
    let n = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    format!(
        "{:08x}-0000-4000-8000-{:012x}",
        (n >> 32) as u32,
        n & 0xffff_ffff_ffff
    )
}

#[tokio::main]
async fn main() {
    replay::run(std::env::args().collect(), grpc_backend).await;
}
