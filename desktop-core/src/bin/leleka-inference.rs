//! Linux CUDA inference process. Operator-owned artifact paths never enter RPCs.
use leleka_runtime::backend::{NativeBackendConfig, spawn_backend};
use std::{net::SocketAddr, path::PathBuf};
use strata_desktop_core::runtime_rpc::RuntimeServer;

#[tokio::main(flavor = "current_thread")]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.as_slice() == ["--help"] {
        println!(
            "leleka-inference --listen IP:PORT --token-env NAME --shard0 PATH --shard1 PATH --gpu ORDINAL --gpu-budget BYTES --context-tokens COUNT"
        );
        return Ok(());
    }
    let [
        l,
        address,
        t,
        token_env,
        s0,
        shard0,
        s1,
        shard1,
        g,
        gpu,
        b,
        budget,
        c,
        context,
    ] = args.as_slice()
    else {
        return Err("invalid_inference_arguments".into());
    };
    if l != "--listen"
        || t != "--token-env"
        || s0 != "--shard0"
        || s1 != "--shard1"
        || g != "--gpu"
        || b != "--gpu-budget"
        || c != "--context-tokens"
    {
        return Err("invalid_inference_arguments".into());
    }
    let address: SocketAddr = address.parse().map_err(|_| "invalid_runtime_endpoint")?;
    if !address.ip().is_loopback() {
        return Err("loopback_required".into());
    }
    if token_env.is_empty()
        || !token_env
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'_')
    {
        return Err("invalid_token_environment_name".into());
    }
    let token = std::env::var(token_env).map_err(|_| "missing_runtime_credential")?;
    if !(32..=4096).contains(&token.len()) || !token.bytes().all(|b| (0x21..=0x7e).contains(&b)) {
        return Err("invalid_runtime_credential".into());
    }
    let config = NativeBackendConfig {
        shard0: PathBuf::from(shard0),
        shard1: PathBuf::from(shard1),
        gpu_device_ordinal: gpu.parse().map_err(|_| "invalid_gpu_ordinal")?,
        gpu_budget_bytes: budget.parse().map_err(|_| "invalid_gpu_budget")?,
        context_tokens: context.parse().map_err(|_| "invalid_context_bound")?,
    };
    let backend = spawn_backend(config).map_err(|_| "runtime_startup_failed")?;
    let server = RuntimeServer::new(backend, token.clone())?;
    let listener = tokio::net::TcpListener::bind(address).await?;
    // Transport starts closed for model admission. Loading is an explicit typed
    // lifecycle command; successful configuration parsing is never model ready.
    server
        .serve(listener, async {
            let _ = tokio::signal::ctrl_c().await;
        })
        .await?;
    Ok(())
}
