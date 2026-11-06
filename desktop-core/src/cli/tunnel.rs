//! `ssh-tunnel`: serves one SSH tunnel until interrupted (or, with `--stdio-lifetime`, until stdin closes).
use std::io::{BufRead, Read, Write};

type Failure = Box<dyn std::error::Error>;

pub(crate) async fn run(file: &str) -> Result<(), Failure> {
    let stdio_lifetime = file == "--stdio-lifetime";
    let config = if stdio_lifetime {
        read_bootstrap()?
    } else {
        super::read_json(file)?
    };
    let tunnel = strata_desktop_core::ssh_tunnel::Tunnel::bind(&config).await?;
    let closed = stdio_lifetime.then(super::stdin_closed);
    let endpoint = format!("http://{}", tunnel.address());
    println!(
        "{}",
        serde_json::json!({
            "schema_version": 1,
            "endpoint": endpoint,
            "transport": "ssh",
            "readiness": "requires_authenticated_node_handshake"
        })
    );
    std::io::stdout().flush()?;
    tunnel.serve(shutdown(closed)).await.map_err(Into::into)
}

/// One newline-terminated JSON line on stdin, at most 1 MiB.
fn read_bootstrap<T: serde::de::DeserializeOwned>() -> Result<T, Failure> {
    let mut line = Vec::new();
    std::io::stdin()
        .lock()
        .take(1024 * 1024 + 1)
        .read_until(b'\n', &mut line)?;
    if line.len() > 1024 * 1024 || line.last() != Some(&b'\n') {
        return Err("invalid tunnel bootstrap size or framing".into());
    }
    Ok(serde_json::from_slice(&line)?)
}

async fn shutdown(closed: Option<tokio::sync::oneshot::Receiver<()>>) {
    match closed {
        Some(closed_rx) => {
            tokio::select! { _ = closed_rx => {}, _ = tokio::signal::ctrl_c() => {} }
        }
        None => {
            let _ = tokio::signal::ctrl_c().await;
        }
    }
}
