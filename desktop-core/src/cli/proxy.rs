//! `node-proxy`: a loopback HTTP front for a remote node.
pub(crate) async fn run(
    listen: &str,
    address: &str,
    token_env: &str,
) -> Result<(), Box<dyn std::error::Error>> {
    let listen: std::net::SocketAddr = listen.parse()?;
    if !listen.ip().is_loopback() {
        return Err("proxy must bind loopback".into());
    }
    let token = std::env::var(token_env).map_err(|_| "missing node credential")?;
    let proxy = strata_desktop_core::node_proxy::Proxy::connect(address.parse()?, token).await?;
    let listener = tokio::net::TcpListener::bind(listen).await?;
    axum::serve(listener, proxy.router())
        .with_graceful_shutdown(async {
            let _ = tokio::signal::ctrl_c().await;
        })
        .await?;
    Ok(())
}
