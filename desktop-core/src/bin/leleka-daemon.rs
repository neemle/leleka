//! Local OpenAI gateway for an explicit set of authenticated gRPC runtimes.
use std::path::Path;
use strata_desktop_core::runtime_gateway::{Config, Registry};

#[tokio::main(flavor = "current_thread")]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.as_slice() == ["--help"] {
        println!("leleka-daemon --config PATH");
        return Ok(());
    }
    let [flag, path] = args.as_slice() else {
        return Err("invalid_daemon_arguments".into());
    };
    if flag != "--config" {
        return Err("invalid_daemon_arguments".into());
    }
    let config = Config::read(Path::new(path))?;
    let listener = tokio::net::TcpListener::bind(config.listen).await?;
    let registry = Registry::new(config)?;
    let monitor = spawn_monitor(registry.clone());
    let result = serve_until_stopped(listener, &registry).await;
    monitor.abort();
    let _ = monitor.await;
    result?;
    Ok(())
}

/// Refresh the runtimes every five seconds until aborted.
fn spawn_monitor(monitor: Registry) -> tokio::task::JoinHandle<()> {
    tokio::spawn(async move {
        let mut interval = tokio::time::interval(std::time::Duration::from_secs(5));
        interval.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
        loop {
            interval.tick().await;
            monitor.refresh().await;
        }
    })
}

/// Serve until the stop signal, then give the open streams ten seconds to drain.
async fn serve_until_stopped(
    listener: tokio::net::TcpListener,
    registry: &Registry,
) -> std::io::Result<()> {
    let (stop, stopped) = tokio::sync::oneshot::channel();
    let serving = axum::serve(listener, registry.router()).with_graceful_shutdown(async {
        let _ = stopped.await;
    });
    let serving = std::future::IntoFuture::into_future(serving);
    tokio::pin!(serving);
    tokio::select! {
        result = &mut serving => result,
        _ = stop_signal() => {
            let _ = stop.send(());
            // Dropping the bounded grace future closes stalled streams; their
            // RuntimeGeneration drop path requests cancellation without replay.
            match tokio::time::timeout(std::time::Duration::from_secs(10), &mut serving).await {
                Ok(result) => result,
                Err(_) => Ok(()),
            }
        }
    }
}

// Ctrl-C everywhere; on Windows also Ctrl-Break, which is how `leleka run` asks a child (they run in their own process
/// groups, where Ctrl-C is not delivered) to drain and stop.
async fn stop_signal() {
    #[cfg(windows)]
    if let Ok(mut break_signal) = tokio::signal::windows::ctrl_break() {
        tokio::select! {
            _ = tokio::signal::ctrl_c() => {}
            _ = break_signal.recv() => {}
        }
        return;
    }
    let _ = tokio::signal::ctrl_c().await;
}
