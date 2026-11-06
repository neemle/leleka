//! `node`: serves a node agent on a loopback address.
use std::io::Write;
use strata_desktop_core::{gateway, managed_worker::Profile, node};

type Failure = Box<dyn std::error::Error>;

const USAGE: &str = concat!(
    "usage: node --listen LOOPBACK:PORT --token-env ENV [--pool FILE | --worker-profile FILE ",
    "[--journal PRIVATE_PATH] | --stdio-lifetime]"
);

/// What the node serves: a managed worker (with an optional journal), a gateway pool or nothing.
struct Mode<'a> {
    profile: Option<Profile>,
    journal: Option<&'a std::path::Path>,
    gateway: Option<gateway::Gateway>,
    stdio_lifetime: bool,
}

impl Mode<'_> {
    fn none() -> Self {
        Mode {
            profile: None,
            journal: None,
            gateway: None,
            stdio_lifetime: false,
        }
    }
}

pub(crate) async fn serve(args: &[String]) -> Result<(), Failure> {
    let (address, token_env, mode) = match args {
        [a, address, t, token_env, rest @ ..] if a == "--listen" && t == "--token-env" => {
            (address, token_env, rest)
        }
        _ => return Err(USAGE.into()),
    };
    let address: std::net::SocketAddr = address.parse()?;
    if !address.ip().is_loopback() {
        return Err("node must bind loopback".into());
    }
    check_credential_name(token_env)?;
    let token = std::env::var(token_env).map_err(|_| "missing node credential")?;
    let Mode {
        profile,
        journal,
        gateway,
        stdio_lifetime,
    } = parse_mode(mode, &token)?;
    let agent = if let Some(profile) = profile {
        node::Agent::managed_journal(token, profile, journal)?
    } else {
        node::Agent::new(token, gateway)?
    };
    let listener = tokio::net::TcpListener::bind(address).await?;
    println!(
        "{}",
        serde_json::json!({"schema_version":1,"endpoint":format!("http://{}",listener.local_addr()?)})
    );
    std::io::stdout().flush()?;
    let closed = stdio_lifetime.then(super::stdin_closed);
    agent.serve(listener, shutdown(closed)).await
}

fn check_credential_name(name: &str) -> Result<(), Failure> {
    if name.is_empty() || !name.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_') {
        return Err("invalid credential variable name".into());
    }
    Ok(())
}

fn parse_mode<'a>(mode: &'a [String], token: &str) -> Result<Mode<'a>, Failure> {
    Ok(match mode {
        [p, file, j, path] if p == "--worker-profile" && j == "--journal" => Mode {
            profile: Some(super::read_json(file)?),
            journal: Some(std::path::Path::new(path)),
            ..Mode::none()
        },
        [p, file] if p == "--worker-profile" => Mode {
            profile: Some(super::read_json(file)?),
            ..Mode::none()
        },
        [] => Mode::none(),
        [s] if s == "--stdio-lifetime" => Mode {
            stdio_lifetime: true,
            ..Mode::none()
        },
        [p, file] if p == "--pool" => Mode {
            gateway: Some(gateway::Gateway::with_token(
                super::read_json(file)?,
                token.to_string(),
            )?),
            ..Mode::none()
        },
        _ => return Err("invalid node mode; stdio lifetime cannot own inference".into()),
    })
}

async fn shutdown(closed: Option<tokio::sync::oneshot::Receiver<()>>) {
    match closed {
        Some(closed_rx) => {
            let _ = closed_rx.await;
        }
        None => {
            let _ = tokio::signal::ctrl_c().await;
        }
    }
}
