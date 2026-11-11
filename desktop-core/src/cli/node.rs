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
    let (address, token_env, mode) = split_listen_args(args)?;
    let address = loopback_address(address)?;
    check_credential_name(token_env)?;
    let token = std::env::var(token_env).map_err(|_| "missing node credential")?;
    let mode = parse_mode(mode, &token)?;
    let stdio_lifetime = mode.stdio_lifetime;
    let agent = build_agent(token, mode)?;
    let listener = tokio::net::TcpListener::bind(address).await?;
    announce_endpoint(&listener)?;
    let closed = stdio_lifetime.then(super::stdin_closed);
    agent.serve(listener, shutdown(closed)).await
}

/// `--listen ADDRESS --token-env ENV` followed by the mode arguments.
fn split_listen_args(args: &[String]) -> Result<(&String, &String, &[String]), Failure> {
    match args {
        [a, address, t, token_env, rest @ ..] if a == "--listen" && t == "--token-env" => {
            Ok((address, token_env, rest))
        }
        _ => Err(USAGE.into()),
    }
}

fn loopback_address(address: &str) -> Result<std::net::SocketAddr, Failure> {
    let address: std::net::SocketAddr = address.parse()?;
    if !address.ip().is_loopback() {
        return Err("node must bind loopback".into());
    }
    Ok(address)
}

fn build_agent(token: String, mode: Mode<'_>) -> Result<node::Agent, Failure> {
    let Mode {
        profile,
        journal,
        gateway,
        ..
    } = mode;
    Ok(if let Some(profile) = profile {
        node::Agent::managed_journal(token, profile, journal)?
    } else {
        node::Agent::new(token, gateway)?
    })
}

fn announce_endpoint(listener: &tokio::net::TcpListener) -> Result<(), Failure> {
    println!(
        "{}",
        serde_json::json!({"schema_version":1,"endpoint":format!("http://{}",listener.local_addr()?)})
    );
    std::io::stdout().flush()?;
    Ok(())
}

fn check_credential_name(name: &str) -> Result<(), Failure> {
    if name.is_empty() || !name.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_') {
        return Err("invalid credential variable name".into());
    }
    Ok(())
}

const INVALID_MODE: &str = "invalid node mode; stdio lifetime cannot own inference";

fn parse_mode<'a>(mode: &'a [String], token: &str) -> Result<Mode<'a>, Failure> {
    match mode {
        [] => Ok(Mode::none()),
        [p, rest @ ..] if p == "--worker-profile" => worker_arguments(rest),
        [s] if s == "--stdio-lifetime" => Ok(Mode {
            stdio_lifetime: true,
            ..Mode::none()
        }),
        [p, file] if p == "--pool" => pool_mode(file, token),
        _ => Err(INVALID_MODE.into()),
    }
}

/// `FILE [--journal PATH]` after `--worker-profile`.
fn worker_arguments(rest: &[String]) -> Result<Mode<'_>, Failure> {
    match rest {
        [file] => worker_mode(file, None),
        [file, j, path] if j == "--journal" => worker_mode(file, Some(std::path::Path::new(path))),
        _ => Err(INVALID_MODE.into()),
    }
}

fn worker_mode<'a>(file: &str, journal: Option<&'a std::path::Path>) -> Result<Mode<'a>, Failure> {
    Ok(Mode {
        profile: Some(super::read_json(file)?),
        journal,
        ..Mode::none()
    })
}

fn pool_mode<'a>(file: &str, token: &str) -> Result<Mode<'a>, Failure> {
    let pool = super::read_json(file)?;
    Ok(Mode {
        gateway: Some(gateway::Gateway::with_token(pool, token.to_string())?),
        ..Mode::none()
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
