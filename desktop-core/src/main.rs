use std::{env, fs::File, io::Read};
use strata_desktop_core::{gateway, hardware, node, planner, remote};

fn read_json<T: serde::de::DeserializeOwned>(path: &str) -> Result<T, Box<dyn std::error::Error>> {
    let mut data = Vec::new();
    File::open(path)?
        .take(1024 * 1024 + 1)
        .read_to_end(&mut data)?;
    if data.len() > 1024 * 1024 {
        return Err("input JSON exceeds 1 MiB".into());
    }
    Ok(serde_json::from_slice(&data)?)
}

#[tokio::main(flavor = "current_thread")]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<_> = env::args().skip(1).collect();
    if let [cmd, l, listen, n, address, t, token_env] = args.as_slice()
        && cmd == "node-proxy"
        && l == "--listen"
        && n == "--node"
        && t == "--token-env"
    {
        let listen: std::net::SocketAddr = listen.parse()?;
        if !listen.ip().is_loopback() {
            return Err("proxy must bind loopback".into());
        }
        let token = std::env::var(token_env).map_err(|_| "missing node credential")?;
        let proxy =
            strata_desktop_core::node_proxy::Proxy::connect(address.parse()?, token).await?;
        let listener = tokio::net::TcpListener::bind(listen).await?;
        axum::serve(listener, proxy.router())
            .with_graceful_shutdown(async {
                let _ = tokio::signal::ctrl_c().await;
            })
            .await?;
        return Ok(());
    }
    if let [cmd, file] = args.as_slice()
        && cmd == "ssh-tunnel"
    {
        let stdio_lifetime = file == "--stdio-lifetime";
        let config = if stdio_lifetime {
            use std::io::BufRead;
            let mut line = Vec::new();
            std::io::stdin()
                .lock()
                .take(1024 * 1024 + 1)
                .read_until(b'\n', &mut line)?;
            if line.len() > 1024 * 1024 || line.last() != Some(&b'\n') {
                return Err("invalid tunnel bootstrap size or framing".into());
            }
            serde_json::from_slice(&line)?
        } else {
            read_json(file)?
        };
        let tunnel = strata_desktop_core::ssh_tunnel::Tunnel::bind(&config).await?;
        let (closed_tx, closed_rx) = tokio::sync::oneshot::channel();
        if stdio_lifetime {
            std::thread::spawn(move || {
                let mut byte = [0];
                while std::io::stdin().read(&mut byte).is_ok_and(|n| n > 0) {}
                let _ = closed_tx.send(());
            });
        }
        println!(
            "{}",
            serde_json::json!({"schema_version":1,"endpoint":format!("http://{}",tunnel.address()),"transport":"ssh","readiness":"requires_authenticated_node_handshake"})
        );
        use std::io::Write;
        std::io::stdout().flush()?;
        return tunnel
            .serve(async move {
                if stdio_lifetime {
                    tokio::select! { _ = closed_rx => {}, _ = tokio::signal::ctrl_c() => {} }
                } else {
                    let _ = tokio::signal::ctrl_c().await;
                }
            })
            .await
            .map_err(Into::into);
    }
    if args.first().is_some_and(|s| s == "worker") {
        return worker(&args[1..]).await;
    }
    if args.first().is_some_and(|s| s == "node") {
        return serve_node(&args[1..]).await;
    }
    let value = match args.as_slice() {
        [cmd, file] if cmd == "remote-install" => serde_json::to_value(
            strata_desktop_core::remote_install::install(read_json(file)?).await?,
        )?,
        [cmd, file] if cmd == "remote-activate" => serde_json::to_value(
            strata_desktop_core::remote_install::activate(read_json(file)?).await?,
        )?,
        [cmd, file] if cmd == "validate-worker" => {
            let profile: strata_desktop_core::managed_worker::Profile = read_json(file)?;
            profile.validate()?;
            return Ok(());
        }
        [cmd, file] if cmd == "remote-inspect" => {
            serde_json::to_value(remote::inspect(&read_json(file)?).await?)?
        }
        [cmd, file] if cmd == "gateway" => {
            gateway::serve(read_json(file)?).await?;
            return Ok(());
        }
        [cmd] if cmd == "hardware" => serde_json::to_value(hardware::inventory().await)?,
        [cmd, file] if cmd == "plan" => {
            let r = read_json(file)?;
            serde_json::to_value(planner::plan(&hardware::inventory().await, &r)?)?
        }
        [cmd, file, flag, snapshot] if cmd == "plan" && flag == "--hardware" => {
            serde_json::to_value(planner::plan(&read_json(snapshot)?, &read_json(file)?)?)?
        }
        [cmd] if cmd == "--help" || cmd == "help" => {
            println!(
                "strata-desktop hardware\nstrata-desktop plan REQUIREMENTS.json [--hardware SNAPSHOT.json]\nstrata-desktop remote-inspect SSH_PROFILE.json\nstrata-desktop ssh-tunnel TUNNEL_PROFILE.json\nstrata-desktop remote-install INSTALL.json\nstrata-desktop remote-activate ACTIVATION.json\nstrata-desktop validate-worker WORKER.json\nstrata-desktop gateway POOL.json\nstrata-desktop node --listen 127.0.0.1:0 --token-env ENV [--pool POOL.json | --worker-profile FILE [--journal PRIVATE_PATH] | --stdio-lifetime]\nstrata-desktop node-proxy --listen 127.0.0.1:18765 --node 127.0.0.1:18766 --token-env ENV\nstrata-desktop worker --node 127.0.0.1:18766 --token-env ENV status|start UUID|stop UUID|operation UUID\nInventory and planning are read-only. Gateway serves configured loopback workers; it does not start or replace models."
            );
            return Ok(());
        }
        _ => {
            return Err(
                "usage: strata-desktop --help (hardware, plan, remote-inspect, gateway)".into(),
            );
        }
    };
    println!("{}", serde_json::to_string_pretty(&value)?);
    Ok(())
}

async fn serve_node(args: &[String]) -> Result<(), Box<dyn std::error::Error>> {
    use std::io::Write;
    let (address, token_env, mode) = match args {
        [a, address, t, token_env, rest @ ..] if a == "--listen" && t == "--token-env" => {
            (address, token_env, rest)
        }
        _ => return Err(
            "usage: node --listen LOOPBACK:PORT --token-env ENV [--pool FILE | --worker-profile FILE [--journal PRIVATE_PATH] | --stdio-lifetime]"
                .into(),
        ),
    };
    let address: std::net::SocketAddr = address.parse()?;
    if !address.ip().is_loopback() {
        return Err("node must bind loopback".into());
    }
    if token_env.is_empty()
        || !token_env
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'_')
    {
        return Err("invalid credential variable name".into());
    }
    let token = std::env::var(token_env).map_err(|_| "missing node credential")?;
    let mut profile = None;
    let mut journal = None;
    let (gateway, stdio_lifetime) = match mode {
        [p, file, j, path] if p == "--worker-profile" && j == "--journal" => {
            profile = Some(read_json(file)?);
            journal = Some(std::path::Path::new(path));
            (None, false)
        }
        [p, file] if p == "--worker-profile" => {
            profile = Some(read_json(file)?);
            (None, false)
        }
        [] => (None, false),
        [s] if s == "--stdio-lifetime" => (None, true),
        [p, file] if p == "--pool" => (
            Some(gateway::Gateway::with_token(
                read_json(file)?,
                token.clone(),
            )?),
            false,
        ),
        _ => return Err("invalid node mode; stdio lifetime cannot own inference".into()),
    };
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
    let (closed_tx, closed_rx) = tokio::sync::oneshot::channel();
    if stdio_lifetime {
        std::thread::spawn(move || {
            let mut b = [0; 1];
            while std::io::stdin().read(&mut b).is_ok_and(|n| n > 0) {}
            let _ = closed_tx.send(());
        });
    }
    agent
        .serve(listener, async move {
            if stdio_lifetime {
                let _ = closed_rx.await;
            } else {
                let _ = tokio::signal::ctrl_c().await;
            }
        })
        .await
}

async fn worker(args: &[String]) -> Result<(), Box<dyn std::error::Error>> {
    use node::proto::*;
    let [n, address, t, env, action, rest @ ..] = args else {
        return Err("worker --node LOOPBACK:PORT --token-env ENV status|start UUID|stop UUID|operation UUID".into());
    };
    if n != "--node" || t != "--token-env" {
        return Err("invalid worker options".into());
    }
    let token = std::env::var(env).map_err(|_| "missing node credential")?;
    let mut client = node::connect(address.parse()?).await?;
    let value = match (action.as_str(), rest) {
        ("status", []) => {
            let s = client
                .worker_status(worker_request(Empty {}, &token)?)
                .await?
                .into_inner();
            serde_json::json!({"profile_id":s.profile_id,"model":s.model,"phase":s.phase,"pid":s.pid,"reason":s.reason})
        }
        ("start" | "stop", [id]) => {
            let epoch = client
                .handshake(worker_request(
                    Hello {
                        protocol_version: 1,
                    },
                    &token,
                )?)
                .await?
                .into_inner()
                .agent_epoch;
            let s = client
                .control_worker(worker_request(
                    WorkerCommand {
                        operation_id: id.clone(),
                        expected_epoch: epoch,
                        action: if action == "start" { 1 } else { 2 },
                        drain_timeout_ms: if action == "stop" { 30000 } else { 0 },
                    },
                    &token,
                )?)
                .await?
                .into_inner();
            serde_json::json!({"operation_id":s.operation_id,"status":s.status,"reason":s.reason})
        }
        ("operation", [id]) => {
            let s = client
                .operation_status(worker_request(
                    OperationQuery {
                        operation_id: id.clone(),
                    },
                    &token,
                )?)
                .await?
                .into_inner();
            serde_json::json!({"operation_id":s.operation_id,"status":s.status,"reason":s.reason})
        }
        _ => {
            return Err(
                "invalid worker action; supply a stable operation UUID for commands".into(),
            );
        }
    };
    println!("{}", serde_json::to_string(&value)?);
    Ok(())
}

fn worker_request<T>(message: T, token: &str) -> Result<tonic::Request<T>, tonic::Status> {
    let mut request = node::authorized(message, token)?;
    request.set_timeout(std::time::Duration::from_secs(5));
    Ok(request)
}
