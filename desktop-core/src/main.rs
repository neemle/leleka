mod cli;

use cli::read_json;
use std::env;
use strata_desktop_core::{gateway, hardware, planner, remote};

type Failure = Box<dyn std::error::Error>;

#[tokio::main(flavor = "current_thread")]
async fn main() -> Result<(), Failure> {
    let args: Vec<_> = env::args().skip(1).collect();
    if let Some(result) = long_running_command(&args).await {
        return result;
    }
    if let Some(value) = run_command(&args).await? {
        println!("{}", serde_json::to_string_pretty(&value)?);
    }
    Ok(())
}

/// The commands that serve until they are stopped (proxy, tunnel, worker query, node); `None` for any other command.
async fn long_running_command(args: &[String]) -> Option<Result<(), Failure>> {
    if let [cmd, l, listen, n, address, t, token_env] = args
        && cmd == "node-proxy"
        && l == "--listen"
        && n == "--node"
        && t == "--token-env"
    {
        return Some(cli::proxy::run(listen, address, token_env).await);
    }
    if let [cmd, file] = args
        && cmd == "ssh-tunnel"
    {
        return Some(cli::tunnel::run(file).await);
    }
    if args.first().is_some_and(|s| s == "worker") {
        return Some(cli::worker::run(&args[1..]).await);
    }
    if args.first().is_some_and(|s| s == "node") {
        return Some(cli::node::serve(&args[1..]).await);
    }
    None
}

const USAGE: &str = "usage: strata-desktop --help (hardware, plan, remote-inspect, gateway)";

/// The one-shot commands; `None` when the command printed its own output or has none.
async fn run_command(args: &[String]) -> Output {
    match args {
        [cmd] => single_command(cmd).await,
        [cmd, file] => file_command(cmd, file).await,
        [cmd, file, flag, snapshot] if cmd == "plan" && flag == "--hardware" => Ok(Some(
            serde_json::to_value(planner::plan(&read_json(snapshot)?, &read_json(file)?)?)?,
        )),
        _ => Err(USAGE.into()),
    }
}

async fn single_command(cmd: &str) -> Output {
    match cmd {
        "hardware" => Ok(Some(serde_json::to_value(hardware::inventory().await)?)),
        "--help" | "help" => {
            println!("{}", cli::HELP);
            Ok(None)
        }
        _ => Err(USAGE.into()),
    }
}

type Output = Result<Option<serde_json::Value>, Failure>;

async fn file_command(cmd: &str, file: &str) -> Output {
    match cmd {
        "remote-install" => remote_install_command(file).await,
        "remote-activate" => remote_activate_command(file).await,
        "validate-worker" => validate_worker_command(file),
        "remote-inspect" => remote_inspect_command(file).await,
        "gateway" => gateway_command(file).await,
        "plan" => plan_command(file).await,
        _ => Err(USAGE.into()),
    }
}

async fn remote_install_command(file: &str) -> Output {
    let report = strata_desktop_core::remote_install::install(read_json(file)?).await?;
    Ok(Some(serde_json::to_value(report)?))
}

async fn remote_activate_command(file: &str) -> Output {
    let report = strata_desktop_core::remote_install::activate(read_json(file)?).await?;
    Ok(Some(serde_json::to_value(report)?))
}

fn validate_worker_command(file: &str) -> Output {
    let profile: strata_desktop_core::managed_worker::Profile = read_json(file)?;
    profile.validate()?;
    Ok(None)
}

async fn remote_inspect_command(file: &str) -> Output {
    Ok(Some(serde_json::to_value(
        remote::inspect(&read_json(file)?).await?,
    )?))
}

async fn gateway_command(file: &str) -> Output {
    gateway::serve(read_json(file)?).await?;
    Ok(None)
}

async fn plan_command(file: &str) -> Output {
    let requirements = read_json(file)?;
    let plan = planner::plan(&hardware::inventory().await, &requirements)?;
    Ok(Some(serde_json::to_value(plan)?))
}
