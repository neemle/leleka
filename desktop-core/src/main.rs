mod cli;

use cli::read_json;
use std::env;
use strata_desktop_core::{gateway, hardware, planner, remote};

type Failure = Box<dyn std::error::Error>;

#[tokio::main(flavor = "current_thread")]
async fn main() -> Result<(), Failure> {
    let args: Vec<_> = env::args().skip(1).collect();
    if let [cmd, l, listen, n, address, t, token_env] = args.as_slice()
        && cmd == "node-proxy"
        && l == "--listen"
        && n == "--node"
        && t == "--token-env"
    {
        return cli::proxy::run(listen, address, token_env).await;
    }
    if let [cmd, file] = args.as_slice()
        && cmd == "ssh-tunnel"
    {
        return cli::tunnel::run(file).await;
    }
    if args.first().is_some_and(|s| s == "worker") {
        return cli::worker::run(&args[1..]).await;
    }
    if args.first().is_some_and(|s| s == "node") {
        return cli::node::serve(&args[1..]).await;
    }
    if let Some(value) = run_command(&args).await? {
        println!("{}", serde_json::to_string_pretty(&value)?);
    }
    Ok(())
}

const USAGE: &str = "usage: strata-desktop --help (hardware, plan, remote-inspect, gateway)";

/// The one-shot commands; `None` when the command printed its own output or has none.
async fn run_command(args: &[String]) -> Result<Option<serde_json::Value>, Failure> {
    match args {
        [cmd] => single_command(cmd).await,
        [cmd, file] => file_command(cmd, file).await,
        [cmd, file, flag, snapshot] if cmd == "plan" && flag == "--hardware" => Ok(Some(
            serde_json::to_value(planner::plan(&read_json(snapshot)?, &read_json(file)?)?)?,
        )),
        _ => Err(USAGE.into()),
    }
}

async fn single_command(cmd: &str) -> Result<Option<serde_json::Value>, Failure> {
    match cmd {
        "hardware" => Ok(Some(serde_json::to_value(hardware::inventory().await)?)),
        "--help" | "help" => {
            println!("{}", cli::HELP);
            Ok(None)
        }
        _ => Err(USAGE.into()),
    }
}

async fn file_command(cmd: &str, file: &str) -> Result<Option<serde_json::Value>, Failure> {
    use strata_desktop_core::{managed_worker::Profile, remote_install};
    let value = match cmd {
        "remote-install" => serde_json::to_value(remote_install::install(read_json(file)?).await?)?,
        "remote-activate" => {
            serde_json::to_value(remote_install::activate(read_json(file)?).await?)?
        }
        "validate-worker" => {
            let profile: Profile = read_json(file)?;
            profile.validate()?;
            return Ok(None);
        }
        "remote-inspect" => serde_json::to_value(remote::inspect(&read_json(file)?).await?)?,
        "gateway" => {
            gateway::serve(read_json(file)?).await?;
            return Ok(None);
        }
        "plan" => {
            let requirements = read_json(file)?;
            serde_json::to_value(planner::plan(&hardware::inventory().await, &requirements)?)?
        }
        _ => return Err(USAGE.into()),
    };
    Ok(Some(value))
}
