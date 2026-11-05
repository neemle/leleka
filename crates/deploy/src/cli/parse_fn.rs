//! Moved out of the parent module by STRA-338: fn parse.

#[allow(unused_imports)]
use super::*;

pub fn parse(args: &[String], env: &Environment) -> Result<Command, String> {
    let Some((command, rest)) = args.split_first() else {
        return Ok(Command::Help);
    };
    match command.as_str() {
        "-h" | "--help" | "help" => Ok(Command::Help),
        "version" | "--version" | "-V" => Ok(Command::Version),
        "up" => up_options(rest, env).map(Command::Up),
        "preflight" => up_options(rest, env).map(Command::Preflight),
        "status" => up_options(rest, env).map(Command::Status),
        "down" => up_options(rest, env).map(Command::Down),
        "reconfigure" => reconfigure_command(rest, env),
        "verify" => up_options(rest, env).map(Command::Verify),
        "logs" => logs_command(rest, env),
        "report" => report_command(rest, env),
        "profiles" => match rest {
            [] => Ok(Command::Profiles(None)),
            [show, name] if show == "show" => Ok(Command::Profiles(Some(name.clone()))),
            _ => Err("usage: leleka profiles [show NAME]".into()),
        },
        "run" => {
            let flags = parse_flags(rest, &[("--config", true), ("--kar-fd", true)])?;
            let config = text(&flags, "--config").ok_or("leleka run needs --config FILE")?;
            Ok(Command::Run {
                config: PathBuf::from(config),
                kar_fd: flags
                    .get("--kar-fd")
                    .map(|_| number(&flags, "--kar-fd", 0u32))
                    .transpose()?,
            })
        }
        "service" => {
            let Some((action, rest)) = rest.split_first() else {
                return Err("usage: leleka service install|uninstall|status|start|stop".into());
            };
            let action = match action.as_str() {
                "install" => ServiceAction::Install,
                "uninstall" => ServiceAction::Uninstall,
                "status" => ServiceAction::Status,
                "start" => ServiceAction::Start,
                "stop" => ServiceAction::Stop,
                "hold" => ServiceAction::Hold,
                other => {
                    return Err(format!(
                        "unknown service action {other:?}; use install, uninstall, status, start or stop"
                    ));
                }
            };
            up_options(rest, env).map(|options| Command::Service(action, options))
        }
        "exec-inherit" => Ok(Command::ExecInherit(rest.to_vec())),
        "seal-exec" => Ok(Command::SealExec(rest.to_vec())),
        "seal-probe" => match rest {
            [file] if !file.starts_with("--") => Ok(Command::SealProbe(PathBuf::from(file))),
            _ => Err("usage: leleka seal-probe FILE".into()),
        },
        other => Err(format!("unknown command {other:?}; see `leleka --help`")),
    }
}
