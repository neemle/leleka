//! Entry of `leleka run`: build the supervisor, seal the archive and run until a stop request.

#[allow(unused_imports)]
use super::*;

pub async fn run(options: Options) -> i32 {
    match run_inner(options).await {
        Ok(()) => 0,
        Err(failure) => {
            eprintln!("leleka: {}", failure.message);
            failure.code
        }
    }
}

pub(super) async fn run_inner(options: Options) -> Result<(), Failure> {
    let config =
        RunConfig::read(&options.config).map_err(|message| Failure { code: 2, message })?;
    let paths = config.paths();
    let stamps_dir = paths.engine_stamps();
    for dir in [
        paths.logs(),
        paths.run_dir(),
        paths.mtp_staging(),
        stamps_dir.clone(),
    ] {
        std::fs::create_dir_all(&dir).map_err(|e| Failure {
            code: 2,
            message: format!("cannot create {}: {e}", dir.display()),
        })?;
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        for private in [paths.mtp_staging(), stamps_dir.clone()] {
            let _ = std::fs::set_permissions(private, std::fs::Permissions::from_mode(0o700));
        }
    }
    let env_text = std::fs::read_to_string(paths.env_file()).map_err(|e| Failure {
        code: 2,
        message: format!(
            "cannot read {}: {e}; run `leleka up`",
            paths.env_file().display()
        ),
    })?;
    let env = parse_env_file(&env_text);
    let (runtime_token, gateway_token) = (env.get(RUNTIME_TOKEN_ENV), env.get(GATEWAY_TOKEN_ENV));
    match (runtime_token, gateway_token) {
        (Some(a), Some(b)) if valid_token(a) && valid_token(b) && a != b => {}
        _ => {
            return Err(Failure {
                code: 2,
                message: format!(
                    "{} must define two different {RUNTIME_TOKEN_ENV}/{GATEWAY_TOKEN_ENV} values of 32..4096 printable ASCII bytes",
                    paths.env_file().display()
                ),
            });
        }
    }
    let api_key = std::fs::read_to_string(paths.api_key())
        .map_err(|e| Failure {
            code: 2,
            message: format!("cannot read {}: {e}", paths.api_key().display()),
        })?
        .trim_end_matches(['\r', '\n'])
        .to_owned();
    for name in [
        "leleka",
        "strata-next",
        "leleka-inference",
        "leleka-daemon",
        "leleka-cli",
    ] {
        if !paths.bin(name).is_file() {
            return Err(Failure {
                code: 2,
                message: format!("{} is missing; run `leleka up`", paths.bin(name).display()),
            });
        }
    }
    let parse = |label: &str, text: &str| -> Result<SocketAddr, Failure> {
        text.parse().map_err(|_| Failure {
            code: 2,
            message: format!("ports.{label} is not an ip:port"),
        })
    };
    let (api_addr, engine_addr, daemon_addr) = (
        crate::config::probe_address(&config.ports.api).ok_or(Failure {
            code: 2,
            message: "ports.api is not an ip:port".into(),
        })?,
        parse("engine", &config.ports.engine)?,
        parse("daemon", &config.ports.daemon)?,
    );
    // No log line of this process or of its children may ever contain the key or a token.
    leleka_obs::register_secret(&api_key);
    for value in env.values() {
        leleka_obs::register_secret(value);
    }
    let log_file = open_log(&paths.logs().join("leleka.log")).map_err(|e| Failure {
        code: 2,
        message: format!("cannot open the log: {e}"),
    })?;

    let (stop_tx, stop_rx) = watch::channel(false);
    spawn_signal_task(stop_tx, paths.run_dir());
    let mut supervisor = Supervisor {
        status_path: paths.status_file(),
        config,
        paths,
        env,
        api_key,
        log: Log {
            file: std::sync::Mutex::new(log_file),
        },
        shutdown: stop_rx,
        archive: None,
        source_identity: None,
        archive_attested: false,
        archive_sparse_pin: None,
        stamps: VerifyStamps::new(stamps_dir, false),
        api_addr,
        engine_addr,
        daemon_addr,
        engine_restarts: 0,
        pids: [None; 3],
        phase: Phase::Starting,
        message: String::new(),
        beats: 0,
        started_unix: unix_now(),
        restarts_total: 0,
        last_restart: None,
        health_note: "starting".into(),
    };
    supervisor.set_phase(Phase::Starting, "starting");
    let outcome = supervisor.drive(options.kar_fd).await;
    let result = match outcome {
        Ok(()) | Err(Flow::Stopped) => Ok(()),
        Err(Flow::Fatal(failure)) => {
            supervisor.log.event(
                leleka_obs::Level::Error,
                "fatal",
                &[
                    ("code", failure.code.into()),
                    ("msg", format!("fatal: {}", failure.message).as_str().into()),
                ],
            );
            supervisor.set_phase(Phase::Failed, &failure.message);
            Err(failure)
        }
    };
    if result.is_ok() {
        supervisor.set_phase(Phase::Stopped, "stopped");
    }
    result
}

#[cfg(windows)]
pub(super) fn leleka_libc_shim_dll_dirs_env() -> &'static str {
    "LELEKA_DLL_DIRS"
}
