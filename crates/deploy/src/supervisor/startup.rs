//! Entry of `leleka run`: build the supervisor, seal the archive and run until a stop request.

use super::{
    AnyClock, BTreeMap, Failure, File, Flow, GATEWAY_TOKEN_ENV, Log, Options, Paths, Phase, RUNTIME_TOKEN_ENV,
    RunConfig, ServiceSupervisor, SocketAddr, VerifyStamps, open_log, parse_env_file, spawn_signal_task, unix_now,
    valid_token, watch,
};

pub async fn run(options: Options) -> i32 {
    match run_inner(options).await {
        Ok(()) => 0,
        Err(failure) => {
            eprintln!("leleka: {}", failure.message);
            failure.code
        }
    }
}

/// A failure of the setup before the service runs: exit code 2.
fn setup_failure(message: String) -> Failure {
    Failure { code: 2, message }
}

pub(super) async fn run_inner(options: Options) -> Result<(), Failure> {
    let config = RunConfig::read(&options.config).map_err(setup_failure)?;
    let paths = config.paths();
    create_directories(&paths)?;
    let env = read_environment(&paths)?;
    let api_key = read_api_key(&paths)?;
    check_binaries(&paths)?;
    let addresses = parse_addresses(&config)?;
    register_secrets(&api_key, &env);
    let log_file = open_log(&paths.logs().join("leleka.log"))
        .map_err(|e| setup_failure(format!("cannot open the log: {e}")))?;

    let (stop_tx, stop_rx) = watch::channel(false);
    spawn_signal_task(stop_tx, paths.run_dir());
    let mut supervisor = ServiceSupervisor::assemble(
        Assembly {
            config,
            paths,
            env,
            api_key,
            log_file,
            shutdown: stop_rx,
        },
        addresses,
    );
    supervisor.set_phase(Phase::Starting, "starting");
    let outcome = supervisor.drive(options.kar_fd).await;
    supervisor.conclude(outcome)
}

/// No log line of this process or of its children may ever contain the key or a token.
fn register_secrets(api_key: &str, env: &BTreeMap<String, String>) {
    leleka_obs::register_secret(api_key);
    for value in env.values() {
        leleka_obs::register_secret(value);
    }
}

fn create_directories(paths: &Paths) -> Result<(), Failure> {
    let stamps_dir = paths.engine_stamps();
    for dir in [
        paths.logs(),
        paths.run_dir(),
        paths.mtp_staging(),
        stamps_dir.clone(),
    ] {
        std::fs::create_dir_all(&dir)
            .map_err(|e| setup_failure(format!("cannot create {}: {e}", dir.display())))?;
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        for private in [paths.mtp_staging(), stamps_dir.clone()] {
            let _ = std::fs::set_permissions(private, std::fs::Permissions::from_mode(0o700));
        }
    }
    Ok(())
}

/// The environment file with the two service tokens, which must be valid and different.
fn read_environment(paths: &Paths) -> Result<BTreeMap<String, String>, Failure> {
    let env_text = std::fs::read_to_string(paths.env_file()).map_err(|e| {
        setup_failure(format!(
            "cannot read {}: {e}; run `leleka up`",
            paths.env_file().display()
        ))
    })?;
    let env = parse_env_file(&env_text);
    let (runtime_token, gateway_token) = (env.get(RUNTIME_TOKEN_ENV), env.get(GATEWAY_TOKEN_ENV));
    match (runtime_token, gateway_token) {
        (Some(a), Some(b)) if valid_token(a) && valid_token(b) && a != b => Ok(env),
        _ => Err(setup_failure(format!(
            concat!(
                "{} must define two different {RUNTIME_TOKEN_ENV}/{GATEWAY_TOKEN_ENV} ",
                "values of 32..4096 printable ASCII bytes"
            ),
            paths.env_file().display(),
            RUNTIME_TOKEN_ENV = RUNTIME_TOKEN_ENV,
            GATEWAY_TOKEN_ENV = GATEWAY_TOKEN_ENV
        ))),
    }
}

fn read_api_key(paths: &Paths) -> Result<String, Failure> {
    let text = std::fs::read_to_string(paths.api_key())
        .map_err(|e| setup_failure(format!("cannot read {}: {e}", paths.api_key().display())))?;
    Ok(text.trim_end_matches(['\r', '\n']).to_owned())
}

fn check_binaries(paths: &Paths) -> Result<(), Failure> {
    for name in [
        "leleka",
        "strata-next",
        "leleka-inference",
        "leleka-daemon",
        "leleka-cli",
    ] {
        if !paths.bin(name).is_file() {
            return Err(setup_failure(format!(
                "{} is missing; run `leleka up`",
                paths.bin(name).display()
            )));
        }
    }
    Ok(())
}

/// The API, engine and daemon addresses of the configuration.
fn parse_addresses(config: &RunConfig) -> Result<(SocketAddr, SocketAddr, SocketAddr), Failure> {
    let parse = |label: &str, text: &str| -> Result<SocketAddr, Failure> {
        text.parse()
            .map_err(|_| setup_failure(format!("ports.{label} is not an ip:port")))
    };
    Ok((
        crate::config::probe_address(&config.ports.api)
            .ok_or_else(|| setup_failure("ports.api is not an ip:port".into()))?,
        parse("engine", &config.ports.engine)?,
        parse("daemon", &config.ports.daemon)?,
    ))
}

/// What `run_inner` has read and opened for the supervisor.
struct Assembly {
    config: RunConfig,
    paths: Paths,
    env: BTreeMap<String, String>,
    api_key: String,
    log_file: File,
    shutdown: watch::Receiver<bool>,
}

impl ServiceSupervisor {
    fn assemble(parts: Assembly, addresses: (SocketAddr, SocketAddr, SocketAddr)) -> Self {
        ServiceSupervisor {
            clock: AnyClock::default(),
            status_path: parts.paths.status_file(),
            stamps: VerifyStamps::new(parts.paths.engine_stamps(), false),
            config: parts.config,
            paths: parts.paths,
            env: parts.env,
            api_key: parts.api_key,
            log: Log::new(parts.log_file),
            shutdown: parts.shutdown,
            archive: None,
            source_identity: None,
            archive_attested: false,
            archive_sparse_pin: None,
            api_addr: addresses.0,
            engine_addr: addresses.1,
            daemon_addr: addresses.2,
            engine_restarts: 0,
            pids: [None; 3],
            phase: Phase::Starting,
            message: String::new(),
            beats: 0,
            started_unix: unix_now(),
            restarts_total: 0,
            last_restart: None,
            health_note: "starting".into(),
        }
    }

    /// Record how the run ended: a stop is a success, a failure is logged and shown as the final phase.
    fn conclude(&mut self, outcome: Result<(), Flow>) -> Result<(), Failure> {
        let result = match outcome {
            Ok(()) | Err(Flow::Stopped) => Ok(()),
            Err(Flow::Fatal(failure)) => {
                self.log.event(
                    leleka_obs::Level::Error,
                    "fatal",
                    &[
                        ("code", failure.code.into()),
                        ("msg", format!("fatal: {}", failure.message).as_str().into()),
                    ],
                );
                self.set_phase(Phase::Failed, &failure.message);
                Err(failure)
            }
        };
        if result.is_ok() {
            self.set_phase(Phase::Stopped, "stopped");
        }
        result
    }
}

#[cfg(windows)]
pub(super) fn leleka_libc_shim_dll_dirs_env() -> &'static str {
    "LELEKA_DLL_DIRS"
}
