//! A session with the WSL bridge: routing a command, forwarding it and announcing readiness.

use super::{
    Bridge, BridgeState, Duration, PathBuf, ProbeRequest, Session, Value, down, effective_wsl_memory, is_drvfs,
    linux_to_unc, local_app_data, note, open_session, parse_wslconfig, probe, probe_ready_with_key, reconfigure,
    status, wslconfig_advice,
};

impl Session {
    pub(super) fn state_dir(&self) -> String {
        self.forwarded
            .state_dir
            .clone()
            .or_else(|| self.saved.as_ref().map(|s| s.state_dir.clone()))
            .unwrap_or_else(|| format!("{}/.local/state/leleka", self.home))
    }

    /// The API address: the engine's own `leleka.json` when readable, else the saved one, else the flag or the default.
    pub(super) fn api(&self, state_dir: &str) -> String {
        self.bridge
            .read_file(&format!("{state_dir}/leleka.json"))
            .and_then(|text| serde_json::from_str::<Value>(&text).ok())
            .and_then(|doc| doc["ports"]["api"].as_str().map(str::to_owned))
            .or_else(|| self.saved.as_ref().map(|s| s.api.clone()))
            .unwrap_or_else(|| format!("127.0.0.1:{}", self.forwarded.api_port.unwrap_or(8081)))
    }

    pub(super) fn key_unc(&self, state_dir: &str) -> String {
        linux_to_unc(&self.bridge.distro, &format!("{state_dir}/api-key"))
    }
}

pub(super) async fn wsl_route(command: &str, args: &[String]) -> i32 {
    match command {
        "up" | "preflight" | "verify" | "logs" | "report" => forward(command, args).await,
        "status" => status(args).await,
        "reconfigure" => reconfigure(args).await,
        "down" => down(args).await,
        _ => unreachable!("dispatch filters the commands"),
    }
}

/// Windows view of the memory the WSL2 VM gets, from `%UserProfile%\.wslconfig`.
pub(super) fn wslconfig_note(wanted_gib: u32) -> Option<String> {
    let host_total = probe(&ProbeRequest::default()).memory.total;
    if host_total == 0 {
        return None;
    }
    let text = std::env::var_os("USERPROFILE")
        .map(|home| PathBuf::from(home).join(".wslconfig"))
        .and_then(|path| std::fs::read_to_string(path).ok())
        .unwrap_or_default();
    wslconfig_advice(&parse_wslconfig(&text), host_total, wanted_gib)
}

pub(super) async fn forward(command: &str, args: &[String]) -> i32 {
    let session = match open_session(args, true) {
        Ok(session) => session,
        Err(message) => {
            note(&message);
            return 1;
        }
    };
    let json = session.forwarded.args.iter().any(|a| a == "--json");
    if let Some(code) = refuse_drvfs_assets(&session) {
        return code;
    }
    if !json && matches!(command, "up" | "preflight") {
        note_wsl_memory();
    }
    let binary = match find_linux_leleka(&session) {
        Ok(binary) => binary,
        Err(message) => {
            note(&message);
            return 1;
        }
    };
    run_in_wsl(&session, command, args, &binary).await
}

/// `--assets` on a Windows drive seen from WSL (9p) is refused: the exit code, or `None` when the path is fine.
fn refuse_drvfs_assets(session: &Session) -> Option<i32> {
    let assets = session.forwarded.assets.as_ref()?;
    if !is_drvfs(assets) {
        return None;
    }
    note(&format!(
        concat!(
            "--assets {assets} is a Windows drive seen from WSL (9p): mapped and direct reads of the 140 GB ",
            "model are far too slow there. Put the model volume on the WSL disk, e.g. --assets ",
            "{}/leleka-assets (copy the files with `wsl -d {} cp` or from \\\\wsl.localhost\\{}\\...)"
        ),
        session.home,
        session.bridge.distro,
        session.bridge.distro,
        assets = assets
    ));
    Some(2)
}

/// The advice about the memory of the WSL2 VM, or the figure when it is fine.
fn note_wsl_memory() {
    if let Some(advice) = wslconfig_note(32) {
        note(&format!("note: {advice}"));
        return;
    }
    let have = std::env::var_os("USERPROFILE")
        .map(|home| PathBuf::from(home).join(".wslconfig"))
        .and_then(|path| std::fs::read_to_string(path).ok())
        .map(|text| {
            effective_wsl_memory(
                &parse_wslconfig(&text),
                probe(&ProbeRequest::default()).memory.total,
            )
        });
    if let Some(have) = have {
        note(&format!(
            "WSL2 memory is {:.0} GiB (.wslconfig); fine for the laptop profile",
            have as f64 / (1u64 << 30) as f64
        ));
    }
}

fn find_linux_leleka(session: &Session) -> Result<String, String> {
    session.bridge.find_leleka(
        session
            .forwarded
            .wsl_bin
            .as_deref()
            .or(session.saved.as_ref().map(|s| s.leleka_bin.as_str())),
    )
}

/// Run the Linux `leleka COMMAND` in the distribution, pass Ctrl-C on, and say how to reach a service that `up`
/// started.
async fn run_in_wsl(session: &Session, command: &str, args: &[String], binary: &str) -> i32 {
    let json = session.forwarded.args.iter().any(|a| a == "--json");
    let ran = Ran::of(command, args, json);
    let dry_run = ran.dry_run;
    let state_dir = session.state_dir();
    let api = format!("127.0.0.1:{}", session.forwarded.api_port.unwrap_or(8081));
    if command == "up" && !dry_run {
        remember_bridge(session, binary, &state_dir, &api);
    }
    if !json {
        announce_run(session, command, binary, &state_dir, &api);
    }
    let mut child = match spawn_linux(session, command, binary) {
        Ok(child) => child,
        Err(error) => {
            note(&format!("cannot start wsl.exe: {error}"));
            return 1;
        }
    };
    let announce =
        (command == "up" && !json && !dry_run).then(|| spawn_announcer(session, &state_dir, &api));
    let status = wait_with_interrupts(&mut child).await;
    if let Some(task) = announce {
        task.abort();
    }
    report_exit(status, &ran, session, (&state_dir, &api))
}

fn spawn_linux(
    session: &Session,
    command: &str,
    binary: &str,
) -> std::io::Result<tokio::process::Child> {
    let mut linux_args = vec![command.to_owned()];
    linux_args.extend(session.forwarded.args.clone());
    tokio::process::Command::from(session.bridge.command(binary, &linux_args)).spawn()
}

/// The task that prints the Windows view once the service answers.
fn spawn_announcer(session: &Session, state_dir: &str, api: &str) -> tokio::task::JoinHandle<()> {
    let bridge = session.bridge.clone();
    let (state_dir, api) = (state_dir.to_owned(), api.to_owned());
    tokio::spawn(async move { announce_when_ready(bridge, state_dir, api).await })
}

/// `--mode none` prepares everything and starts nothing.
fn prepares_only(args: &[String]) -> bool {
    args.windows(2).any(|w| w[0] == "--mode" && w[1] == "none")
        || args.iter().any(|a| a == "--mode=none")
}

/// What was run, for the closing summary.
struct Ran<'a> {
    command: &'a str,
    json: bool,
    dry_run: bool,
    prepare_only: bool,
}

impl<'a> Ran<'a> {
    fn of(command: &'a str, args: &[String], json: bool) -> Self {
        Ran {
            command,
            json,
            dry_run: args.iter().any(|a| a == "--dry-run"),
            prepare_only: prepares_only(args),
        }
    }
}

fn remember_bridge(session: &Session, binary: &str, state_dir: &str, api: &str) {
    let state = BridgeState {
        distro: session.bridge.distro.clone(),
        leleka_bin: binary.to_owned(),
        state_dir: state_dir.to_owned(),
        api: api.to_owned(),
    };
    if let Err(message) = state.write(&local_app_data()) {
        note(&format!("cannot remember the WSL settings: {message}"));
    }
}

fn announce_run(session: &Session, command: &str, binary: &str, state_dir: &str, api: &str) {
    note(&format!(
        "running `{binary} {command}` in WSL2 ({}); the engine's output follows",
        session.bridge.distro
    ));
    if command == "up" {
        note(&format!(
            "API endpoint will be http://{api} (WSL2 forwards loopback to Windows)"
        ));
        note(&format!(
            "API key will be in {} (WSL path {state_dir}/api-key)",
            session.key_unc(state_dir)
        ));
    }
}

/// Wait for the child; the first Ctrl-C lets the service drain, the second kills it.
async fn wait_with_interrupts(
    child: &mut tokio::process::Child,
) -> std::io::Result<std::process::ExitStatus> {
    let mut interrupts = 0;
    loop {
        tokio::select! {
            status = child.wait() => break status,
            _ = tokio::signal::ctrl_c() => {
                interrupts += 1;
                if interrupts == 1 {
                    note("Ctrl-C: the service in WSL drains and stops; press Ctrl-C again to kill it");
                } else {
                    let _ = child.start_kill();
                }
            }
        }
    }
}

fn report_exit(
    status: std::io::Result<std::process::ExitStatus>,
    ran: &Ran,
    session: &Session,
    (state_dir, api): (&str, &str),
) -> i32 {
    match status {
        Ok(status) => {
            if ran.command == "up"
                && status.success()
                && !ran.json
                && !ran.prepare_only
                && !ran.dry_run
            {
                // A service started under systemd keeps running after `up` returns: say how to reach it.
                print_windows_summary(&session.bridge.distro, state_dir, api);
            }
            status.code().unwrap_or(1)
        }
        Err(error) => {
            note(&format!("wsl.exe failed: {error}"));
            1
        }
    }
}

pub(super) fn print_windows_summary(distro: &str, state_dir: &str, api: &str) {
    eprintln!(
        "\nLeleka (WSL2 route) is reachable from Windows:\n  endpoint   http://{api}\n  api key    {}   (WSL: \
        {state_dir}/api-key)\n  try        {}\n  status     leleka status        telemetry: GPU, CPU, RAM, tokens/s, \
        cache, context\n  settings   leleka reconfigure --context-tokens N ...   |   stop: leleka down (or Ctrl-C in \
        the `up` window)",
        linux_to_unc(distro, &format!("{state_dir}/api-key")),
        crate::app::powershell_try(
            &linux_to_unc(distro, &format!("{state_dir}/api-key")),
            api,
            crate::layout::MODEL_ID
        )
    );
}

/// While `up` runs in the foreground, watch from Windows for readiness and print the Windows view once.
pub(super) async fn announce_when_ready(bridge: Bridge, state_dir: String, api: String) {
    loop {
        tokio::time::sleep(Duration::from_secs(10)).await;
        let (b, path) = (bridge.clone(), format!("{state_dir}/api-key"));
        let key = tokio::task::spawn_blocking(move || b.read_file(&path))
            .await
            .ok()
            .flatten();
        if let Some(key) = key
            && probe_ready_with_key(&key, &api).await
        {
            print_windows_summary(&bridge.distro, &state_dir, &api);
            return;
        }
    }
}
