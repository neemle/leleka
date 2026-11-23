//! Spawning, pausing and killing the child processes (gateway, engine, API).

use super::{
    BTreeMap, Child, Command, Duration, File, Flow, GATEWAY_TOKEN_ENV, Path, RUNTIME_TOKEN_ENV, ServiceSupervisor,
    Stdio, fail, interrupt, private_append, sleep, timeout,
};
#[cfg(windows)]
use super::leleka_libc_shim_dll_dirs_env;

/// Windows: the long-lived children (engine, gateway, API) get their own process group, so that Ctrl-C typed in the
/// supervisor's terminal reaches only the supervisor, which then stops them in order with Ctrl-Break (`interrupt`).
/// No-op elsewhere.
pub fn own_group(command: &mut Command) {
    #[cfg(windows)]
    command.creation_flags(0x0000_0200);
    #[cfg(not(windows))]
    let _ = command;
}

/// The environment of a child that adds nothing to the supervisor's.
static NO_ENV: BTreeMap<String, String> = BTreeMap::new();

/// What a child process runs: its program and arguments, the environment it adds, and what it reads as standard input.
pub(super) struct ChildSpec<'a> {
    pub(super) program: &'a Path,
    pub(super) args: &'a [String],
    pub(super) extra: &'a BTreeMap<String, String>,
    pub(super) stdin: Option<File>,
}

impl<'a> ChildSpec<'a> {
    /// A child with the supervisor's environment and no standard input.
    pub(super) fn plain(program: &'a Path, args: &'a [String]) -> Self {
        Self {
            program,
            args,
            extra: &NO_ENV,
            stdin: None,
        }
    }
}

impl ServiceSupervisor {
    pub(super) fn stopping(&self) -> bool {
        *self.shutdown.borrow()
    }

    /// Sleep unless a stop arrives first. False: stop requested.
    pub(super) async fn pause(&mut self, duration: Duration) -> bool {
        tokio::select! {
            _ = sleep(duration) => !self.stopping(),
            _ = self.shutdown.changed() => false,
        }
    }

    pub(super) fn child_env(&self, command: &mut Command, extra: &BTreeMap<String, String>) {
        command.env_remove("HF_TOKEN");
        // Observability (docs in `leleka --help`): the API writes one record per request to its own rotated file, every
        // process logs JSON lines (their standard error is a file), and the API can read the supervisor's restart
        // counters for /metrics.
        command.env("LELEKA_REQUEST_LOG", self.paths.logs().join("requests.log"));
        command.env("LELEKA_STATUS_FILE", &self.status_path);
        command.env("LELEKA_PROFILE", &self.config.profile.name);
        command.env("LELEKA_LOG_FORMAT", "json");
        for key in [RUNTIME_TOKEN_ENV, GATEWAY_TOKEN_ENV] {
            if let Some(value) = self.env.get(key) {
                command.env(key, value);
            }
        }
        self.library_path_env(command);
        for (key, value) in extra {
            command.env(key, value);
        }
    }

    #[cfg(windows)]
    fn library_path_env(&self, command: &mut Command) {
        if let Some(extra_path) = self.env.get("LD_LIBRARY_PATH").filter(|p| !p.is_empty()) {
            // The loader flags of the engine search the application directory and System32 plus the directories named
            // here (`leleka-libc-shim` registers them), so the cuBLAS DLLs can stay where the operator keeps them.
            command.env(leleka_libc_shim_dll_dirs_env(), extra_path);
            let existing = crate::env_settings::search_path_text();
            command.env("PATH", format!("{extra_path};{existing}"));
        }
    }

    #[cfg(not(windows))]
    fn library_path_env(&self, command: &mut Command) {
        if let Some(extra_path) = self.env.get("LD_LIBRARY_PATH") {
            let existing = crate::env_settings::library_path_text();
            let joined = if existing.is_empty() {
                extra_path.clone()
            } else {
                format!("{extra_path}:{existing}")
            };
            command.env("LD_LIBRARY_PATH", joined);
        }
    }

    pub(super) fn spawn(&self, name: &str, spec: ChildSpec<'_>) -> Result<Child, Flow> {
        let ChildSpec {
            program,
            args,
            extra,
            stdin,
        } = spec;
        let (out, err) = match self.open_child_log(name) {
            Ok(pair) => pair,
            Err(message) => return fail(1, message),
        };
        let mut command = Command::new(program);
        own_group(&mut command);
        command
            .args(args)
            .stdout(Stdio::from(out))
            .stderr(Stdio::from(err))
            .kill_on_drop(true);
        command.stdin(stdin.map_or_else(Stdio::null, Stdio::from));
        self.child_env(&mut command, extra);
        match command.spawn() {
            Ok(child) => Ok(child),
            Err(error) => fail(
                1,
                format!("cannot start {name} ({}): {error}", program.display()),
            ),
        }
    }

    /// The log file of the child, opened twice: for its standard output and its standard error.
    fn open_child_log(&self, name: &str) -> Result<(File, File), String> {
        private_append(&self.paths.logs().join(format!("{name}.log")))
            .and_then(|f| f.try_clone().map(|g| (f, g)))
            .map_err(|e| format!("cannot open the {name} log: {e}"))
    }

    /// End a hung engine without ceremony: SIGKILL, and wait for the kernel to reap it (which frees the pinned memory
    /// and the VRAM). A process that stays in uninterruptible sleep cannot be removed from here: that ends the service
    /// with a message, because only a reboot helps.
    pub(super) async fn hard_kill(&mut self, engine: &mut Child) -> Result<(), Flow> {
        let _ = engine.start_kill();
        match timeout(Duration::from_secs(60), engine.wait()).await {
            Ok(_) => Ok(()),
            Err(_) => fail(
                1,
                "the hung engine does not die after SIGKILL (uninterruptible driver call?); the host needs a reboot",
            ),
        }
    }

    /// SIGINT (graceful for all three programs), then SIGKILL after the grace period.
    pub(super) async fn kill_children(&self, children: &mut [Option<&mut Child>]) {
        for child in children.iter_mut().flatten() {
            let grace = Duration::from_secs(self.config.shutdown_grace_s + 20);
            interrupt(child);
            if timeout(grace, child.wait()).await.is_err() {
                self.log.line("a child ignored SIGINT; killing it");
                let _ = child.start_kill();
                let _ = child.wait().await;
            }
        }
    }
}
