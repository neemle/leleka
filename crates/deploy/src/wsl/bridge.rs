//! .wslconfig parsing and the WSL bridge process.

use super::{
    Bridge, BridgeState, Distro, FIND_LELEKA, GIB, Path, PathBuf, WslConfig, decode_console_text, parse_distro_list,
    parse_size,
};

/// The `[wsl2]` section of `%UserProfile%\.wslconfig`.
pub fn parse_wslconfig(text: &str) -> WslConfig {
    let mut config = WslConfig::default();
    let mut in_wsl2 = false;
    for line in text.lines() {
        let line = line.split(['#', ';']).next().unwrap_or("").trim();
        if line.is_empty() {
            continue;
        }
        if line.starts_with('[') {
            in_wsl2 = line
                .trim_matches(['[', ']'])
                .trim()
                .eq_ignore_ascii_case("wsl2");
            continue;
        }
        if !in_wsl2 {
            continue;
        }
        let Some((key, value)) = line.split_once('=') else {
            continue;
        };
        match key.trim().to_ascii_lowercase().as_str() {
            "memory" => config.memory_bytes = parse_size(value),
            "swap" => config.swap_bytes = parse_size(value),
            "processors" => config.processors = value.trim().parse().ok(),
            _ => {}
        }
    }
    config
}

/// What WSL2 gives its VM: the configured memory, else half of the host RAM (the WSL2 default).
pub fn effective_wsl_memory(config: &WslConfig, host_total: u64) -> u64 {
    config.memory_bytes.unwrap_or(host_total / 2)
}

/// Advice for `%UserProfile%\.wslconfig`, or `None` when the VM already has what the profile wants.
/// `wanted_gib` is the profile's `wsl_memory_gib` (32 when absent); at least 8 GiB stay with Windows.
pub fn wslconfig_advice(config: &WslConfig, host_total: u64, wanted_gib: u32) -> Option<String> {
    let host_gib = host_total / GIB;
    let wanted = u64::from(wanted_gib).min(host_gib.saturating_sub(8)).max(1);
    let have = effective_wsl_memory(config, host_total);
    let swap_ok = config.swap_bytes.is_some_and(|s| s >= 4 * GIB);
    if have / GIB >= wanted && swap_ok {
        return None;
    }
    let mut text = format!(
        "WSL2 gives its VM {:.0} GiB of the {host_gib} GiB of this machine{}. \
         The laptop profile wants about {wanted} GiB (page cache for the mapped experts and the archive) plus swap. \
         In {}\\.wslconfig put:\n[wsl2]\nmemory={wanted}GB\nswap=8GB\nthen run `wsl --shutdown` \
         and start the distribution again.",
        have as f64 / GIB as f64,
        if config.memory_bytes.is_some() {
            " (set in .wslconfig)"
        } else {
            " (the default: half)"
        },
        "%UserProfile%",
    );
    if have / GIB >= wanted {
        text = format!(
            "WSL2 memory is {:.0} GiB, enough, but no swap >= 4 GB is configured. In %UserProfile%\\.wslconfig [wsl2] \
            add swap=8GB, then `wsl --shutdown`.",
            have as f64 / GIB as f64
        );
    }
    Some(text)
}

impl BridgeState {
    pub fn path(local_app_data: &Path) -> PathBuf {
        local_app_data.join("leleka").join("wsl-bridge.json")
    }
    pub fn read(local_app_data: &Path) -> Option<BridgeState> {
        serde_json::from_str(&std::fs::read_to_string(Self::path(local_app_data)).ok()?).ok()
    }
    pub fn write(&self, local_app_data: &Path) -> Result<(), String> {
        let path = Self::path(local_app_data);
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)
                .map_err(|e| format!("cannot create {}: {e}", parent.display()))?;
        }
        let mut text = serde_json::to_string_pretty(self).map_err(|e| e.to_string())?;
        text.push('\n');
        std::fs::write(&path, text).map_err(|e| format!("cannot write {}: {e}", path.display()))
    }
}

// ---------------------------------------------------------------------------------------------------------------
// the wsl.exe wrapper

/// Locations of `wsl.exe` to try after `PATH`.
pub fn wsl_exe() -> Option<PathBuf> {
    let from_path = crate::env_settings::search_path().and_then(|paths| {
        std::env::split_paths(&paths)
            .map(|dir| dir.join("wsl.exe"))
            .find(|candidate| candidate.is_file())
    });
    from_path.or_else(|| {
        let root = crate::env_settings::system_root()?;
        let candidate = root.join("System32").join("wsl.exe");
        candidate.is_file().then_some(candidate)
    })
}

impl Bridge {
    /// `wsl.exe -d NAME --exec PROGRAM ARGS...` (no shell in between, so no quoting surprises).
    pub fn command(&self, program: &str, args: &[String]) -> std::process::Command {
        let mut command = std::process::Command::new(&self.wsl);
        command.args(["-d", &self.distro, "--exec", program]);
        command.args(args);
        command
    }

    /// Run a program in the distribution and return its stdout (UTF-8) when it succeeds.
    pub fn capture(&self, program: &str, args: &[&str]) -> Result<String, String> {
        let args: Vec<String> = args.iter().map(|s| (*s).to_owned()).collect();
        let output = self
            .command(program, &args)
            .stdin(std::process::Stdio::null())
            .output()
            .map_err(|e| format!("cannot run {}: {e}", self.wsl.display()))?;
        if output.status.success() {
            Ok(String::from_utf8_lossy(&output.stdout).into_owned())
        } else {
            let stderr = decode_console_text(&output.stderr);
            Err(format!(
                "{program} failed in {}: {}",
                self.distro,
                stderr.lines().next().unwrap_or("no output").trim()
            ))
        }
    }

    /// `$HOME` of the default user of the distribution.
    pub fn home(&self) -> Result<String, String> {
        Ok(self.capture("printenv", &["HOME"])?.trim().to_owned())
    }

    /// A file of the distribution, as text (`None` when it does not exist or cannot be read).
    pub fn read_file(&self, linux_path: &str) -> Option<String> {
        self.capture("cat", &[linux_path]).ok()
    }

    /// The Linux `leleka` to run: `explicit`, else the usual install locations, else `PATH` inside the distribution.
    pub fn find_leleka(&self, explicit: Option<&str>) -> Result<String, String> {
        let found = self.capture("sh", &["-c", FIND_LELEKA, "sh", explicit.unwrap_or("-")])?;
        let found = found.trim();
        if found.is_empty() {
            return Err(format!(
                "the Linux `leleka` was not found in {}; build it there (`cargo build --release -p leleka-deploy` and \
                the other five programs, see spec node windows.md) and pass --wsl-bin PATH",
                self.distro
            ));
        }
        Ok(found.to_owned())
    }
}

/// `wsl.exe -l -v` as parsed distributions.
pub fn list_distros(wsl: &Path) -> Result<Vec<Distro>, String> {
    let output = std::process::Command::new(wsl)
        .args(["-l", "-v"])
        .stdin(std::process::Stdio::null())
        .output()
        .map_err(|e| format!("cannot run {}: {e}", wsl.display()))?;
    let list = parse_distro_list(&decode_console_text(&output.stdout));
    if list.is_empty() {
        return Err(
            "`wsl -l -v` lists no distribution; install one with `wsl --install -d Ubuntu`".into(),
        );
    }
    Ok(list)
}
