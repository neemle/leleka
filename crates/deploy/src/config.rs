//! The run configuration written by `up` and read by `run`, and the generated configs of the child processes.
//!
//! `leleka.json` holds no secret. Tokens live in `runtime.env` (mode 0600) and reach the children only through
//! their environment, never through argv.
use crate::{
    layout::{Dirs, MODEL_DIGEST, MODEL_ID, MTP_PROFILE, NATIVE_MTP_PROFILE, Paths},
    profile::{KarSource, Profile},
};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::collections::BTreeMap;

pub const SCHEMA_VERSION: u32 = 1;
pub const RUNTIME_TOKEN_ENV: &str = "LELEKA_RUNTIME_TOKEN";
pub const GATEWAY_TOKEN_ENV: &str = "LELEKA_GATEWAY_TOKEN";

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Ports {
    pub api: String,
    pub engine: String,
    pub daemon: String,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RestartPolicy {
    /// Engine restarts in a row (without a stable period between them) the supervisor performs before it gives up and
    /// exits, so that systemd starts the whole service afresh. Failed restarts count too.
    pub max_engine_restarts: u32,
    /// An engine that stayed ready this long resets the restart counter.
    pub stable_after_s: u64,
    /// Wait before the first restart; it doubles with every further one in a row, up to `backoff_max_s`.
    #[serde(default = "default_backoff_initial_s")]
    pub backoff_initial_s: u64,
    #[serde(default = "default_backoff_max_s")]
    pub backoff_max_s: u64,
}

fn default_backoff_initial_s() -> u64 {
    5
}

fn default_backoff_max_s() -> u64 {
    300
}

impl RestartPolicy {
    /// Seconds to wait before restart number `attempt` (1-based) in a row.
    pub fn backoff(&self, attempt: u32) -> std::time::Duration {
        let doubled = self
            .backoff_initial_s
            .saturating_mul(1u64 << attempt.saturating_sub(1).min(20));
        std::time::Duration::from_secs(doubled.min(self.backoff_max_s.max(self.backoff_initial_s)))
    }
}

/// Health checks of the running engine (`watchdog.rs`): a hung engine is restarted like a crashed one.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct HealthPolicy {
    pub enabled: bool,
    /// Seconds between two checks of `GET /v1/status`.
    pub interval_s: u64,
    /// The API does not answer for this long: restart the API; its worker has lost the engine for this long: restart the engine.
    pub fail_s: u64,
    /// A request still active after this long (the API's own deadline is shorter): the engine makes no progress, restart it.
    pub max_request_s: u64,
}

impl Default for HealthPolicy {
    fn default() -> Self {
        HealthPolicy {
            enabled: true,
            interval_s: 10,
            fail_s: 120,
            max_request_s: 3900,
        }
    }
}

/// What a client sees when the engine stops answering: the API cancels the request with an error instead of leaving it open.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RequestLimits {
    /// No event from the engine for this long during a request (a cold 256k prefill sends none for about two minutes).
    pub stall_timeout_s: u64,
    /// Longest wall time of one generation.
    pub generation_timeout_s: u64,
}

impl Default for RequestLimits {
    fn default() -> Self {
        RequestLimits {
            stall_timeout_s: 600,
            generation_timeout_s: 3600,
        }
    }
}

/// Bounded logs (`logs.rs`): the supervisor copy-truncates a log past `limit_mib` and keeps `keep` older generations.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LogLimits {
    pub limit_mib: u64,
    pub keep: usize,
}

impl Default for LogLimits {
    fn default() -> Self {
        LogLimits {
            limit_mib: 16,
            keep: 3,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RunConfig {
    pub schema_version: u32,
    pub leleka_version: String,
    pub model_id: String,
    pub model_digest: String,
    pub prefix: String,
    pub state: String,
    pub assets: String,
    pub ports: Ports,
    pub gpu: u32,
    pub profile: Profile,
    /// The profile as `up` resolved it before the resource preset changed it (flags applied): what `leleka reconfigure --preset`
    /// recomputes the preset from, so that going back to `dedicated` undoes `workstation`. Absent in files written by older builds.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub base_profile: Option<Profile>,
    /// The resource preset `up` applied (the profile and `engine_env` already carry its numbers).
    #[serde(default)]
    pub preset: crate::resources::Preset,
    /// Extra engine environment resolved by `up` (for example the expert-profile path when that file is valid).
    #[serde(default)]
    pub engine_env: BTreeMap<String, String>,
    pub load_timeout_s: u64,
    pub shutdown_grace_s: u64,
    pub restart: RestartPolicy,
    #[serde(default)]
    pub health: HealthPolicy,
    #[serde(default)]
    pub request_limits: RequestLimits,
    #[serde(default)]
    pub logs: LogLimits,
    /// Do not hash a shard or the archive again when it is unchanged since it last matched its pinned digest
    /// (`docs/deploy.md`, "Fast restarts"). `leleka verify` hashes everything and renews the stamps.
    #[serde(default = "default_true")]
    pub verify_stamps: bool,
    /// `false` only after `leleka up --no-expert-tier`: the ranked VRAM expert tier is switched off on purpose. It is written
    /// only when `false`, so configurations of builds without the flag stay byte-identical (`expert_profile.rs`).
    #[serde(default = "default_true", skip_serializing_if = "is_true")]
    pub expert_tier: bool,
}

fn default_true() -> bool {
    true
}

fn is_true(value: &bool) -> bool {
    *value
}

/// How the engine receives the archive on its command line.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KarArg {
    /// `--kar-archive-fd {FD}`: the shim substitutes the descriptor number.
    Fd,
    /// `--kar-archive-file PATH`.
    File,
    /// No archive argument at all (`kar_source: none`): the engine reads the PLE rows from the GGUF shard.
    None,
}

/// The environment variables the engine is started with.
type EngineEnv = BTreeMap<String, String>;

impl RunConfig {
    pub fn new(
        dirs: &Dirs,
        ports: Ports,
        gpu: u32,
        profile: Profile,
        engine_env: EngineEnv,
    ) -> Self {
        RunConfig {
            schema_version: SCHEMA_VERSION,
            leleka_version: env!("CARGO_PKG_VERSION").to_owned(),
            model_id: MODEL_ID.to_owned(),
            model_digest: MODEL_DIGEST.to_owned(),
            prefix: dirs.prefix.display().to_string(),
            state: dirs.state.display().to_string(),
            assets: dirs.assets.display().to_string(),
            ports,
            gpu,
            profile,
            base_profile: None,
            preset: crate::resources::Preset::default(),
            engine_env,
            load_timeout_s: 1800,
            shutdown_grace_s: 10,
            restart: RestartPolicy {
                max_engine_restarts: 6,
                stable_after_s: 600,
                backoff_initial_s: default_backoff_initial_s(),
                backoff_max_s: default_backoff_max_s(),
            },
            health: HealthPolicy::default(),
            request_limits: RequestLimits::default(),
            logs: LogLimits::default(),
            verify_stamps: true,
            expert_tier: true,
        }
    }

    pub fn dirs(&self) -> Dirs {
        Dirs {
            prefix: self.prefix.clone().into(),
            state: self.state.clone().into(),
            assets: self.assets.clone().into(),
        }
    }

    pub fn paths(&self) -> Paths {
        self.dirs().paths()
    }

    pub fn validate(&self) -> Result<(), String> {
        if self.schema_version != SCHEMA_VERSION {
            return Err(format!(
                "leleka.json has schema_version {}, this binary understands {SCHEMA_VERSION}; rerun `leleka up`",
                self.schema_version
            ));
        }
        self.profile.validate()?;
        for (name, address, must_be_loopback) in [
            ("api", &self.ports.api, false),
            ("engine", &self.ports.engine, true),
            ("daemon", &self.ports.daemon, true),
        ] {
            let parsed: std::net::SocketAddr = address
                .parse()
                .map_err(|_| format!("ports.{name} must be a literal ip:port"))?;
            // Only the API may leave the loopback interface (containers); the engine and the gateway never.
            if must_be_loopback && !parsed.ip().is_loopback() {
                return Err(format!(
                    "ports.{name} must be a loopback address (use an SSH tunnel for remote access)"
                ));
            }
        }
        Ok(())
    }

    pub fn read(path: &std::path::Path) -> Result<RunConfig, String> {
        let bytes = std::fs::read(path).map_err(|error| {
            format!(
                "cannot read {}: {error}; run `leleka up` first",
                path.display()
            )
        })?;
        let config: RunConfig = serde_json::from_slice(&bytes)
            .map_err(|error| format!("invalid {}: {error}", path.display()))?;
        config.validate()?;
        Ok(config)
    }
}

/// The address to probe for an `ip:port` the service binds: an unspecified address (0.0.0.0, ::) is probed on
/// the loopback interface.
pub fn probe_address(bind: &str) -> Option<std::net::SocketAddr> {
    let address: std::net::SocketAddr = bind.parse().ok()?;
    Some(if address.ip().is_unspecified() {
        std::net::SocketAddr::from(([127, 0, 0, 1], address.port()))
    } else {
        address
    })
}

/// Pretty JSON with a trailing newline, the byte form that is written and compared.
pub fn to_file_text(value: &impl Serialize) -> String {
    let mut text = serde_json::to_string_pretty(value).expect("serializable");
    text.push('\n');
    text
}

/// `n` random bytes from the kernel (`/dev/urandom`; `BCryptGenRandom` on Windows).
#[cfg(not(windows))]
pub fn random_bytes(n: usize) -> Result<Vec<u8>, String> {
    use std::io::Read;
    let mut bytes = vec![0u8; n];
    std::fs::File::open("/dev/urandom")
        .and_then(|mut file| file.read_exact(&mut bytes))
        .map_err(|error| format!("cannot read /dev/urandom: {error}"))?;
    Ok(bytes)
}

#[cfg(windows)]
pub fn random_bytes(n: usize) -> Result<Vec<u8>, String> {
    crate::winsys::random_bytes(n)
}

/// A 48-character lower-case hex token (192 bits), inside the 32..4096 printable-ASCII rule of the runtime.
pub fn new_token() -> Result<String, String> {
    Ok(hex::encode(random_bytes(24)?))
}

/// Update `KEY=VALUE` lines of a systemd environment file in place, appending missing keys and keeping every
/// other line (including secrets) byte for byte.
pub fn merge_env(existing: &str, updates: &[(&str, String)]) -> String {
    let mut lines: Vec<String> = existing.lines().map(str::to_owned).collect();
    for (key, value) in updates {
        let prefix = format!("{key}=");
        let mut found = false;
        for line in lines.iter_mut() {
            if line.trim_start().starts_with(&prefix) {
                *line = format!("{key}={value}");
                found = true;
                break;
            }
        }
        if !found {
            lines.push(format!("{key}={value}"));
        }
    }
    let mut text = lines.join("\n");
    text.push('\n');
    text
}

/// The header comment of a freshly created `runtime.env`.
pub const ENV_HEADER: &str = "# Written by `leleka up`; mode 0600; never commit. Two independent secrets and the loader path.";

#[cfg(test)]
mod tests;

mod engine_launch;
mod service_documents;
