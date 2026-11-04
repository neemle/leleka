//! `leleka reconfigure` for the settings the running engine cannot reopen by itself, and `--persist` for all of them.
//!
//! The engine reopens its serve stack with a new context, prefill chunk, caches, workers or draft floor without reloading
//! anything (`POST /v1/reconfigure`, `docs/deploy.md` 4d). What is fixed when the CUDA context is created (the VRAM budget
//! `--gpu-budget-gib` and the resource preset `--preset`, which sets the budget, the host-RAM floors and the CPU workers)
//! needs a new engine process. The supervisor (`supervisor.rs`) restarts only that process: the sealed archive memfd it holds
//! is handed to the new engine as it is to a crash-restarted one, and the gateway and the API keep their processes and ports.
//!
//! The operator side (`leleka reconfigure`) and the supervisor talk through two small private files in `STATE/run/`: the CLI
//! writes a [`Request`], the supervisor takes it, answers with an [`Outcome`] (first `running`, then `done`, `refused` or
//! `failed`) and the CLI waits for it. Everything that decides is a pure function here and is unit-tested:
//!
//! * [`apply_settings`]: the runtime settings (the same members as `POST /v1/reconfigure`) as profile fields
//! * [`plan`]: the new run configuration for a request, refused by the resource planner when the host cannot hold it
//! * [`persist`]: the files that make the change survive a restart (`leleka.json`, and `strata.json` for the context)
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};

use crate::{
    config::{RunConfig, to_file_text},
    facts::{Facts, Gpu},
    layout::Paths,
    profile::Profile,
    resources::{self, CPU_WORKERS_ENV, Preset, ResourcePlan},
};

const GIB: u64 = 1 << 30;
const MIB: u64 = 1 << 20;
/// The runtime settings a request may carry, as `leleka reconfigure` and `POST /v1/reconfigure` name them.
pub const SETTINGS: [&str; 9] = [
    "context_tokens",
    "prefill_capacity",
    "kv_resident",
    "prefix_cache_mib",
    "prefix_cache_tail",
    "prefix_cache_block",
    "prefix_retention_min",
    "cpu_workers",
    "spec_min_p",
];
/// The default prefill chunk of the engine when the profile names none.
const DEFAULT_PREFILL_CHUNK: u32 = 2048;
const PREFILL_CAPACITIES: [u64; 8] = [256, 512, 1024, 2048, 3072, 4096, 6144, 8192];

/// What the operator asks the supervisor for.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Request {
    /// Unique per request; the answer carries it.
    pub id: String,
    /// Restart the engine with this VRAM budget.
    #[serde(default)]
    pub gpu_budget_gib: Option<u64>,
    /// Restart the engine under this resource preset.
    #[serde(default)]
    pub preset: Option<Preset>,
    /// Runtime settings (members of [`SETTINGS`]). With a budget or preset they come with the restart; alone they are
    /// recorded only: the live engine already runs with them (the CLI called `POST /v1/reconfigure` first).
    #[serde(default)]
    pub settings: Map<String, Value>,
    /// Write the result into `leleka.json` so that a restart of the service keeps it.
    #[serde(default)]
    pub persist: bool,
}

impl Request {
    /// A budget or preset change needs a new engine process.
    pub fn needs_restart(&self) -> bool {
        self.gpu_budget_gib.is_some() || self.preset.is_some()
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum State {
    Running,
    /// Applied (the engine runs with it; the files are written when asked).
    Done,
    /// Refused before or after stopping the engine; the previous settings are in force.
    Refused,
    /// The new engine did not come up and the previous one could not be restored either.
    Failed,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Outcome {
    pub id: String,
    pub state: State,
    pub message: String,
    /// The numbers in force (see [`effective`]).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub effective: Option<Value>,
    #[serde(default)]
    pub persisted: bool,
}

// ---------------------------------------------------------------------------------------------------------- settings

fn whole(value: &Value, name: &str) -> Result<u64, String> {
    value
        .as_u64()
        .ok_or_else(|| format!("{name} must be a whole number"))
}

/// The prefix-cache members imply the cache: the engine opens an `auto` cache when one of them is set while it is off.
fn enable_prefix_cache(profile: &mut Profile) {
    if profile.memory.prefix_cache_mib.is_none() {
        profile.memory.prefix_cache_mib = Some("auto".into());
    }
}

/// Apply runtime `settings` to a profile the way the engine's `Tuning::apply` does (same members, same ranges); returns the
/// names that changed value. The profile is left untouched on error.
pub fn apply_settings(
    profile: &mut Profile,
    settings: &Map<String, Value>,
) -> Result<Vec<String>, String> {
    let mut next = profile.clone();
    for key in settings.keys() {
        if !SETTINGS.contains(&key.as_str()) {
            return Err(format!(
                "unknown setting {key} (members: {})",
                SETTINGS.join(", ")
            ));
        }
    }
    for (name, value) in settings {
        match name.as_str() {
            "context_tokens" => {
                let tokens = whole(value, name)?;
                if !(1..=262_144).contains(&tokens) {
                    return Err("context_tokens must be 1..=262144".into());
                }
                next.context_tokens = tokens as u32;
            }
            "prefill_capacity" => {
                let chunk = whole(value, name)?;
                if !PREFILL_CAPACITIES.contains(&chunk) {
                    return Err(format!(
                        "prefill_capacity must be one of {PREFILL_CAPACITIES:?}"
                    ));
                }
                next.prefill_capacity = Some(chunk as u32);
            }
            "kv_resident" => {
                let cells = whole(value, name)?;
                if cells != 0 && !(20_480..=u64::from(u32::MAX)).contains(&cells) {
                    return Err(
                        "kv_resident must be 0 (the whole context) or at least 20480".into(),
                    );
                }
                next.kv_resident = Some(cells as u32);
            }
            "prefix_cache_mib" => {
                let text = match value {
                    Value::String(text) => text.trim().to_ascii_lowercase(),
                    Value::Number(number) => number.to_string(),
                    _ => {
                        return Err(
                            "prefix_cache_mib must be \"auto\", \"off\" or a size in MiB".into(),
                        );
                    }
                };
                next.memory.prefix_cache_mib = Some(match text.as_str() {
                    "auto" => "auto".to_owned(),
                    "off" | "0" => "0".to_owned(),
                    mib => mib
                        .parse::<u64>()
                        .ok()
                        .filter(|m| *m <= 1 << 30)
                        .ok_or("prefix_cache_mib must be \"auto\", \"off\" or a size in MiB")?
                        .to_string(),
                });
            }
            "prefix_cache_tail" => {
                let tail = value
                    .as_str()
                    .filter(|t| matches!(*t, "off" | "prompt" | "reply"));
                next.memory.prefix_cache_tail = Some(
                    tail.ok_or("prefix_cache_tail must be off, prompt or reply")?
                        .to_owned(),
                );
                enable_prefix_cache(&mut next);
            }
            "prefix_cache_block" => {
                let block = whole(value, name)?;
                if block % 256 != 0 || block > 8192 {
                    return Err("prefix_cache_block must be a multiple of 256, at most 8192 (0 = the prefill chunk)".into());
                }
                next.memory.prefix_cache_block = Some(block as u32);
                enable_prefix_cache(&mut next);
            }
            "prefix_retention_min" => {
                next.memory.prefix_retention_min = Some(whole(value, name)?);
                enable_prefix_cache(&mut next);
            }
            "cpu_workers" => {
                let workers = whole(value, name)?;
                if !(1..=64).contains(&workers) {
                    return Err("cpu_workers must be 1..=64".into());
                }
                next.engine_env
                    .insert(CPU_WORKERS_ENV.to_owned(), workers.to_string());
            }
            "spec_min_p" => {
                let p = value
                    .as_f64()
                    .filter(|p| p.is_finite() && (0.0..=1.0).contains(p));
                next.spec_min_p = Some(p.ok_or("spec_min_p must be within 0..=1")?);
            }
            _ => unreachable!("checked above"),
        }
    }
    let chunk = next.prefill_capacity.unwrap_or(DEFAULT_PREFILL_CHUNK);
    if next.memory.prefix_cache_on()
        && let Some(block) = next.memory.prefix_cache_block
        && block > chunk
    {
        return Err(format!(
            "prefix_cache_block {block} is larger than the prefill chunk {chunk}"
        ));
    }
    next.validate()?;
    let changed = SETTINGS
        .iter()
        .filter(|name| {
            settings.contains_key(**name)
                && setting_view(&next, name) != setting_view(profile, name)
        })
        .map(|name| (*name).to_owned())
        .collect();
    *profile = next;
    Ok(changed)
}

/// One runtime setting of a profile, for comparison and display.
fn setting_view(profile: &Profile, name: &str) -> Value {
    match name {
        "context_tokens" => json!(profile.context_tokens),
        "prefill_capacity" => json!(profile.prefill_capacity),
        "kv_resident" => json!(profile.kv_resident),
        "prefix_cache_mib" => json!(profile.memory.prefix_cache_mib),
        "prefix_cache_tail" => json!(profile.memory.prefix_cache_tail),
        "prefix_cache_block" => json!(profile.memory.prefix_cache_block),
        "prefix_retention_min" => json!(profile.memory.prefix_retention_min),
        "cpu_workers" => json!(profile.engine_env.get(CPU_WORKERS_ENV)),
        "spec_min_p" => json!(profile.spec_min_p),
        _ => Value::Null,
    }
}

/// The numbers a run configuration starts the engine with, for the answer and for `leleka status`.
pub fn effective(config: &RunConfig) -> Value {
    let env = config.engine_environment();
    let mut out = Map::new();
    out.insert(
        "gpu_budget_gib".into(),
        json!(config.profile.gpu_budget_bytes as f64 / GIB as f64),
    );
    out.insert("preset".into(), json!(config.preset.as_str()));
    out.insert(
        "cpu_workers".into(),
        json!(env.get(CPU_WORKERS_ENV).and_then(|w| w.parse::<u32>().ok())),
    );
    out.insert(
        "expert_source".into(),
        json!(config.profile.expert_source.as_str()),
    );
    for name in SETTINGS.iter().filter(|name| **name != "cpu_workers") {
        out.insert((*name).to_owned(), setting_view(&config.profile, name));
    }
    out.insert(
        "ram_floors_mib".into(),
        json!([
            config.profile.memory.soft_floor_mib,
            config.profile.memory.hard_floor_mib
        ]),
    );
    Value::Object(out)
}

// ---------------------------------------------------------------------------------------------------------- planning

/// A request turned into the configuration the engine restarts with.
#[derive(Clone, Debug)]
pub struct Planned {
    pub config: RunConfig,
    pub resources: ResourcePlan,
    /// Nothing differs from the configuration in force: no restart is needed.
    pub unchanged: bool,
}

/// What the host would offer once the engine is stopped: its VRAM and RAM are free again. Used before the engine is stopped,
/// so that only what is impossible even then is refused without disturbing the service; the exact check follows the stop.
pub fn optimistic(facts: &Facts) -> Facts {
    let mut facts = facts.clone();
    for gpu in &mut facts.gpus {
        gpu.vram_free_mib = gpu.vram_total_mib;
    }
    facts.memory.available = facts.memory.total;
    facts
}

fn gpu_of(facts: &Facts, index: u32) -> Option<&Gpu> {
    facts.gpus.iter().find(|gpu| gpu.index == index)
}

/// The new configuration for `request`, or why the host cannot take it.
///
/// `archive_resident`: the supervisor holds the sealed archive memfd. Its pages already count against the host's available RAM,
/// so the planner is told they are there (it would otherwise charge the archive twice and decide the host is too small), and
/// a plan that would switch to the file-backed form is refused: the held memfd would be wasted and the new form was never
/// verified for this installation (`leleka up` decides that).
pub fn plan(
    config: &RunConfig,
    request: &Request,
    facts: &Facts,
    archive_resident: bool,
) -> Result<Planned, String> {
    let preset = request.preset.unwrap_or(config.preset);
    let mut base = match &config.base_profile {
        Some(base) => base.clone(),
        None if config.preset == Preset::Workstation && preset != Preset::Workstation => {
            return Err(format!(
                "this installation did not record its profile before the {} preset changed it, so {} cannot be restored here: run `leleka up --preset {}`",
                config.preset.as_str(),
                preset.as_str(),
                preset.as_str()
            ));
        }
        None => config.profile.clone(),
    };
    apply_settings(&mut base, &request.settings)?;
    if let Some(gib) = request.gpu_budget_gib {
        if !(1..=1024).contains(&gib) {
            return Err("--gpu-budget-gib must be 1..1024".into());
        }
        base.gpu_budget_bytes = gib * GIB;
        // The profile's free-VRAM need is its measured peak under the budget; it cannot exceed the budget.
        base.min_vram_free_mib = base.min_vram_free_mib.map(|need| need.min(gib * 1024));
    }
    base.validate()?;
    let mut profile = base.clone();

    let seen = if archive_resident {
        resources::with_resident_bytes(facts, profile.memfd_bytes())
    } else {
        facts.clone()
    };
    let gpu = gpu_of(&seen, config.gpu).cloned();
    let resources = resources::compute(&seen, gpu.as_ref(), &profile, preset);
    if !resources.problems.is_empty() {
        return Err(resources.problems.join("; "));
    }
    if let Some(requested) = request.gpu_budget_gib
        && resources.gpu_budget_bytes < requested * GIB
    {
        return Err(format!(
            "the {} preset leaves {:.1} GiB of VRAM to the engine and --gpu-budget-gib {requested} asks for more: lower the budget or use --preset dedicated",
            preset.as_str(),
            resources.gpu_budget_bytes as f64 / GIB as f64
        ));
    }
    if resources.mapped_resident_gib.is_some() && archive_resident {
        return Err(format!(
            "this host cannot keep the sealed archive and the {} preset's free memory at once, which would need the file-backed form; run `leleka up --preset {}` to change the form",
            preset.as_str(),
            preset.as_str()
        ));
    }
    let mut env = config.engine_env.clone();
    env.remove(CPU_WORKERS_ENV);
    resources::apply(
        &resources,
        &mut profile,
        &mut env,
        request.gpu_budget_gib.is_some(),
    );
    profile.validate()?;
    if let Some(gpu) = &gpu {
        let budget_mib = profile.gpu_budget_bytes / MIB;
        if budget_mib > gpu.vram_total_mib {
            return Err(format!(
                "GPU memory: a budget of {} MiB does not fit the {} MiB of {}",
                budget_mib, gpu.vram_total_mib, gpu.name
            ));
        }
        let need = profile.min_vram_free_mib.unwrap_or(budget_mib);
        if gpu.vram_free_mib < need {
            return Err(format!(
                "GPU memory: {} MiB free but the engine needs {need} MiB (another process holds VRAM; see nvidia-smi)",
                gpu.vram_free_mib
            ));
        }
    }
    let mut next = config.clone();
    next.profile = profile;
    next.base_profile = Some(base);
    next.preset = preset;
    next.engine_env = env;
    let unchanged = next.profile == config.profile
        && next.preset == config.preset
        && next.engine_env == config.engine_env;
    Ok(Planned {
        config: next,
        resources,
        unchanged,
    })
}

/// `--persist` without a restart: the live engine already runs with `settings`; fold them into the configuration. Returns
/// the names that changed.
pub fn record_settings(
    config: &mut RunConfig,
    settings: &Map<String, Value>,
) -> Result<Vec<String>, String> {
    let mut next = config.clone();
    let changed = apply_settings(&mut next.profile, settings)?;
    if let Some(base) = &mut next.base_profile {
        apply_settings(base, settings)?;
    }
    // The preset's own worker count (in the up-resolved environment) must not shadow an explicit one.
    if settings.contains_key("cpu_workers") {
        next.engine_env.remove(CPU_WORKERS_ENV);
    }
    *config = next;
    Ok(changed)
}

// ---------------------------------------------------------------------------------------------------------- files

/// Write `leleka.json` (and `strata.json`, which carries the context the API advertises) atomically with mode 0600.
pub fn persist(paths: &Paths, config: &RunConfig) -> Result<(), String> {
    crate::supervisor::write_private(&paths.run_config(), &to_file_text(config))
        .map_err(|error| format!("cannot write {}: {error}", paths.run_config().display()))?;
    let strata = to_file_text(&config.strata_json());
    if std::fs::read_to_string(paths.strata_config())
        .ok()
        .as_deref()
        != Some(strata.as_str())
    {
        crate::supervisor::write_private(&paths.strata_config(), &strata).map_err(|error| {
            format!("cannot write {}: {error}", paths.strata_config().display())
        })?;
    }
    Ok(())
}

/// `--persist` when no supervisor runs: edit the files directly.
pub fn persist_offline(
    paths: &Paths,
    settings: &Map<String, Value>,
) -> Result<Vec<String>, String> {
    let mut config = RunConfig::read(&paths.run_config())?;
    let changed = record_settings(&mut config, settings)?;
    persist(paths, &config)?;
    Ok(changed)
}

fn write_json(path: &std::path::Path, value: &impl Serialize) -> Result<(), String> {
    crate::supervisor::write_private(path, &to_file_text(value))
        .map_err(|error| format!("cannot write {}: {error}", path.display()))
}

/// Leave a request for the supervisor. A request still pending is not overwritten.
pub fn write_request(paths: &Paths, request: &Request) -> Result<(), String> {
    if paths.reconfigure_request().exists() {
        return Err("another reconfigure request is waiting for the supervisor".into());
    }
    let _ = std::fs::remove_file(paths.reconfigure_result());
    write_json(&paths.reconfigure_request(), request)
}

/// The supervisor takes the pending request (the file is removed so that it runs once). `Err`: it could not be read.
pub fn take_request(paths: &Paths) -> Option<Result<Request, String>> {
    let path = paths.reconfigure_request();
    let text = match std::fs::read_to_string(&path) {
        Ok(text) => text,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return None,
        Err(error) => {
            let _ = std::fs::remove_file(&path);
            return Some(Err(format!("cannot read the request: {error}")));
        }
    };
    let _ = std::fs::remove_file(&path);
    Some(
        serde_json::from_str::<Request>(&text)
            .map_err(|error| format!("invalid reconfigure request: {error}")),
    )
}

pub fn write_outcome(paths: &Paths, outcome: &Outcome) -> Result<(), String> {
    write_json(&paths.reconfigure_result(), outcome)
}

pub fn read_outcome(paths: &Paths, id: &str) -> Option<Outcome> {
    let text = std::fs::read_to_string(paths.reconfigure_result()).ok()?;
    serde_json::from_str::<Outcome>(&text)
        .ok()
        .filter(|outcome| outcome.id == id)
}

/// A request id that two invocations do not share.
pub fn new_request_id() -> String {
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos());
    format!("{}-{nanos}", std::process::id())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{config::Ports, facts::Memory, layout::Dirs, profile::KarSource};
    use std::collections::BTreeMap;

    fn gpu(total: u64, free: u64) -> Gpu {
        Gpu {
            index: 0,
            name: "NVIDIA GeForce RTX 5090".into(),
            driver: "595.99".into(),
            vram_total_mib: total,
            vram_free_mib: free,
            sm: Some(120),
        }
    }

    fn host(cores: u32, ram_gib: u64, avail_gib: u64, gpus: Vec<Gpu>) -> Facts {
        Facts {
            cpu_cores: cores,
            memory: Memory {
                total: ram_gib * GIB,
                available: avail_gib * GIB,
                swap_total: 0,
            },
            gpus,
            ..Facts::default()
        }
    }

    /// The server as `leleka up` left it (no preset): the dedicated profile of the RTX 5090.
    fn server_config() -> RunConfig {
        let dirs = Dirs {
            prefix: "/opt/leleka".into(),
            state: "/var/lib/leleka/state".into(),
            assets: "/data".into(),
        };
        let ports = Ports {
            api: "127.0.0.1:8081".into(),
            engine: "127.0.0.1:18766".into(),
            daemon: "127.0.0.1:18080".into(),
        };
        let mut profile = Profile::builtin("rtx5090-32g").unwrap();
        profile.memfd_extents = crate::profile::MemfdExtents::Full; // the tests describe the full copy; the shipped profile is `ple_only`
        // `up` resolved the dedicated preset's worker count into the environment
        let env = BTreeMap::from([(CPU_WORKERS_ENV.to_owned(), "15".to_owned())]);
        let mut config = RunConfig::new(&dirs, ports, 0, profile.clone(), env);
        config.base_profile = Some(profile);
        config
    }

    fn request(budget: Option<u64>, preset: Option<Preset>, settings: Value) -> Request {
        Request {
            id: "t".into(),
            gpu_budget_gib: budget,
            preset,
            settings: settings.as_object().cloned().unwrap_or_default(),
            persist: false,
        }
    }

    fn big_host() -> Facts {
        host(32, 121, 100, vec![gpu(32607, 32100)])
    }

    #[test]
    fn runtime_settings_become_profile_fields_with_the_engines_ranges() {
        let mut profile = Profile::builtin("rtx5090-32g").unwrap();
        let settings = json!({
            "context_tokens": 131072, "prefill_capacity": 4096, "kv_resident": 0, "prefix_cache_mib": "20480",
            "prefix_cache_tail": "reply", "prefix_cache_block": 4096, "prefix_retention_min": 30, "cpu_workers": 6, "spec_min_p": 0.5
        });
        let changed = apply_settings(&mut profile, settings.as_object().unwrap()).unwrap();
        for name in [
            "context_tokens",
            "prefill_capacity",
            "prefix_cache_mib",
            "prefix_cache_block",
            "prefix_retention_min",
            "cpu_workers",
            "spec_min_p",
        ] {
            assert!(changed.iter().any(|c| c == name), "{name} in {changed:?}");
        }
        assert_eq!(
            (
                profile.context_tokens,
                profile.prefill_capacity,
                profile.kv_resident
            ),
            (131072, Some(4096), Some(0))
        );
        assert_eq!(profile.memory.prefix_cache_mib.as_deref(), Some("20480"));
        assert_eq!(profile.memory.prefix_cache_tail.as_deref(), Some("reply"));
        assert_eq!(
            (
                profile.memory.prefix_cache_block,
                profile.memory.prefix_retention_min
            ),
            (Some(4096), Some(30))
        );
        assert_eq!(
            profile.engine_env.get(CPU_WORKERS_ENV).map(String::as_str),
            Some("6")
        );
        assert_eq!(profile.spec_min_p, Some(0.5));
        // the same document again changes nothing
        assert!(
            apply_settings(&mut profile, settings.as_object().unwrap())
                .unwrap()
                .is_empty()
        );
        // and they reach the engine as flags and environment
        let config = RunConfig::new(
            &Dirs {
                prefix: "/p".into(),
                state: "/s".into(),
                assets: "/a".into(),
            },
            Ports {
                api: "127.0.0.1:1".into(),
                engine: "127.0.0.1:2".into(),
                daemon: "127.0.0.1:3".into(),
            },
            0,
            profile,
            BTreeMap::new(),
        );
        let args = config.engine_args(crate::config::KarArg::Fd).join(" ");
        assert!(
            args.contains("--context-tokens 131072")
                && args.contains("--original-prefill-capacity 4096"),
            "{args}"
        );
        assert!(
            args.contains("--kv-resident 0") && args.contains("--prefix-cache-mib 20480"),
            "{args}"
        );
        assert!(
            args.contains("--prefix-cache-tail reply")
                && args.contains("--prefix-cache-block 4096"),
            "{args}"
        );
        assert!(args.contains("--spec-min-p 0.5"), "{args}");
        let env = config.engine_environment();
        assert_eq!(
            env.get("LELEKA_PREFIX_RETENTION_S").map(String::as_str),
            Some("1800")
        );
        assert_eq!(env.get(CPU_WORKERS_ENV).map(String::as_str), Some("6"));
    }

    #[test]
    fn invalid_settings_change_nothing_and_say_why() {
        for (bad, why) in [
            (json!({"context_tokens": 0}), "context_tokens"),
            (json!({"context_tokens": 300000}), "context_tokens"),
            (json!({"context_tokens": "big"}), "whole number"),
            (json!({"prefill_capacity": 5000}), "prefill_capacity"),
            (json!({"kv_resident": 1000}), "kv_resident"),
            (json!({"cpu_workers": 0}), "cpu_workers"),
            (json!({"cpu_workers": 65}), "cpu_workers"),
            (json!({"spec_min_p": 1.5}), "spec_min_p"),
            (json!({"prefix_cache_tail": "always"}), "prefix_cache_tail"),
            (json!({"prefix_cache_mib": "lots"}), "prefix_cache_mib"),
            (json!({"prefix_cache_block": 300}), "multiple of 256"),
            (
                json!({"prefill_capacity": 4096, "prefix_cache_block": 8192}),
                "larger than the prefill chunk",
            ),
            (json!({"nonsense": 1}), "unknown setting"),
        ] {
            let mut profile = Profile::builtin("rtx5090-32g").unwrap();
            let before = profile.clone();
            let error = apply_settings(&mut profile, bad.as_object().unwrap()).unwrap_err();
            assert!(error.contains(why), "{bad}: {error}");
            assert_eq!(profile, before, "{bad} must change nothing");
        }
    }

    #[test]
    fn the_prefix_cache_can_be_switched_off_and_a_member_alone_turns_it_on() {
        let mut profile = Profile::builtin("rtx5090-32g").unwrap();
        // a `ple_only` profile refuses an `auto` cache (the freed RAM would be refilled); the full form accepts it
        profile.memfd_extents = crate::profile::MemfdExtents::Full;
        profile.memory.prefix_cache_mib = None;
        apply_settings(
            &mut profile,
            json!({"prefix_cache_tail": "prompt"}).as_object().unwrap(),
        )
        .unwrap();
        assert_eq!(
            profile.memory.prefix_cache_mib.as_deref(),
            Some("auto"),
            "the engine opens an auto cache for a lone member"
        );
        apply_settings(
            &mut profile,
            json!({"prefix_cache_mib": "off"}).as_object().unwrap(),
        )
        .unwrap();
        assert_eq!(profile.memory.prefix_cache_mib.as_deref(), Some("0"));
        profile.memory.prefix_cache_block = Some(512);
        let mut config = server_config();
        config.profile = profile;
        let args = config.engine_args(crate::config::KarArg::Fd).join(" ");
        assert!(
            !args.contains("--prefix-cache-block"),
            "a block is not passed while the cache is off: {args}"
        );
    }

    #[test]
    fn a_budget_change_is_planned_against_the_host_and_keeps_everything_else() {
        let config = server_config();
        let planned = plan(
            &config,
            &request(Some(24), None, json!({})),
            &big_host(),
            true,
        )
        .unwrap();
        assert!(!planned.unchanged);
        assert_eq!(planned.config.profile.gpu_budget_bytes, 24 * GIB);
        assert_eq!(
            planned
                .config
                .base_profile
                .as_ref()
                .unwrap()
                .gpu_budget_bytes,
            24 * GIB
        );
        assert_eq!(
            planned.config.profile.context_tokens,
            config.profile.context_tokens
        );
        assert_eq!(planned.config.preset, Preset::Dedicated);
        let args = planned
            .config
            .engine_args(crate::config::KarArg::Fd)
            .join(" ");
        assert!(
            args.contains(&format!("--gpu-budget {}", 24 * GIB)),
            "{args}"
        );
        // the same budget again is a no-op, not a five-minute restart
        // (the shipped 5090 budget is 31,299 MiB, which a whole-GiB request cannot restate: the no-op is checked on the 24 GiB just planned)
        let same = plan(
            &planned.config,
            &request(Some(24), None, json!({})),
            &big_host(),
            true,
        )
        .unwrap();
        assert!(same.unchanged, "the profile already has a 24 GiB budget");
    }

    #[test]
    fn the_workstation_preset_applies_and_dedicated_undoes_it() {
        let config = server_config();
        let to_workstation = plan(
            &config,
            &request(None, Some(Preset::Workstation), json!({})),
            &big_host(),
            true,
        )
        .unwrap();
        let ws = &to_workstation.config;
        assert_eq!(ws.preset, Preset::Workstation);
        assert_eq!(
            ws.profile.gpu_budget_bytes,
            29 * GIB,
            "32100 MiB free minus the 2 GiB left to the desktop"
        );
        assert_eq!(ws.profile.memory.soft_floor_mib, Some(16384));
        assert_eq!(
            ws.engine_env.get(CPU_WORKERS_ENV).map(String::as_str),
            Some("15")
        );
        // back: the unmodified profile is restored from the recorded base
        let back = plan(
            ws,
            &request(None, Some(Preset::Dedicated), json!({})),
            &big_host(),
            true,
        )
        .unwrap();
        assert_eq!(back.config.profile, config.profile);
        assert_eq!(back.config.preset, Preset::Dedicated);
        // `--gpu-budget-gib N --preset workstation`: the explicit budget is what the engine gets, if the preset allows it
        let both = plan(
            &config,
            &request(Some(24), Some(Preset::Workstation), json!({})),
            &big_host(),
            true,
        )
        .unwrap();
        assert_eq!(both.config.profile.gpu_budget_bytes, 24 * GIB);
        assert_eq!(both.config.preset, Preset::Workstation);
        assert_eq!(both.config.profile.memory.soft_floor_mib, Some(16384));
    }

    #[test]
    fn an_old_installation_without_a_recorded_base_cannot_undo_the_workstation_preset() {
        let mut config = server_config();
        config.base_profile = None;
        config.preset = Preset::Workstation;
        let error = plan(
            &config,
            &request(None, Some(Preset::Dedicated), json!({})),
            &big_host(),
            true,
        )
        .unwrap_err();
        assert!(error.contains("leleka up --preset dedicated"), "{error}");
        // staying on workstation, or going to it from dedicated, works without a base
        assert!(
            plan(
                &config,
                &request(Some(20), None, json!({})),
                &big_host(),
                true
            )
            .is_ok()
        );
        config.preset = Preset::Dedicated;
        assert!(
            plan(
                &config,
                &request(None, Some(Preset::Workstation), json!({})),
                &big_host(),
                true
            )
            .is_ok()
        );
    }

    #[test]
    fn unsafe_values_are_refused_by_the_planner() {
        let config = server_config();
        let refused = |request: Request, facts: &Facts, resident: bool| {
            plan(&config, &request, facts, resident).unwrap_err()
        };
        // more than the card has
        let error = refused(request(Some(40), None, json!({})), &big_host(), true);
        assert!(error.contains("does not fit the 32607 MiB"), "{error}");
        // not a budget at all
        assert!(refused(request(Some(0), None, json!({})), &big_host(), true).contains("1..1024"));
        assert!(
            refused(request(Some(5000), None, json!({})), &big_host(), true).contains("1..1024")
        );
        // another process holds the card (checked once the engine is stopped)
        let busy = host(32, 121, 100, vec![gpu(32607, 9000)]);
        let error = refused(request(Some(24), None, json!({})), &busy, true);
        assert!(
            error.contains("9000 MiB free") && error.contains("needs"),
            "{error}"
        );
        // the optimistic view, used before the engine is stopped, does not charge the engine's own VRAM
        assert!(
            plan(
                &config,
                &request(Some(24), None, json!({})),
                &optimistic(&busy),
                true
            )
            .is_ok()
        );
        // the workstation preset on a card that is mostly taken is a problem, not a silent shrink
        let taken = host(32, 121, 100, vec![gpu(32607, 12000)]);
        let error = refused(
            request(None, Some(Preset::Workstation), json!({})),
            &taken,
            true,
        );
        assert!(error.contains("workstation preset"), "{error}");
        // an explicit budget the preset cannot give
        let error = refused(
            request(Some(30), Some(Preset::Workstation), json!({})),
            &big_host(),
            true,
        );
        assert!(error.contains("asks for more"), "{error}");
        // a bad runtime setting riding along refuses the whole request
        assert!(
            refused(
                request(Some(24), None, json!({"cpu_workers": 99})),
                &big_host(),
                true
            )
            .contains("cpu_workers")
        );
        // a host too small to keep the sealed archive and the preset's free memory: refused rather than switched to the file form
        let small = host(32, 64, 10, vec![gpu(32607, 32100)]);
        let error = refused(
            request(None, Some(Preset::Workstation), json!({})),
            &small,
            true,
        );
        assert!(
            error.contains("file-backed form") || error.contains("leleka up"),
            "{error}"
        );
    }

    #[test]
    fn the_resident_archive_is_not_charged_twice_to_the_host() {
        // 121 GiB host, 66 GiB available *with* the 55 GB memfd already resident (what the supervisor sees): fits the dedicated preset
        let config = server_config();
        assert!(
            plan(
                &config,
                &request(Some(20), None, json!({})),
                &host(32, 121, 66, vec![gpu(32607, 32100)]),
                true
            )
            .is_ok()
        );
        // a profile that reads the archive from a file keeps charging it to the planner as before
        let mut file = server_config();
        file.profile.kar_source = KarSource::File;
        file.base_profile = Some(file.profile.clone());
        assert!(
            plan(
                &file,
                &request(Some(20), None, json!({})),
                &host(32, 121, 40, vec![gpu(32607, 32100)]),
                false
            )
            .is_ok()
        );
    }

    #[test]
    fn recording_settings_updates_the_profile_and_the_base_and_lets_an_explicit_worker_count_win() {
        let mut config = plan(
            &server_config(),
            &request(None, Some(Preset::Workstation), json!({})),
            &big_host(),
            true,
        )
        .unwrap()
        .config;
        assert_eq!(
            config.engine_env.get(CPU_WORKERS_ENV).map(String::as_str),
            Some("15")
        );
        let changed = record_settings(
            &mut config,
            json!({"context_tokens": 65536, "cpu_workers": 5})
                .as_object()
                .unwrap(),
        )
        .unwrap();
        assert_eq!(
            changed,
            vec!["context_tokens".to_owned(), "cpu_workers".to_owned()]
        );
        assert_eq!(config.profile.context_tokens, 65536);
        assert_eq!(config.base_profile.as_ref().unwrap().context_tokens, 65536);
        assert_eq!(
            config
                .engine_environment()
                .get(CPU_WORKERS_ENV)
                .map(String::as_str),
            Some("5")
        );
        // an invalid document leaves the configuration alone
        let before = config.clone();
        assert!(
            record_settings(
                &mut config,
                json!({"context_tokens": 0}).as_object().unwrap()
            )
            .is_err()
        );
        assert_eq!(config, before);
        // switching preset afterwards keeps the explicit setting
        let again = plan(
            &config,
            &request(None, Some(Preset::Dedicated), json!({})),
            &big_host(),
            true,
        )
        .unwrap()
        .config;
        assert_eq!(again.profile.context_tokens, 65536);
        assert_eq!(
            again
                .engine_environment()
                .get(CPU_WORKERS_ENV)
                .map(String::as_str),
            Some("5")
        );
    }

    #[test]
    fn the_request_and_answer_files_round_trip_and_a_request_runs_once() {
        let root = std::env::temp_dir().join(format!("leleka-reconf-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let dirs = Dirs {
            prefix: root.join("p"),
            state: root.join("s"),
            assets: root.join("a"),
        };
        let paths = dirs.paths();
        std::fs::create_dir_all(paths.run_dir()).unwrap();
        assert!(take_request(&paths).is_none());
        let asked = request(
            Some(24),
            Some(Preset::Workstation),
            json!({"context_tokens": 65536}),
        );
        write_request(&paths, &asked).unwrap();
        assert!(
            write_request(&paths, &asked)
                .unwrap_err()
                .contains("waiting")
        );
        assert_eq!(take_request(&paths).unwrap().unwrap(), asked);
        assert!(take_request(&paths).is_none(), "the file is consumed");
        // a corrupt request is reported, not retried forever
        std::fs::write(paths.reconfigure_request(), "{not json").unwrap();
        assert!(
            take_request(&paths)
                .unwrap()
                .unwrap_err()
                .contains("invalid")
        );
        assert!(!paths.reconfigure_request().exists());
        let outcome = Outcome {
            id: asked.id.clone(),
            state: State::Refused,
            message: "no".into(),
            effective: None,
            persisted: false,
        };
        write_outcome(&paths, &outcome).unwrap();
        assert_eq!(read_outcome(&paths, &asked.id), Some(outcome));
        assert_eq!(read_outcome(&paths, "other"), None);
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn persisting_writes_a_private_config_that_reads_back_and_refreshes_the_api_context() {
        let root = std::env::temp_dir().join(format!("leleka-persist-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let dirs = Dirs {
            prefix: root.join("p"),
            state: root.join("s"),
            assets: root.join("a"),
        };
        let paths = dirs.paths();
        std::fs::create_dir_all(paths.run_dir()).unwrap();
        let mut config = server_config();
        config.prefix = dirs.prefix.display().to_string();
        config.state = dirs.state.display().to_string();
        config.assets = dirs.assets.display().to_string();
        persist(&paths, &config).unwrap();
        let changed = persist_offline(
            &paths,
            json!({"context_tokens": 100000, "prefix_cache_tail": "prompt"})
                .as_object()
                .unwrap(),
        )
        .unwrap();
        assert_eq!(changed.len(), 2);
        let back = RunConfig::read(&paths.run_config()).unwrap();
        assert_eq!(back.profile.context_tokens, 100000);
        assert_eq!(
            back.profile.memory.prefix_cache_tail.as_deref(),
            Some("prompt")
        );
        let strata: Value =
            serde_json::from_str(&std::fs::read_to_string(paths.strata_config()).unwrap()).unwrap();
        assert_eq!(strata["runtime"]["max_context"], 100000);
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mode = std::fs::metadata(paths.run_config())
                .unwrap()
                .permissions()
                .mode()
                & 0o777;
            assert_eq!(mode, 0o600);
        }
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn the_effective_summary_names_the_numbers_in_force() {
        let summary = effective(&server_config());
        // the 5090 profile ships 32819404800 bytes (31,299 MiB, "31,300 MiB" in the slots-footprint notes), the budget the dense-slab slot gain needs
        assert_eq!(
            summary["gpu_budget_gib"],
            32819404800_f64 / (1u64 << 30) as f64
        );
        assert_eq!(summary["preset"], "dedicated");
        assert_eq!(summary["context_tokens"], 262144);
        assert_eq!(summary["cpu_workers"], 15);
    }
}
