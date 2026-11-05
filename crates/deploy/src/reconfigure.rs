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
mod tests;
