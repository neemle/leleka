//! Moved out of the parent module by STRA-338: impl Request, fn whole, fn enable_prefix_cache, fn apply_settings, fn setting_view, fn effective ....

#[allow(unused_imports)]
use super::*;

impl Request {
    /// A budget or preset change needs a new engine process.
    pub fn needs_restart(&self) -> bool {
        self.gpu_budget_gib.is_some() || self.preset.is_some()
    }
}

// ---------------------------------------------------------------------------------------------------------- settings

pub(super) fn whole(value: &Value, name: &str) -> Result<u64, String> {
    value
        .as_u64()
        .ok_or_else(|| format!("{name} must be a whole number"))
}

/// The prefix-cache members imply the cache: the engine opens an `auto` cache when one of them is set while it is off.
pub(super) fn enable_prefix_cache(profile: &mut Profile) {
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
pub(super) fn setting_view(profile: &Profile, name: &str) -> Value {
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

pub(super) fn gpu_of(facts: &Facts, index: u32) -> Option<&Gpu> {
    facts.gpus.iter().find(|gpu| gpu.index == index)
}
