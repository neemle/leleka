//! Planning a reconfigure against the host, persisting it and the request and answer files.

use super::{
    CPU_WORKERS_ENV, Facts, GIB, Gpu, MIB, Map, Outcome, Paths, Planned, Preset, Profile, Request, ResourcePlan,
    RunConfig, Serialize, Value, apply_settings, gpu_of, resources, to_file_text,
};

/// The new configuration for `request`, or why the host cannot take it.
///
/// `archive_resident`: the supervisor holds the sealed archive memfd. Its pages already count against the host's
/// available RAM, so the planner is told they are there (it would otherwise charge the archive twice and decide the
/// host is too small), and a plan that would switch to the file-backed form is refused: the held memfd would be wasted
/// and the new form was never verified for this installation (`leleka up` decides that).
pub fn plan(
    config: &RunConfig,
    request: &Request,
    facts: &Facts,
    archive_resident: bool,
) -> Result<Planned, String> {
    let preset = request.preset.unwrap_or(config.preset);
    let base = requested_base(config, request, preset)?;
    let mut profile = base.clone();
    let seen = seen_host(facts, &profile, archive_resident);
    let gpu = gpu_of(&seen, config.gpu).cloned();
    let resources = resources::compute(&seen, gpu.as_ref(), &profile, preset);
    check_resources(&resources, request, preset, archive_resident)?;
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
        check_gpu_fits(&profile, gpu)?;
    }
    Ok(planned(config, (profile, base, env, preset), resources))
}

/// The host as the planner sees it: the archive memfd the supervisor holds already counts against the available RAM.
fn seen_host(facts: &Facts, profile: &Profile, archive_resident: bool) -> Facts {
    if archive_resident {
        resources::with_resident_bytes(facts, profile.memfd_bytes())
    } else {
        facts.clone()
    }
}

/// The new configuration, and whether it differs from the one in force.
fn planned(
    config: &RunConfig,
    (profile, base, env, preset): (
        Profile,
        Profile,
        std::collections::BTreeMap<String, String>,
        Preset,
    ),
    resources: ResourcePlan,
) -> Planned {
    let mut next = config.clone();
    next.profile = profile;
    next.base_profile = Some(base);
    next.preset = preset;
    next.engine_env = env;
    let unchanged = next.profile == config.profile
        && next.preset == config.preset
        && next.engine_env == config.engine_env;
    Planned {
        config: next,
        resources,
        unchanged,
    }
}

/// The profile the request starts from: the recorded base (or the profile in force), with the settings and the budget
/// applied.
fn requested_base(
    config: &RunConfig,
    request: &Request,
    preset: Preset,
) -> Result<Profile, String> {
    let mut base = match &config.base_profile {
        Some(base) => base.clone(),
        None if config.preset == Preset::Workstation && preset != Preset::Workstation => {
            return Err(format!(
                "this installation did not record its profile before the {} preset changed it, so {} cannot be \
                restored here: run `leleka up --preset {}`",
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
    Ok(base)
}

/// What the host leaves to the engine must hold the request: no problems, the budget asked for, the form of the
/// archive.
fn check_resources(
    resources: &ResourcePlan,
    request: &Request,
    preset: Preset,
    archive_resident: bool,
) -> Result<(), String> {
    if !resources.problems.is_empty() {
        return Err(resources.problems.join("; "));
    }
    if let Some(requested) = request.gpu_budget_gib
        && resources.gpu_budget_bytes < requested * GIB
    {
        return Err(format!(
            "the {} preset leaves {:.1} GiB of VRAM to the engine and --gpu-budget-gib {requested} asks for more: \
            lower the budget or use --preset dedicated",
            preset.as_str(),
            resources.gpu_budget_bytes as f64 / GIB as f64
        ));
    }
    if resources.mapped_resident_gib.is_some() && archive_resident {
        return Err(format!(
            "this host cannot keep the sealed archive and the {} preset's free memory at once, which would need the \
            file-backed form; run `leleka up --preset {}` to change the form",
            preset.as_str(),
            preset.as_str()
        ));
    }
    Ok(())
}

/// The budget of the profile must fit the card and what is free on it.
fn check_gpu_fits(profile: &Profile, gpu: &Gpu) -> Result<(), String> {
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
    Ok(())
}

/// `--persist` without a restart: the live engine already runs with `settings`; fold them into the configuration.
/// Returns the names that changed.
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

pub(super) fn write_json(path: &std::path::Path, value: &impl Serialize) -> Result<(), String> {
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
