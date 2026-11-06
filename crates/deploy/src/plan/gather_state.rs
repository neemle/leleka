//! Read the host state (installed files, service, expert profile) into the planning context.

#[allow(unused_imports)]
use super::*;

pub(super) fn current_bin_dir() -> PathBuf {
    std::env::current_exe()
        .ok()
        .and_then(|exe| exe.parent().map(Path::to_path_buf))
        .unwrap_or_else(|| PathBuf::from("."))
}

pub fn expert_profile_state(profile: &Profile, assets: &Path) -> Option<ExpertProfileState> {
    use crate::expert_profile::{FileState, expected_digest, file_state};
    let relative = profile.expert_profile.as_ref()?;
    Some(
        match file_state(&assets.join(relative), expected_digest(profile)) {
            FileState::Absent => ExpertProfileState::Absent,
            FileState::Valid => ExpertProfileState::Valid,
            FileState::WrongDigest { .. } => ExpertProfileState::WrongDigest,
        },
    )
}

pub fn sha256_hex(bytes: &[u8]) -> String {
    use sha2::{Digest, Sha256};
    hex::encode(Sha256::digest(bytes))
}

/// Is the supervisor of this state directory alive? (`run/status.json` names its pid.)
pub fn service_running(paths: &Paths) -> bool {
    let Ok(text) = std::fs::read_to_string(paths.status_file()) else {
        return false;
    };
    let Ok(value) = serde_json::from_str::<serde_json::Value>(&text) else {
        return false;
    };
    let pid = value.get("supervisor_pid").and_then(|v| v.as_u64());
    let phase = value.get("phase").and_then(|v| v.as_str()).unwrap_or("");
    matches!(pid, Some(pid) if process_alive(pid)) && !matches!(phase, "stopped" | "failed")
}

#[cfg(not(windows))]
pub(super) fn process_alive(pid: u64) -> bool {
    Path::new(&format!("/proc/{pid}")).exists()
}

#[cfg(windows)]
pub(super) fn process_alive(pid: u64) -> bool {
    u32::try_from(pid).is_ok_and(crate::winsys::process_alive)
}

pub(super) fn user_session_available(var: &dyn Fn(&str) -> Option<String>) -> bool {
    var("XDG_RUNTIME_DIR").is_some_and(|dir| Path::new(&dir).join("systemd").exists())
}

pub fn gather(opts: &UpOptions, var: &dyn Fn(&str) -> Option<String>) -> Context {
    let paths = opts.dirs.paths();
    let bin_src = opts.bin_src.clone().unwrap_or_else(current_bin_dir);
    let installed = paths.bin_dir();
    // Probe the source of the binaries, or the installed copy when the source has none (re-run after install).
    let binary_dir = if BINARIES.iter().all(|b| bin_src.join(b).is_file()) {
        bin_src.clone()
    } else {
        installed.clone()
    };
    let mut extra_library_dirs: Vec<PathBuf> = Vec::new();
    if let Some(dir) = &opts.cublas_dir {
        extra_library_dirs.push(dir.clone());
    } else {
        extra_library_dirs.push(paths.cublas_dir());
    }
    let ports: Vec<u16> = [&opts.ports.api, &opts.ports.engine, &opts.ports.daemon]
        .iter()
        .filter_map(|p| p.rsplit(':').next()?.parse().ok())
        .collect();
    let request = ProbeRequest {
        dirs: vec![
            ("assets".into(), opts.dirs.assets.clone()),
            ("state".into(), opts.dirs.state.clone()),
            ("prefix".into(), opts.dirs.prefix.clone()),
        ],
        ports,
        binary_dir: Some(binary_dir.clone()),
        binaries: BINARIES.iter().map(|b| b.to_string()).collect(),
        extra_library_dirs,
    };
    let facts = probe(&request);
    let manifest = Manifest::find(&binary_dir);
    let gpu = facts.gpus.iter().find(|g| g.index == opts.gpu);
    let mut profile = resolve(opts.profile.as_deref(), gpu);
    if let Ok(p) = &mut profile {
        if let Some(gib) = opts.gpu_budget_gib {
            p.gpu_budget_bytes = gib << 30;
        }
        if let Some(tokens) = opts.context_tokens {
            p.context_tokens = tokens;
        }
        if let Err(message) = p.validate() {
            profile = Err(message);
        }
    }
    let choice = if opts.kar_fd.is_some() && opts.mode == ModeChoice::Auto {
        ModeChoice::Foreground
    } else {
        opts.mode
    };
    let mode = resolve_mode(choice, &facts, user_session_available(var));
    let service_user = if matches!(mode, Mode::Systemd(UnitScopeTag::System)) {
        opts.service_user
            .clone()
            .unwrap_or_else(|| "leleka".to_owned())
    } else {
        var("USER")
            .or_else(|| var("LOGNAME"))
            .unwrap_or_else(|| "root".to_owned())
    };
    let (shards, kar) = missing_asset_bytes(&paths);
    let installed_same_dir = same_dir(&bin_src, &installed);
    let mut needs = Needs {
        gpu_index: opts.gpu,
        assets_dir: opts.dirs.assets.clone(),
        state_dir: opts.dirs.state.clone(),
        prefix_dir: opts.dirs.prefix.clone(),
        // Windows never fetches or builds: the model volume is copied in (the plan blocks with the reason when it is not).
        shard_bytes_missing: if opts.fetch && facts.os != "windows" {
            shards
        } else {
            0
        },
        kar_bytes_missing: if opts.fetch && facts.os != "windows" {
            kar
        } else {
            0
        },
        install_binaries: !installed_same_dir,
        may_install_cublas: opts.install_cublas
            && opts.cublas_dir.is_none()
            && facts.os != "windows",
        cublas_download_bytes: CUBLAS_BYTES,
        wants_systemd: matches!(mode, Mode::Systemd(_)),
        service_ports: vec![
            ("api".into(), port_of(&opts.ports.api)),
            ("engine".into(), port_of(&opts.ports.engine)),
            ("gateway".into(), port_of(&opts.ports.daemon)),
        ],
        require_binaries: true,
        binary_has_sm86: manifest
            .as_ref()
            .and_then(|m| m.as_ref().ok())
            .map(Manifest::has_sm86),
        service_running: service_running(&paths),
        kar_fd_inherited: opts.kar_fd.is_some(),
        api_bind_open: crate::config::probe_address(&opts.ports.api)
            .is_some_and(|a| !a.ip().is_loopback()),
        expert_profile: None,
        resources: None,
    };
    let (config, report) = match &mut profile {
        Ok(p) => {
            // `kar_source: none` never needs the archive (and never builds it)
            if p.kar_source == KarSource::None {
                needs.kar_bytes_missing = 0;
            }
            needs.expert_profile = if opts.no_expert_tier && p.expert_profile.is_some() {
                Some(ExpertProfileState::OptedOut)
            } else {
                expert_profile_state(p, &opts.dirs.assets)
            };
            let mut engine_env = BTreeMap::new();
            let base_profile = p.clone();
            // An inherited sealed archive is already resident: it is not part of what the engine still needs from the host.
            let planned_host = if opts.kar_fd.is_some() {
                crate::resources::with_resident_bytes(&facts, p.memfd_bytes())
            } else {
                facts.clone()
            };
            let resources = crate::resources::compute(&planned_host, gpu, p, opts.preset);
            crate::resources::apply(
                &resources,
                p,
                &mut engine_env,
                opts.gpu_budget_gib.is_some(),
            );
            needs.resources = Some(resources);
            // The tier is configured whenever it is intended (any state but the explicit opt-out): a missing or wrong table is
            // provisioned by the `expert-profile` step, which runs before the configuration is written and blocks `up`
            // when it cannot succeed. At every start the supervisor re-checks the digest (`expert_profile::start_environment`).
            if needs.expert_profile != Some(ExpertProfileState::OptedOut)
                && let Some(relative) = &p.expert_profile
            {
                engine_env.insert(
                    crate::expert_profile::SLOTS_ENV.to_owned(),
                    "auto".to_owned(),
                );
                engine_env.insert(
                    crate::expert_profile::PROFILE_ENV.to_owned(),
                    opts.dirs.assets.join(relative).display().to_string(),
                );
            }
            let mut config = RunConfig::new(
                &opts.dirs,
                opts.ports.clone(),
                opts.gpu,
                p.clone(),
                engine_env,
            );
            config.preset = opts.preset;
            config.expert_tier = !opts.no_expert_tier;
            config.base_profile = Some(base_profile);
            let report = evaluate(&facts, p, &needs);
            (Some(config), Some(report))
        }
        Err(_) => (None, None),
    };
    Context {
        opts: opts.clone(),
        facts,
        paths,
        bin_src,
        manifest,
        profile,
        mode,
        service_user,
        config,
        report,
        needs,
    }
}

pub(super) fn port_of(address: &str) -> u16 {
    address
        .rsplit(':')
        .next()
        .and_then(|p| p.parse().ok())
        .unwrap_or(0)
}

pub(super) fn same_dir(a: &Path, b: &Path) -> bool {
    match (a.canonicalize(), b.canonicalize()) {
        (Ok(a), Ok(b)) => a == b,
        _ => a == b,
    }
}
