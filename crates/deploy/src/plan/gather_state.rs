//! Read the host state (installed files, service, expert profile) into the planning context.

use super::{
    BINARIES, BTreeMap, CUBLAS_BYTES, Context, ExpertProfileState, Facts, KarSource, Manifest, Mode, ModeChoice, Needs,
    Path, PathBuf, Paths, ProbeRequest, Profile, Report, RunConfig, UnitScopeTag, UpOptions, evaluate,
    missing_asset_bytes, probe, resolve, resolve_mode,
};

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

pub(super) fn user_session_available(var: crate::env_settings::EnvLookup) -> bool {
    var("XDG_RUNTIME_DIR").is_some_and(|dir| Path::new(&dir).join("systemd").exists())
}

pub fn gather(opts: &UpOptions, var: crate::env_settings::EnvLookup) -> Context {
    let paths = opts.dirs.paths();
    let bin_src = opts.bin_src.clone().unwrap_or_else(current_bin_dir);
    let installed = paths.bin_dir();
    let binary_dir = probed_binary_dir(&bin_src, &installed);
    let facts = probe(&probe_request(opts, &paths, &binary_dir));
    let manifest = Manifest::find(&binary_dir);
    let gpu = facts.gpus.iter().find(|g| g.index == opts.gpu);
    let mut profile = tuned_profile(opts, gpu);
    let mode = resolve_mode(chosen_mode(opts), &facts, user_session_available(var));
    let service_user = service_user_of(opts, &mode, var);
    let has_sm86 = sm86_of(&manifest);
    let installs = !same_dir(&bin_src, &installed);
    let mut needs = base_needs(opts, &paths, &facts, &mode, (installs, has_sm86));
    let (config, report) = configured(opts, &facts, gpu, &mut profile, &mut needs);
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

/// Probe the source of the binaries, or the installed copy when the source has none (re-run after install).
fn probed_binary_dir(bin_src: &Path, installed: &Path) -> PathBuf {
    if BINARIES.iter().all(|b| bin_src.join(b).is_file()) {
        bin_src.to_path_buf()
    } else {
        installed.to_path_buf()
    }
}

/// Does the build carry sm_86 kernels, when a manifest says?
fn sm86_of(manifest: &Option<Result<Manifest, String>>) -> Option<bool> {
    manifest
        .as_ref()
        .and_then(|m| m.as_ref().ok())
        .map(Manifest::has_sm86)
}

/// The configuration and the preflight report, when the profile is usable.
fn configured(
    opts: &UpOptions,
    facts: &Facts,
    gpu: Option<&crate::facts::Gpu>,
    profile: &mut Result<Profile, String>,
    needs: &mut Needs,
) -> (Option<RunConfig>, Option<Report>) {
    match profile {
        Ok(p) => {
            let (config, report) = configure_engine(opts, facts, gpu, p, needs);
            (Some(config), Some(report))
        }
        Err(_) => (None, None),
    }
}

fn probe_request(opts: &UpOptions, paths: &Paths, binary_dir: &Path) -> ProbeRequest {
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
    ProbeRequest {
        dirs: vec![
            ("assets".into(), opts.dirs.assets.clone()),
            ("state".into(), opts.dirs.state.clone()),
            ("prefix".into(), opts.dirs.prefix.clone()),
        ],
        ports,
        binary_dir: Some(binary_dir.to_path_buf()),
        binaries: BINARIES.iter().map(|b| b.to_string()).collect(),
        extra_library_dirs,
    }
}

/// The profile of the options with the budget and context overrides applied, or why it is refused.
fn tuned_profile(opts: &UpOptions, gpu: Option<&crate::facts::Gpu>) -> Result<Profile, String> {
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
    profile
}

/// An inherited sealed archive means the service runs in the foreground under whoever holds the descriptor.
fn chosen_mode(opts: &UpOptions) -> ModeChoice {
    if opts.kar_fd.is_some() && opts.mode == ModeChoice::Auto {
        ModeChoice::Foreground
    } else {
        opts.mode
    }
}

fn service_user_of(opts: &UpOptions, mode: &Mode, var: crate::env_settings::EnvLookup) -> String {
    if matches!(mode, Mode::Systemd(UnitScopeTag::System)) {
        opts.service_user
            .clone()
            .unwrap_or_else(|| "leleka".to_owned())
    } else {
        var("USER")
            .or_else(|| var("LOGNAME"))
            .unwrap_or_else(|| "root".to_owned())
    }
}

/// The needs of the host checks before a profile is considered. `binaries`: whether the binaries are installed from
/// another directory, and whether the build carries sm_86 kernels (when a manifest says).
fn base_needs(
    opts: &UpOptions,
    paths: &Paths,
    facts: &Facts,
    mode: &Mode,
    binaries: (bool, Option<bool>),
) -> Needs {
    let (shards, kar) = missing_asset_bytes(paths);
    Needs {
        gpu_index: opts.gpu,
        assets_dir: opts.dirs.assets.clone(),
        state_dir: opts.dirs.state.clone(),
        prefix_dir: opts.dirs.prefix.clone(),
        shard_bytes_missing: missing_bytes(opts, facts, shards),
        kar_bytes_missing: missing_bytes(opts, facts, kar),
        install_binaries: binaries.0,
        may_install_cublas: cublas_installable(opts, facts),
        cublas_download_bytes: CUBLAS_BYTES,
        wants_systemd: matches!(mode, Mode::Systemd(_)),
        service_ports: service_ports(opts),
        require_binaries: true,
        binary_has_sm86: binaries.1,
        service_running: service_running(paths),
        kar_fd_inherited: opts.kar_fd.is_some(),
        api_bind_open: api_bind_is_open(opts),
        expert_profile: None,
        resources: None,
    }
}

/// The bytes of an asset that `up` has to fetch: none where it does not fetch.
fn missing_bytes(opts: &UpOptions, facts: &Facts, bytes: u64) -> u64 {
    if fetches_assets(opts, facts) {
        bytes
    } else {
        0
    }
}

fn cublas_installable(opts: &UpOptions, facts: &Facts) -> bool {
    opts.install_cublas && opts.cublas_dir.is_none() && facts.os != "windows"
}

/// Does the API listen on an address other than loopback?
fn api_bind_is_open(opts: &UpOptions) -> bool {
    crate::config::probe_address(&opts.ports.api).is_some_and(|a| !a.ip().is_loopback())
}

/// Windows never fetches or builds: the model volume is copied in (the plan blocks with the reason when it is not).
fn fetches_assets(opts: &UpOptions, facts: &Facts) -> bool {
    opts.fetch && facts.os != "windows"
}

fn service_ports(opts: &UpOptions) -> Vec<(String, u16)> {
    vec![
        ("api".into(), port_of(&opts.ports.api)),
        ("engine".into(), port_of(&opts.ports.engine)),
        ("gateway".into(), port_of(&opts.ports.daemon)),
    ]
}

/// With a usable profile: the resources the host leaves it, the engine environment, the configuration and the
/// preflight report.
fn configure_engine(
    opts: &UpOptions,
    facts: &Facts,
    gpu: Option<&crate::facts::Gpu>,
    p: &mut Profile,
    needs: &mut Needs,
) -> (RunConfig, Report) {
    // `kar_source: none` never needs the archive (and never builds it)
    if p.kar_source == KarSource::None {
        needs.kar_bytes_missing = 0;
    }
    needs.expert_profile = expert_tier_need(opts, p);
    let mut engine_env = BTreeMap::new();
    let base_profile = p.clone();
    let planned_host = host_for_planning(opts, facts, p);
    let resources = crate::resources::compute(&planned_host, gpu, p, opts.preset);
    crate::resources::apply(
        &resources,
        p,
        &mut engine_env,
        opts.gpu_budget_gib.is_some(),
    );
    needs.resources = Some(resources);
    add_expert_tier_environment(opts, p, needs, &mut engine_env);
    let config = run_config(opts, p, engine_env, base_profile);
    let report = evaluate(facts, p, needs);
    (config, report)
}

/// The state of the expert table, unless the operator opted out of the tier.
fn expert_tier_need(opts: &UpOptions, p: &Profile) -> Option<ExpertProfileState> {
    if opts.no_expert_tier && p.expert_profile.is_some() {
        Some(ExpertProfileState::OptedOut)
    } else {
        expert_profile_state(p, &opts.dirs.assets)
    }
}

/// An inherited sealed archive is already resident: it is not part of what the engine still needs from the host.
fn host_for_planning(opts: &UpOptions, facts: &Facts, p: &Profile) -> Facts {
    if opts.kar_fd.is_some() {
        crate::resources::with_resident_bytes(facts, p.memfd_bytes())
    } else {
        facts.clone()
    }
}

fn run_config(
    opts: &UpOptions,
    p: &Profile,
    engine_env: BTreeMap<String, String>,
    base_profile: Profile,
) -> RunConfig {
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
    config
}

/// The tier is configured whenever it is intended (any state but the explicit opt-out): a missing or wrong table is
/// provisioned by the `expert-profile` step, which runs before the configuration is written and blocks `up`
/// when it cannot succeed. At every start the supervisor re-checks the digest (`expert_profile::start_environment`).
fn add_expert_tier_environment(
    opts: &UpOptions,
    p: &Profile,
    needs: &Needs,
    engine_env: &mut BTreeMap<String, String>,
) {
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
