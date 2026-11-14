//! The profiles of a `service-switch`: the provision and readiness time budgets, the readiness and control calls of a
//! profile, the parsing of the switch arguments, the discovery of the running service and the provisioning of a target.

use super::{BTreeMap, Catalog, Duration, PathBuf, Profile, USAGE, Value, storage};
#[cfg(unix)]

pub(super) fn provision_budget() -> u64 {
    3600
}
pub(super) fn ready_budget() -> u64 {
    300
}
impl Profile {
    pub(super) fn readiness(&self) -> Vec<String> {
        let mut args = vec![
            "--url".into(),
            self.url.clone(),
            "--model".into(),
            self.model.clone(),
            "--timeout-s".into(),
            self.timeout_s.to_string(),
        ];
        if let Some(key) = &self.key_file {
            args.extend(["--key-file".into(), key.to_string_lossy().into_owned()]);
        }
        args
    }
    pub(super) async fn control(&self, action: &str) -> Result<Value, String> {
        let mut args = vec![
            action.into(),
            "--config".into(),
            self.config.to_string_lossy().into_owned(),
            "--working-dir".into(),
            self.working_dir.to_string_lossy().into_owned(),
            "--unit".into(),
            self.unit.clone(),
        ];
        if matches!(action, "start-ready" | "drain-stop") {
            let ready = self.readiness();
            for pair in ready.as_chunks::<2>().0 {
                args.extend([pair[0].replacen("--", "--ready-", 1), pair[1].clone()]);
            }
        }
        crate::service_install::control(&args).await
    }
}
/// `--from` and `--to`, when given, are 1..64 ASCII letters, digits, dashes or underscores.
fn check_profile_ids(values: &BTreeMap<String, String>) -> Result<(), String> {
    for key in ["--from", "--to"] {
        let Some(id) = values.get(key) else { continue };
        if id.is_empty()
            || id.len() > 64
            || !id
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || b"-_".contains(&b))
        {
            return Err("profile IDs need 1..64 ASCII letters, digits, dash or underscore".into());
        }
    }
    Ok(())
}

pub(super) fn arguments(args: &[String]) -> Result<BTreeMap<String, String>, String> {
    let mut values = BTreeMap::new();
    let mut iter = args.iter();
    while let Some(flag) = iter.next() {
        if !matches!(
            flag.as_str(),
            "--catalog" | "--from" | "--to" | "--state-dir"
        ) {
            return Err(USAGE.into());
        }
        if values
            .insert(flag.clone(), iter.next().ok_or(USAGE)?.clone())
            .is_some()
        {
            return Err(USAGE.into());
        }
    }
    if !["--catalog", "--to", "--state-dir"]
        .iter()
        .all(|k| values.contains_key(*k))
    {
        return Err(USAGE.into());
    }
    check_profile_ids(&values)?;
    if values.get("--from") == values.get("--to") {
        return Err("switch needs distinct previous and target profiles".into());
    }
    Ok(values)
}
pub(super) fn pid(value: &Value) -> Result<u32, String> {
    if value["manager"]["active_state"] != "active" || value["manager"]["sub_state"] != "running" {
        return Err("previous managed service is not running".into());
    }
    value["manager"]["main_pid"]
        .as_u64()
        .and_then(|n| u32::try_from(n).ok())
        .filter(|n| *n > 0)
        .ok_or_else(|| "previous service PID invalid".into())
}
pub(super) fn inactive(value: &Value) -> bool {
    value["manager"]["main_pid"] == 0 && value["manager"]["active_state"] == "inactive"
}

pub(super) fn select_active(states: &[(String, Value)]) -> Result<Option<(String, u32)>, String> {
    let mut active = None;
    for (id, state) in states {
        if inactive(state) {
            continue;
        }
        let running = pid(state).map_err(|_| {
            "catalog contains a failed, transitional or unknown service; reconcile \
            before selection"
        })?;
        if active.replace((id.clone(), running)).is_some() {
            return Err("multiple catalog services are active; selection is ambiguous".into());
        }
    }
    Ok(active)
}

pub(super) async fn discover(catalog: &Catalog) -> Result<Option<(String, u32)>, String> {
    let mut states = Vec::new();
    for (id, profile) in &catalog.profiles {
        states.push((id.clone(), profile.control("status").await?));
    }
    select_active(&states)
}

#[cfg(unix)]
/// A profile is eligible for automatic selection: absolute key file, valid readiness, and a unit and config of its
/// own on the same loopback origin as `target`.
fn check_auto_profile<'a>(
    profile: &'a Profile,
    target: &Profile,
    units: &mut std::collections::BTreeSet<&'a String>,
    paths: &mut std::collections::BTreeSet<PathBuf>,
) -> Result<(), String> {
    if profile.key_file.as_ref().is_some_and(|k| !k.is_absolute()) {
        return Err("catalog key_file paths must be absolute".into());
    }
    let _ = crate::wait_ready::Waiter::new(&profile.readiness())?;
    if !units.insert(&profile.unit)
        || !paths.insert(
            profile
                .config
                .canonicalize()
                .map_err(|_| "cannot resolve catalog config")?,
        )
        || reqwest::Url::parse(&profile.url).ok() != reqwest::Url::parse(&target.url).ok()
    {
        return Err(
            "automatic selection needs distinct units/configs sharing one loopback origin".into(),
        );
    }
    Ok(())
}

#[cfg(unix)]
pub(super) fn validate_auto(
    catalog: &Catalog,
    target: &Profile,
) -> Result<BTreeMap<String, String>, String> {
    use std::collections::BTreeSet;
    let mut units = BTreeSet::new();
    let mut paths = BTreeSet::new();
    let mut digests = BTreeMap::new();
    for (id, profile) in &catalog.profiles {
        check_auto_profile(profile, target, &mut units, &mut paths)?;
        digests.insert(id.clone(), storage::digest(&profile.config)?);
    }
    Ok(digests)
}

#[cfg(unix)]
/// The `provision --defer-memory-check` command for `profile`, with every `STRATA_` variable of this process removed.
fn provision_command(profile: &Profile) -> Result<tokio::process::Command, String> {
    use std::process::Stdio;
    let mut command = tokio::process::Command::new(
        std::env::current_exe().map_err(|_| "cannot locate native executable")?,
    );
    command
        .arg("provision")
        .arg("--config")
        .arg(&profile.config)
        .arg("--defer-memory-check")
        .current_dir(&profile.working_dir)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .kill_on_drop(true);
    for key in crate::env_settings::strata_variable_names() {
        command.env_remove(key);
    }
    Ok(command)
}

#[cfg(unix)]
pub(super) async fn prepare(profile: &Profile, budget: u64) -> Result<(), String> {
    let mut command = provision_command(profile)?;
    let mut child = command
        .spawn()
        .map_err(|_| "cannot start target provision")?;
    match tokio::time::timeout(Duration::from_secs(budget), child.wait()).await {
        Ok(Ok(status)) if status.success() => Ok(()),
        Ok(_) => Err("target provision failed before previous service drain".into()),
        Err(_) => {
            child
                .kill()
                .await
                .map_err(|_| "provision timed out; kill/reap failed")?;
            Err("target provision timed out before previous service drain".into())
        }
    }
}
