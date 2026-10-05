//! Explicit transaction between installed native user services. Never replay an
//! interrupted lifecycle operation; retained phases require reconciliation.
use serde::Deserialize;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::{
    collections::BTreeMap,
    path::{Path, PathBuf},
    time::Duration,
};

const USAGE: &str =
    "usage: strata-next service-switch --catalog FILE [--from ID] --to ID --state-dir ABSOLUTE_DIR";

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Catalog {
    schema_version: u32,
    profiles: BTreeMap<String, Profile>,
    #[serde(default = "provision_budget")]
    provision_timeout_s: u64,
}
fn provision_budget() -> u64 {
    3600
}
fn ready_budget() -> u64 {
    300
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Profile {
    unit: String,
    config: PathBuf,
    working_dir: PathBuf,
    url: String,
    model: String,
    key_file: Option<PathBuf>,
    #[serde(default = "ready_budget")]
    timeout_s: u64,
}
impl Profile {
    fn readiness(&self) -> Vec<String> {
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
    async fn control(&self, action: &str) -> Result<Value, String> {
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
fn arguments(args: &[String]) -> Result<BTreeMap<String, String>, String> {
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
    if values.get("--from") == values.get("--to") {
        return Err("switch needs distinct previous and target profiles".into());
    }
    Ok(values)
}
fn pid(value: &Value) -> Result<u32, String> {
    if value["manager"]["active_state"] != "active" || value["manager"]["sub_state"] != "running" {
        return Err("previous managed service is not running".into());
    }
    value["manager"]["main_pid"]
        .as_u64()
        .and_then(|n| u32::try_from(n).ok())
        .filter(|n| *n > 0)
        .ok_or_else(|| "previous service PID invalid".into())
}
fn inactive(value: &Value) -> bool {
    value["manager"]["main_pid"] == 0 && value["manager"]["active_state"] == "inactive"
}

fn select_active(states: &[(String, Value)]) -> Result<Option<(String, u32)>, String> {
    let mut active = None;
    for (id, state) in states {
        if inactive(state) {
            continue;
        }
        let running = pid(state).map_err(|_| "catalog contains a failed, transitional or unknown service; reconcile before selection")?;
        if active.replace((id.clone(), running)).is_some() {
            return Err("multiple catalog services are active; selection is ambiguous".into());
        }
    }
    Ok(active)
}

async fn discover(catalog: &Catalog) -> Result<Option<(String, u32)>, String> {
    let mut states = Vec::new();
    for (id, profile) in &catalog.profiles {
        states.push((id.clone(), profile.control("status").await?));
    }
    select_active(&states)
}

#[cfg(unix)]
fn validate_auto(catalog: &Catalog, target: &Profile) -> Result<BTreeMap<String, String>, String> {
    use std::collections::BTreeSet;
    let mut units = BTreeSet::new();
    let mut paths = BTreeSet::new();
    let mut digests = BTreeMap::new();
    for (id, profile) in &catalog.profiles {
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
                "automatic selection needs distinct units/configs sharing one loopback origin"
                    .into(),
            );
        }
        digests.insert(id.clone(), storage::digest(&profile.config)?);
    }
    Ok(digests)
}

#[cfg(unix)]
mod storage {
    use super::*;
    use std::{
        fs::{self, File, OpenOptions},
        io::{Read, Write},
        os::unix::fs::{DirBuilderExt, MetadataExt, OpenOptionsExt},
    };
    pub(super) fn read(path: &Path, private: bool, max: u64) -> Result<Vec<u8>, String> {
        if !path.is_absolute() {
            return Err("profile paths must be absolute".into());
        }
        let file = OpenOptions::new()
            .read(true)
            .custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK)
            .open(path)
            .map_err(|_| "cannot open profile file")?;
        let meta = file.metadata().map_err(|_| "cannot inspect profile file")?;
        if !meta.is_file()
            || meta.uid() != unsafe { libc::geteuid() }
            || meta.mode() & if private { 0o077 } else { 0o022 } != 0
            || meta.len() > max
        {
            return Err(
                "profile file must be owned, regular, bounded and have safe permissions".into(),
            );
        }
        let mut bytes = Vec::new();
        file.take(max + 1)
            .read_to_end(&mut bytes)
            .map_err(|_| "cannot read profile file")?;
        if bytes.len() as u64 > max {
            return Err("profile file exceeds limit".into());
        }
        Ok(bytes)
    }
    pub(super) fn digest(path: &Path) -> Result<String, String> {
        Ok(hex::encode(Sha256::digest(read(path, false, 1024 * 1024)?)))
    }
    pub(super) struct Journal {
        dir: PathBuf,
        directory: File,
        _lock: File,
        pub(super) value: Value,
    }
    impl Journal {
        pub(super) fn open(path: &Path, value: Value) -> Result<Self, String> {
            Self::open_inner(path, value, false)
        }
        pub(super) fn reconciliation(path: &Path) -> Result<Self, String> {
            read(&path.join("transaction.json"), true, 65536)?;
            Self::open_inner(path, json!({}), true)
        }
        fn open_inner(path: &Path, value: Value, reconciliation: bool) -> Result<Self, String> {
            if !path.is_absolute() || path.file_name().is_none() {
                return Err("state directory must be absolute and non-root".into());
            }
            match fs::DirBuilder::new().mode(0o700).create(path) {
                Ok(()) => (),
                Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => (),
                Err(_) => {
                    return Err("cannot create private state directory; parent must exist".into());
                }
            }
            let m = fs::symlink_metadata(path).map_err(|_| "cannot inspect state directory")?;
            if !m.is_dir()
                || m.file_type().is_symlink()
                || m.uid() != unsafe { libc::geteuid() }
                || m.mode() & 0o777 != 0o700
            {
                return Err(
                    "state directory must be owned, private mode0700 and not a symlink".into(),
                );
            }
            let dir = path
                .canonicalize()
                .map_err(|_| "cannot resolve state directory")?;
            let lock = OpenOptions::new()
                .read(true)
                .write(true)
                .create(true)
                .truncate(false)
                .mode(0o600)
                .custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK)
                .open(dir.join("switch.lock"))
                .map_err(|_| "cannot open switch lock")?;
            let m = lock.metadata().map_err(|_| "cannot inspect switch lock")?;
            if !m.is_file() || m.uid() != unsafe { libc::geteuid() } || m.mode() & 0o077 != 0 {
                return Err("unsafe switch lock".into());
            }
            lock.try_lock()
                .map_err(|_| "another switch is running or lock is unavailable")?;
            let previous = dir.join("transaction.json");
            match fs::symlink_metadata(&previous) {
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => (),
                Err(_) => return Err("cannot inspect prior transaction".into()),
                Ok(_) => {
                    let prior: Value = serde_json::from_slice(&read(&previous, true, 65536)?)
                        .map_err(|_| "invalid prior transaction; reconcile explicitly")?;
                    if !reconciliation
                        && (prior["schema_version"] != 1
                            || !matches!(
                                prior["phase"].as_str(),
                                Some(
                                    "committed"
                                        | "rolled_back"
                                        | "preflight_failed"
                                        | "cold_failed"
                                        | "reused"
                                        | "reconciled"
                                )
                            ))
                    {
                        return Err("unfinished or unknown switch transaction; inspect services and archive journal only after explicit reconciliation".into());
                    }
                }
            }
            let directory = File::open(&dir).map_err(|_| "cannot open state directory")?;
            Ok(Self {
                dir,
                directory,
                _lock: lock,
                value,
            })
        }
        pub(super) fn phase(&mut self, phase: &str) -> Result<(), String> {
            self.value["phase"] = json!(phase);
            let bytes =
                serde_json::to_vec(&self.value).map_err(|_| "cannot encode switch journal")?;
            let temp = self.dir.join(format!(
                ".transaction-{}-{}.tmp",
                std::process::id(),
                std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .map_err(|_| "invalid clock")?
                    .as_nanos()
            ));
            let write = (|| -> std::io::Result<()> {
                let mut file = OpenOptions::new()
                    .write(true)
                    .create_new(true)
                    .mode(0o600)
                    .open(&temp)?;
                file.write_all(&bytes)?;
                file.sync_all()?;
                fs::rename(&temp, self.dir.join("transaction.json"))?;
                self.directory.sync_all()
            })();
            if write.is_err() {
                let _ = fs::remove_file(&temp);
                return Err(
                    "cannot durably record switch phase; no further action performed".into(),
                );
            }
            Ok(())
        }
    }
}

async fn prepare(profile: &Profile, budget: u64) -> Result<(), String> {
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
    for (key, _) in std::env::vars_os() {
        if key.to_string_lossy().starts_with("STRATA_") {
            command.env_remove(key);
        }
    }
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

pub async fn run(args: &[String]) -> Result<Value, String> {
    if args.first().is_some_and(|arg| arg == "reconcile") {
        return reconcile(&args[1..]).await;
    }
    let args = arguments(args)?;
    if !cfg!(target_os = "linux") {
        return Err("service-switch requires Linux systemd user services".into());
    }
    #[cfg(unix)]
    {
        use storage::{Journal, digest, read};
        let bytes = read(Path::new(&args["--catalog"]), true, 65536)?;
        let catalog: Catalog =
            serde_json::from_slice(&bytes).map_err(|_| "invalid native service catalog")?;
        if catalog.schema_version != 1
            || catalog.profiles.is_empty()
            || catalog.profiles.len() > 16
            || !(1..=86400).contains(&catalog.provision_timeout_s)
        {
            return Err("invalid catalog version/count/provision budget".into());
        }
        let to = &args["--to"];
        let new = catalog.profiles.get(to).ok_or("target profile absent")?;
        let auto = !args.contains_key("--from");
        let auto_digests = if auto {
            Some(validate_auto(&catalog, new)?)
        } else {
            None
        };
        let mut journal = Journal::open(
            Path::new(&args["--state-dir"]),
            json!({"schema_version":1,"from":args.get("--from"),"to":to,"catalog_sha256":hex::encode(Sha256::digest(&bytes))}),
        )?;
        let discovered = if auto {
            discover(&catalog).await?
        } else {
            None
        };
        let from = args
            .get("--from")
            .cloned()
            .or_else(|| discovered.as_ref().map(|(id, _)| id.clone()));
        if auto && from.as_ref() == Some(to) {
            let expected_pid = discovered.as_ref().unwrap().1;
            let readiness = crate::wait_ready::Waiter::new(&new.readiness())?
                .wait(Some(expected_pid))
                .await?;
            if discover(&catalog).await? != discovered
                || Some(validate_auto(&catalog, new)?) != auto_digests
            {
                return Err("catalog changed during readiness; selection refused".into());
            }
            journal.value["from"] = json!(to);
            journal.phase("reused")?;
            return Ok(json!({"profile":to,"reused":true,"switched":false,"readiness":readiness}));
        }
        if from.is_none() {
            journal.value["target_config_sha256"] = json!(digest(&new.config)?);
            journal.phase("preparing")?;
            if let Err(error) = prepare(new, catalog.provision_timeout_s).await {
                journal.phase("preflight_failed")?;
                return Err(error);
            }
            if discover(&catalog).await?.is_some()
                || Some(validate_auto(&catalog, new)?) != auto_digests
            {
                journal.phase("needs_reconciliation")?;
                return Err("catalog changed during cold preparation; target not started".into());
            }
            journal.phase("starting_target")?;
            if let Ok(target) = new.control("start-ready").await {
                journal.phase("committed")?;
                return Ok(
                    json!({"profile":to,"cold_started":true,"switched":false,"manager":target["manager"],"readiness":target["readiness"]}),
                );
            }
            journal.phase("stopping_failed_target")?;
            if !new.control("stop").await.as_ref().is_ok_and(inactive) {
                journal.phase("needs_reconciliation")?;
                return Err(
                    "cold start failed; target stop unconfirmed, reconcile services".into(),
                );
            }
            journal.phase("cold_failed")?;
            return Err("cold start failed; target stopped (cold_failed)".into());
        }
        let from = from.unwrap();
        let old = catalog
            .profiles
            .get(&from)
            .ok_or("previous profile absent")?;
        if [old, new]
            .iter()
            .any(|p| p.key_file.as_ref().is_some_and(|key| !key.is_absolute()))
        {
            return Err("catalog key_file paths must be absolute".into());
        }
        // Construct both clients before any admission or manager mutation.
        let old_ready = crate::wait_ready::Waiter::new(&old.readiness())?;
        let _ = crate::wait_ready::Waiter::new(&new.readiness())?;
        if old.unit == new.unit
            || reqwest::Url::parse(&old.url).ok() != reqwest::Url::parse(&new.url).ok()
            || old.config.canonicalize().ok() == new.config.canonicalize().ok()
        {
            return Err("profiles need distinct units/configs and the same loopback origin".into());
        }
        let old_sha = digest(&old.config)?;
        let new_sha = digest(&new.config)?;
        journal.value["from"] = json!(from);
        journal.value["previous_config_sha256"] = json!(old_sha);
        journal.value["target_config_sha256"] = json!(new_sha);
        let previous = old.control("status").await?;
        let old_pid = pid(&previous)?;
        if !inactive(&new.control("status").await?) {
            return Err("target service must be installed and inactive before switch".into());
        }
        old_ready.wait(Some(old_pid)).await?;
        journal.phase("preparing")?;
        if let Err(error) = prepare(new, catalog.provision_timeout_s).await {
            journal.phase("preflight_failed")?;
            return Err(error);
        }
        if digest(&old.config)? != old_sha
            || digest(&new.config)? != new_sha
            || pid(&old.control("status").await?)? != old_pid
            || !inactive(&new.control("status").await?)
            || (auto
                && (discover(&catalog).await? != discovered
                    || Some(validate_auto(&catalog, new)?) != auto_digests))
        {
            journal.phase("needs_reconciliation")?;
            return Err("profile or service changed during preparation; no drain requested".into());
        }
        journal.phase("draining_previous")?;
        if old.control("drain-stop").await.is_err() {
            journal.phase("needs_reconciliation")?;
            return Err(
                "previous drain/stop outcome needs reconciliation; target was not started".into(),
            );
        }
        journal.phase("starting_target")?;
        let target = if digest(&new.config)? == new_sha {
            new.control("start-ready").await
        } else {
            Err("target config changed".into())
        };
        if let Ok(target) = target {
            journal.phase("committed")?;
            return Ok(
                json!({"switched":true,"profile":to,"previous_profile":from,"manager":target["manager"],"readiness":target["readiness"]}),
            );
        }
        journal.phase("stopping_failed_target")?;
        let stopped = new.control("stop").await;
        if !stopped.as_ref().is_ok_and(inactive) {
            journal.phase("needs_reconciliation")?;
            return Err("target failed; target stop unconfirmed, previous restart withheld".into());
        }
        journal.phase("restoring_previous")?;
        if digest(&old.config)? != old_sha || old.control("start-ready").await.is_err() {
            journal.phase("needs_reconciliation")?;
            return Err(
                "target failed and previous readiness could not be restored; reconcile services"
                    .into(),
            );
        }
        journal.phase("rolled_back")?;
        Err(
            "target startup failed; previous native profile restored and ready (rolled_back)"
                .into(),
        )
    }
    #[cfg(not(unix))]
    Err("service-switch requires Linux".into())
}

fn reconcile_arguments(args: &[String]) -> Result<BTreeMap<String, String>, String> {
    const HELP: &str = "usage: service-switch reconcile --catalog FILE --state-dir DIR --expected-journal-sha SHA256";
    let mut result = BTreeMap::new();
    let (pairs, remainder) = args.as_chunks::<2>();
    if !remainder.is_empty() {
        return Err(HELP.into());
    }
    for [flag, value] in pairs {
        if !matches!(
            flag.as_str(),
            "--catalog" | "--state-dir" | "--expected-journal-sha"
        ) || result.insert(flag.clone(), value.clone()).is_some()
        {
            return Err(HELP.into());
        }
    }
    if result.len() != 3 {
        return Err(HELP.into());
    }
    let sha = &result["--expected-journal-sha"];
    if sha.len() != 64
        || !sha
            .bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
    {
        return Err("expected journal SHA must be 64 lowercase hex digits".into());
    }
    Ok(result)
}

async fn reconcile(args: &[String]) -> Result<Value, String> {
    let args = reconcile_arguments(args)?;
    if !cfg!(target_os = "linux") {
        return Err("reconciliation requires Linux systemd user services".into());
    }
    #[cfg(unix)]
    {
        use storage::{Journal, read};
        let state = Path::new(&args["--state-dir"]);
        let mut journal = Journal::reconciliation(state)?;
        let path = state.join("transaction.json");
        let bytes = read(&path, true, 65536)?;
        let sha = hex::encode(Sha256::digest(&bytes));
        if sha != args["--expected-journal-sha"] {
            return Err("journal acknowledgment mismatch; no reconciliation recorded".into());
        }
        let prior: Value =
            serde_json::from_slice(&bytes).map_err(|_| "invalid transaction journal")?;
        if prior["schema_version"] != 1
            || !matches!(
                prior["phase"].as_str(),
                Some(
                    "preparing"
                        | "draining_previous"
                        | "starting_target"
                        | "stopping_failed_target"
                        | "restoring_previous"
                        | "needs_reconciliation"
                )
            )
        {
            return Err("reconciliation requires a known interrupted phase".into());
        }
        let catalog_bytes = read(Path::new(&args["--catalog"]), true, 65536)?;
        if prior["catalog_sha256"] != hex::encode(Sha256::digest(&catalog_bytes)) {
            return Err("catalog differs from interrupted transaction".into());
        }
        let catalog: Catalog =
            serde_json::from_slice(&catalog_bytes).map_err(|_| "invalid native catalog")?;
        if catalog.schema_version != 1 || catalog.profiles.is_empty() || catalog.profiles.len() > 16
        {
            return Err("invalid catalog schema/count".into());
        }
        let target = prior["to"]
            .as_str()
            .and_then(|id| catalog.profiles.get(id))
            .ok_or("journal target absent from catalog")?;
        let digests = validate_auto(&catalog, target)?;
        for (id_field, sha_field) in [
            ("from", "previous_config_sha256"),
            ("to", "target_config_sha256"),
        ] {
            if let Some(id) = prior[id_field].as_str() {
                if !digests
                    .get(id)
                    .is_some_and(|digest| prior[sha_field].as_str() == Some(digest.as_str()))
                {
                    return Err(
                        "recorded configuration differs; reconcile configuration explicitly first"
                            .into(),
                    );
                }
            } else if !prior[id_field].is_null() {
                return Err("invalid recorded profile identity".into());
            }
        }
        let current = discover(&catalog).await?;
        let readiness = if let Some((id, pid)) = &current {
            Some(
                crate::wait_ready::Waiter::new(&catalog.profiles[id].readiness())?
                    .wait(Some(*pid))
                    .await?,
            )
        } else {
            None
        };
        if discover(&catalog).await? != current
            || validate_auto(&catalog, target)? != digests
            || read(&path, true, 65536)? != bytes
        {
            return Err("state changed during reconciliation; no record written".into());
        }
        journal.value = json!({"schema_version":1,"catalog_sha256":prior["catalog_sha256"],
            "prior_journal_sha256":sha,"prior_phase":prior["phase"],"from":prior["from"],"to":prior["to"],
            "verified_profile":current.as_ref().map(|(id,_)|id),"verified_pid":current.as_ref().map(|(_,pid)|pid)});
        journal.phase("reconciled")?;
        Ok(
            json!({"reconciled":true,"lifecycle_action_requested":false,"profile":current.as_ref().map(|(id,_)|id),
            "pid":current.as_ref().map(|(_,pid)|pid),"prior_journal_sha256":sha,"readiness":readiness}),
        )
    }
    #[cfg(not(unix))]
    Err("reconciliation requires Linux".into())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn reconciliation_requires_explicit_exact_digest_arguments() {
        let args = vec![
            "--catalog".into(),
            "/catalog".into(),
            "--state-dir".into(),
            "/state".into(),
            "--expected-journal-sha".into(),
            "a".repeat(64),
        ];
        assert!(reconcile_arguments(&args).is_ok());
        for digest in ["a".repeat(63), "A".repeat(64), "z".repeat(64)] {
            let mut bad = args.clone();
            bad[5] = digest;
            assert!(reconcile_arguments(&bad).is_err());
        }
        assert!(reconcile_arguments(&args[..5]).is_err());
        let mut duplicate = args.clone();
        duplicate.extend(args[..2].iter().cloned());
        assert!(reconcile_arguments(&duplicate).is_err());
    }
    #[test]
    fn explicit_distinct_profiles_and_strict_catalog() {
        assert!(arguments(&[]).is_err());
        let mut args = [
            "--catalog",
            "/catalog",
            "--from",
            "a",
            "--to",
            "b",
            "--state-dir",
            "/state",
        ]
        .map(str::to_owned);
        assert!(arguments(&args).is_ok());
        assert!(
            arguments(&[
                args[0].clone(),
                args[1].clone(),
                args[4].clone(),
                args[5].clone(),
                args[6].clone(),
                args[7].clone()
            ])
            .is_ok()
        );
        args[5] = "a".into();
        assert!(arguments(&args).is_err());
        assert!(serde_json::from_value::<Profile>(json!({"unit":"a","config":"/a","working_dir":"/a","url":"http://127.0.0.1","model":"a","env_file":"/unsupported"})).is_err());
    }
    #[test]
    fn selection_refuses_ambiguous_or_unsettled_manager_state() {
        let running =
            json!({"manager":{"main_pid":42,"active_state":"active","sub_state":"running"}});
        let stopped =
            json!({"manager":{"main_pid":0,"active_state":"inactive","sub_state":"dead"}});
        assert_eq!(
            select_active(&[("a".into(), stopped.clone())]).unwrap(),
            None
        );
        assert_eq!(
            select_active(&[("a".into(), stopped), ("b".into(), running.clone())]).unwrap(),
            Some(("b".into(), 42))
        );
        assert!(select_active(&[("a".into(), running.clone()), ("b".into(), running)]).is_err());
        for state in ["failed", "activating", "deactivating", "unknown"] {
            assert!(
                select_active(&[(
                    "a".into(),
                    json!({"manager":{"main_pid":0,"active_state":state}})
                )])
                .is_err()
            );
        }
    }
    #[cfg(unix)]
    #[test]
    fn durable_phases_lock_and_private_inputs_fail_closed() {
        use std::{
            fs,
            os::unix::fs::{PermissionsExt, symlink},
        };
        let root = std::env::temp_dir().join(format!(
            "strata-switch-test-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let mut journal = storage::Journal::open(&root, json!({"schema_version":1})).unwrap();
        assert!(storage::Journal::open(&root, json!({"schema_version":1})).is_err());
        journal.phase("preparing").unwrap();
        let path = root.join("transaction.json");
        let state: Value =
            serde_json::from_slice(&storage::read(&path, true, 65536).unwrap()).unwrap();
        assert_eq!(state["phase"], "preparing");
        journal.phase("rolled_back").unwrap();
        drop(journal);
        let mut journal = storage::Journal::open(&root, json!({"schema_version":1})).unwrap();
        journal.phase("starting_target").unwrap();
        drop(journal);
        assert!(storage::Journal::open(&root, json!({"schema_version":1})).is_err());
        let alias = root.join("alias");
        symlink(&path, &alias).unwrap();
        assert!(storage::read(&alias, true, 65536).is_err());
        assert!(storage::read(&path, true, 1).is_err());
        fs::set_permissions(&path, fs::Permissions::from_mode(0o644)).unwrap();
        assert!(storage::read(&path, true, 65536).is_err());
        assert!(storage::read(&path, false, 65536).is_ok());
        fs::remove_dir_all(root).unwrap();
    }
}
