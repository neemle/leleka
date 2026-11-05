//! Moved out of the parent module by STRA-338: fn run, fn reconcile_arguments.

#[allow(unused_imports)]
use super::*;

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

pub(super) fn reconcile_arguments(args: &[String]) -> Result<BTreeMap<String, String>, String> {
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
