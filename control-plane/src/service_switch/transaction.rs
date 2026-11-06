//! The unix body of `service-switch`: one transaction between two installed native user services (STRA-338).

#[allow(unused_imports)]
use super::*;
use crate::wait_ready::Waiter;
use storage::{Journal, digest, read};

type Discovered = Option<(String, u32)>;

/// What the switch measured about both profiles before it touched the previous service.
struct Snapshot {
    old_sha: String,
    new_sha: String,
    old_pid: u32,
}

/// The variables a switch threads through its stages.
struct Switch<'a> {
    catalog: &'a Catalog,
    to: &'a String,
    new: &'a Profile,
    auto: bool,
    auto_digests: Option<BTreeMap<String, String>>,
    discovered: Discovered,
    journal: Journal,
}

pub(super) async fn switch(args: &BTreeMap<String, String>) -> Result<Value, String> {
    let bytes = read(Path::new(&args["--catalog"]), true, 65536)?;
    let catalog = parse_catalog(&bytes)?;
    let (mut switch, from, reuse) = Switch::begin(args, &catalog, &bytes).await?;
    match from {
        _ if reuse => switch.reuse().await,
        None => switch.cold_start().await,
        Some(from) => switch.replace(from).await,
    }
}

fn open_journal(
    args: &BTreeMap<String, String>,
    to: &String,
    bytes: &[u8],
) -> Result<Journal, String> {
    Journal::open(
        Path::new(&args["--state-dir"]),
        json!({"schema_version":1,"from":args.get("--from"),"to":to,
            "catalog_sha256":hex::encode(Sha256::digest(bytes))}),
    )
}

fn parse_catalog(bytes: &[u8]) -> Result<Catalog, String> {
    let catalog: Catalog =
        serde_json::from_slice(bytes).map_err(|_| "invalid native service catalog")?;
    if catalog.schema_version != 1
        || catalog.profiles.is_empty()
        || catalog.profiles.len() > 16
        || !(1..=86400).contains(&catalog.provision_timeout_s)
    {
        return Err("invalid catalog version/count/provision budget".into());
    }
    Ok(catalog)
}

/// Both profiles must be usable together; returns the readiness client of the previous one.
fn pair_ready(old: &Profile, new: &Profile) -> Result<Waiter, String> {
    if [old, new]
        .iter()
        .any(|p| p.key_file.as_ref().is_some_and(|key| !key.is_absolute()))
    {
        return Err("catalog key_file paths must be absolute".into());
    }
    // Construct both clients before any admission or manager mutation.
    let old_ready = Waiter::new(&old.readiness())?;
    let _ = Waiter::new(&new.readiness())?;
    if old.unit == new.unit
        || reqwest::Url::parse(&old.url).ok() != reqwest::Url::parse(&new.url).ok()
        || old.config.canonicalize().ok() == new.config.canonicalize().ok()
    {
        return Err("profiles need distinct units/configs and the same loopback origin".into());
    }
    Ok(old_ready)
}

impl<'a> Switch<'a> {
    /// Open the journal and discover the running service; returns the switch, the source profile and the reuse flag.
    async fn begin(
        args: &'a BTreeMap<String, String>,
        catalog: &'a Catalog,
        bytes: &[u8],
    ) -> Result<(Self, Option<String>, bool), String> {
        let to = &args["--to"];
        let new = catalog.profiles.get(to).ok_or("target profile absent")?;
        let auto = !args.contains_key("--from");
        let auto_digests = auto.then(|| validate_auto(catalog, new)).transpose()?;
        let journal = open_journal(args, to, bytes)?;
        let discovered = if auto { discover(catalog).await? } else { None };
        let from = args
            .get("--from")
            .cloned()
            .or_else(|| discovered.as_ref().map(|(id, _)| id.clone()));
        let reuse = auto && from.as_ref() == Some(to);
        let switch = Switch {
            catalog,
            to,
            new,
            auto,
            auto_digests,
            discovered,
            journal,
        };
        Ok((switch, from, reuse))
    }

    /// The target is already the running service: verify it is ready and unchanged, then record it.
    async fn reuse(&mut self) -> Result<Value, String> {
        let expected_pid = self.discovered.as_ref().unwrap().1;
        let readiness = Waiter::new(&self.new.readiness())?
            .wait(Some(expected_pid))
            .await?;
        if self.catalog_changed().await? {
            return Err("catalog changed during readiness; selection refused".into());
        }
        self.journal.value["from"] = json!(self.to);
        self.journal.phase("reused")?;
        Ok(json!({"profile":self.to,"reused":true,"switched":false,"readiness":readiness}))
    }

    /// Discovery or the automatic-selection digests differ from what the transaction started with.
    async fn catalog_changed(&self) -> Result<bool, String> {
        Ok(discover(self.catalog).await? != self.discovered
            || Some(validate_auto(self.catalog, self.new)?) != self.auto_digests)
    }

    /// Provision the target; a failed provision is recorded as `preflight_failed`.
    async fn prepare_target(&mut self) -> Result<(), String> {
        if let Err(error) = prepare(self.new, self.catalog.provision_timeout_s).await {
            self.journal.phase("preflight_failed")?;
            return Err(error);
        }
        Ok(())
    }

    /// Nothing is running: provision and start the target.
    async fn cold_start(&mut self) -> Result<Value, String> {
        self.journal.value["target_config_sha256"] = json!(digest(&self.new.config)?);
        self.journal.phase("preparing")?;
        self.prepare_target().await?;
        if self.catalog_changed_during_cold_preparation().await? {
            return self.abort_cold_preparation().await;
        }
        self.journal.phase("starting_target")?;
        if let Ok(target) = self.new.control("start-ready").await {
            self.journal.phase("committed")?;
            return Ok(
                json!({"profile":self.to,"cold_started":true,"switched":false,
                "manager":target["manager"],"readiness":target["readiness"]}),
            );
        }
        self.cold_failed().await
    }

    /// Something appeared or changed in the catalog while the target was provisioned.
    async fn catalog_changed_during_cold_preparation(&self) -> Result<bool, String> {
        Ok(discover(self.catalog).await?.is_some()
            || Some(validate_auto(self.catalog, self.new)?) != self.auto_digests)
    }

    /// Record that the catalog needs reconciling and refuse to start the target.
    async fn abort_cold_preparation(&mut self) -> Result<Value, String> {
        self.journal.phase("needs_reconciliation")?;
        Err("catalog changed during cold preparation; target not started".into())
    }

    async fn cold_failed(&mut self) -> Result<Value, String> {
        self.journal.phase("stopping_failed_target")?;
        if !self.new.control("stop").await.as_ref().is_ok_and(inactive) {
            self.journal.phase("needs_reconciliation")?;
            return Err("cold start failed; target stop unconfirmed, reconcile services".into());
        }
        self.journal.phase("cold_failed")?;
        Err("cold start failed; target stopped (cold_failed)".into())
    }

    /// Replace the running `from` service by the target.
    async fn replace(&mut self, from: String) -> Result<Value, String> {
        let catalog: &Catalog = self.catalog;
        let old = catalog
            .profiles
            .get(&from)
            .ok_or("previous profile absent")?;
        let old_ready = pair_ready(old, self.new)?;
        let snapshot = self.snapshot(old, &from).await?;
        old_ready.wait(Some(snapshot.old_pid)).await?;
        self.prepare_replacement(old, &snapshot).await?;
        self.journal.phase("starting_target")?;
        if let Ok(target) = self.start_target(&snapshot).await {
            self.journal.phase("committed")?;
            return Ok(
                json!({"switched":true,"profile":self.to,"previous_profile":from,
                "manager":target["manager"],"readiness":target["readiness"]}),
            );
        }
        self.roll_back(old, &snapshot).await
    }

    /// Provision the target, confirm nothing moved, then drain the previous service.
    async fn prepare_replacement(
        &mut self,
        old: &Profile,
        snapshot: &Snapshot,
    ) -> Result<(), String> {
        self.journal.phase("preparing")?;
        self.prepare_target().await?;
        if self.changed_during_preparation(old, snapshot).await? {
            self.journal.phase("needs_reconciliation")?;
            return Err("profile or service changed during preparation; no drain requested".into());
        }
        self.drain_previous(old).await
    }

    /// Record both configs in the journal; the previous service must be up and the target inactive.
    async fn snapshot(&mut self, old: &Profile, from: &str) -> Result<Snapshot, String> {
        let old_sha = digest(&old.config)?;
        let new_sha = digest(&self.new.config)?;
        self.journal.value["from"] = json!(from);
        self.journal.value["previous_config_sha256"] = json!(old_sha);
        self.journal.value["target_config_sha256"] = json!(new_sha);
        let previous = old.control("status").await?;
        let old_pid = pid(&previous)?;
        if !inactive(&self.new.control("status").await?) {
            return Err("target service must be installed and inactive before switch".into());
        }
        Ok(Snapshot {
            old_sha,
            new_sha,
            old_pid,
        })
    }

    async fn changed_during_preparation(
        &self,
        old: &Profile,
        snapshot: &Snapshot,
    ) -> Result<bool, String> {
        Ok(self.configs_changed(old, snapshot)?
            || self.services_changed(old, snapshot).await?
            || (self.auto && self.catalog_changed().await?))
    }

    fn configs_changed(&self, old: &Profile, snapshot: &Snapshot) -> Result<bool, String> {
        Ok(digest(&old.config)? != snapshot.old_sha
            || digest(&self.new.config)? != snapshot.new_sha)
    }

    async fn services_changed(&self, old: &Profile, snapshot: &Snapshot) -> Result<bool, String> {
        Ok(pid(&old.control("status").await?)? != snapshot.old_pid
            || !inactive(&self.new.control("status").await?))
    }

    async fn drain_previous(&mut self, old: &Profile) -> Result<(), String> {
        self.journal.phase("draining_previous")?;
        if old.control("drain-stop").await.is_err() {
            self.journal.phase("needs_reconciliation")?;
            return Err(
                "previous drain/stop outcome needs reconciliation; target was not started".into(),
            );
        }
        Ok(())
    }

    async fn start_target(&self, snapshot: &Snapshot) -> Result<Value, String> {
        if digest(&self.new.config)? == snapshot.new_sha {
            self.new.control("start-ready").await
        } else {
            Err("target config changed".into())
        }
    }

    /// The target did not start: stop it and bring the previous service back.
    async fn roll_back(&mut self, old: &Profile, snapshot: &Snapshot) -> Result<Value, String> {
        self.journal.phase("stopping_failed_target")?;
        let stopped = self.new.control("stop").await;
        if !stopped.as_ref().is_ok_and(inactive) {
            self.journal.phase("needs_reconciliation")?;
            return Err("target failed; target stop unconfirmed, previous restart withheld".into());
        }
        self.journal.phase("restoring_previous")?;
        if digest(&old.config)? != snapshot.old_sha || old.control("start-ready").await.is_err() {
            self.journal.phase("needs_reconciliation")?;
            return Err(
                "target failed and previous readiness could not be restored; reconcile services"
                    .into(),
            );
        }
        self.journal.phase("rolled_back")?;
        Err(
            "target startup failed; previous native profile restored and ready (rolled_back)"
                .into(),
        )
    }
}
