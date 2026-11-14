//! The `service-switch reconcile` command: reads the journal of an interrupted transaction, checks it against the
//! catalog and the recorded digests, observes which service runs and records the outcome.

use super::{BTreeMap, Catalog, Digest, Path, PathBuf, Profile, Sha256, Value, discover, json, reconcile_arguments};
#[cfg(unix)]
use super::{storage, validate_auto};

#[cfg(unix)]
use storage::{Journal, read};

pub(super) async fn reconcile(args: &[String]) -> Result<Value, String> {
    let args = reconcile_arguments(args)?;
    if !cfg!(target_os = "linux") {
        return Err("reconciliation requires Linux systemd user services".into());
    }
    #[cfg(unix)]
    {
        reconcile_journal(&args).await
    }
    #[cfg(not(unix))]
    Err("reconciliation requires Linux".into())
}

/// The interrupted transaction, acknowledged by the caller, and the catalog it ran against.
#[cfg(unix)]
struct Interrupted {
    path: PathBuf,
    bytes: Vec<u8>,
    sha: String,
    prior: Value,
    catalog: Catalog,
}

#[cfg(unix)]
async fn reconcile_journal(args: &BTreeMap<String, String>) -> Result<Value, String> {
    let state = Path::new(&args["--state-dir"]);
    let mut journal = Journal::reconciliation(state)?;
    let found = load_interrupted(args, state)?;
    let (target, digests) = found.verified_target()?;
    let current = discover(&found.catalog).await?;
    let readiness = current_readiness(&found.catalog, &current).await?;
    if found.moved_since(target, &digests, &current).await? {
        return Err("state changed during reconciliation; no record written".into());
    }
    journal.value = found.record(&current);
    journal.phase("reconciled")?;
    Ok(found.result(&current, readiness))
}

#[cfg(unix)]
fn load_interrupted(args: &BTreeMap<String, String>, state: &Path) -> Result<Interrupted, String> {
    let path = state.join("transaction.json");
    let bytes = read(&path, true, 65536)?;
    let sha = hex::encode(Sha256::digest(&bytes));
    if sha != args["--expected-journal-sha"] {
        return Err("journal acknowledgment mismatch; no reconciliation recorded".into());
    }
    let prior: Value = serde_json::from_slice(&bytes).map_err(|_| "invalid transaction journal")?;
    if prior["schema_version"] != 1 || !interrupted_phase(&prior) {
        return Err("reconciliation requires a known interrupted phase".into());
    }
    let catalog = recorded_catalog(Path::new(&args["--catalog"]), &prior)?;
    Ok(Interrupted {
        path,
        bytes,
        sha,
        prior,
        catalog,
    })
}

/// The catalog file, which must be the one the interrupted transaction recorded.
#[cfg(unix)]
fn recorded_catalog(path: &Path, prior: &Value) -> Result<Catalog, String> {
    let catalog_bytes = read(path, true, 65536)?;
    if prior["catalog_sha256"] != hex::encode(Sha256::digest(&catalog_bytes)) {
        return Err("catalog differs from interrupted transaction".into());
    }
    let catalog: Catalog =
        serde_json::from_slice(&catalog_bytes).map_err(|_| "invalid native catalog")?;
    if catalog.schema_version != 1 || catalog.profiles.is_empty() || catalog.profiles.len() > 16 {
        return Err("invalid catalog schema/count".into());
    }
    Ok(catalog)
}

#[cfg(unix)]
fn interrupted_phase(prior: &Value) -> bool {
    matches!(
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
}

#[cfg(unix)]
impl Interrupted {
    /// The journal's target profile with the config digests of the whole catalog, checked against the journal.
    fn verified_target(&self) -> Result<(&Profile, BTreeMap<String, String>), String> {
        let target = self.prior["to"]
            .as_str()
            .and_then(|id| self.catalog.profiles.get(id))
            .ok_or("journal target absent from catalog")?;
        let digests = validate_auto(&self.catalog, target)?;
        for (id_field, sha_field) in [
            ("from", "previous_config_sha256"),
            ("to", "target_config_sha256"),
        ] {
            self.check_recorded(id_field, sha_field, &digests)?;
        }
        Ok((target, digests))
    }

    fn check_recorded(
        &self,
        id_field: &str,
        sha_field: &str,
        digests: &BTreeMap<String, String>,
    ) -> Result<(), String> {
        let prior = &self.prior;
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
        Ok(())
    }

    /// The service, the catalog or the journal changed while readiness was awaited.
    async fn moved_since(
        &self,
        target: &Profile,
        digests: &BTreeMap<String, String>,
        current: &Option<(String, u32)>,
    ) -> Result<bool, String> {
        Ok(discover(&self.catalog).await? != *current
            || validate_auto(&self.catalog, target)? != *digests
            || read(&self.path, true, 65536)? != self.bytes)
    }

    fn record(&self, current: &Option<(String, u32)>) -> Value {
        let prior = &self.prior;
        json!({"schema_version":1,"catalog_sha256":prior["catalog_sha256"],
            "prior_journal_sha256":self.sha,"prior_phase":prior["phase"],"from":prior["from"],"to":prior["to"],
            "verified_profile":current.as_ref().map(|(id,_)|id),"verified_pid":current.as_ref().map(|(_,pid)|pid)})
    }

    fn result(&self, current: &Option<(String, u32)>, readiness: Option<Value>) -> Value {
        json!({"reconciled":true,"lifecycle_action_requested":false,"profile":current.as_ref().map(|(id,_)|id),
            "pid":current.as_ref().map(|(_,pid)|pid),"prior_journal_sha256":self.sha,"readiness":readiness})
    }
}

/// Wait for the readiness of the service that is running, if any.
#[cfg(unix)]
async fn current_readiness(
    catalog: &Catalog,
    current: &Option<(String, u32)>,
) -> Result<Option<Value>, String> {
    let Some((id, pid)) = current else {
        return Ok(None);
    };
    let waiter = crate::wait_ready::Waiter::new(&catalog.profiles[id].readiness())?;
    Ok(Some(waiter.wait(Some(*pid)).await?))
}
