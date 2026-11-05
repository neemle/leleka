//! Moved out of the parent module by STRA-338: fn reconcile.

#[allow(unused_imports)]
use super::*;

pub(super) async fn reconcile(args: &[String]) -> Result<Value, String> {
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
