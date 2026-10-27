//! Bounded operator-owned journal. Never replay a command after restart.
use crate::{
    managed_worker::Profile,
    node::proto::{WorkerCommand, WorkerOperation},
};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::{
    collections::HashMap,
    fs::{File, OpenOptions},
    io::{Read, Write},
    path::Path,
};

const MAX_BYTES: u64 = 4 * 1024 * 1024;
pub(crate) type Entries = HashMap<String, (WorkerCommand, WorkerOperation)>;
pub(crate) struct Journal {
    file: File,
    bytes: u64,
}
#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Header {
    version: u32,
    profile_sha256: String,
}
#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Entry {
    id: String,
    action: i32,
    grace: u32,
    epoch: String,
    status: String,
    reason: String,
}
impl Journal {
    pub fn open(path: &Path, profile: &Profile) -> Result<(Self, Entries), String> {
        if !path.is_absolute() {
            return Err("journal path must be absolute".into());
        }
        let parent = path.parent().ok_or("journal parent required")?;
        let parent_meta =
            std::fs::symlink_metadata(parent).map_err(|_| "journal parent must exist")?;
        if !parent_meta.is_dir() || parent_meta.file_type().is_symlink() {
            return Err("journal parent must be a real private directory".into());
        }
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            if parent_meta.permissions().mode() & 0o077 != 0 {
                return Err("journal directory must have mode 0700".into());
            }
        }
        if let Ok(m) = std::fs::symlink_metadata(path)
            && (!m.is_file() || m.file_type().is_symlink())
        {
            return Err("journal must be a regular file".into());
        }
        let mut options = OpenOptions::new();
        options.create(true).read(true).append(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            options.mode(0o600);
        }
        let mut file = options.open(path).map_err(|_| "cannot open journal")?;
        file.try_lock()
            .map_err(|_| "journal already owned or locking unavailable")?;
        let meta = file.metadata().map_err(|_| "cannot inspect journal")?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::{MetadataExt, PermissionsExt};
            if meta.permissions().mode() & 0o077 != 0 || meta.nlink() != 1 {
                return Err("journal must be private and not hardlinked".into());
            }
        }
        if meta.len() > MAX_BYTES {
            return Err("journal size limit".into());
        }
        let digest = Sha256::digest(serde_json::to_vec(profile).map_err(|_| "invalid profile")?)
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect::<String>();
        let mut text = String::new();
        file.read_to_string(&mut text)
            .map_err(|_| "unreadable journal")?;
        let mut journal = Self {
            file,
            bytes: meta.len(),
        };
        if text.is_empty() {
            journal.line(&Header {
                version: 1,
                profile_sha256: digest,
            })?;
            #[cfg(unix)]
            File::open(parent)
                .and_then(|f| f.sync_all())
                .map_err(|_| "journal directory sync failed")?;
            return Ok((journal, HashMap::new()));
        }
        if !text.ends_with('\n') {
            return Err("incomplete journal; preserve for reconciliation".into());
        }
        let mut lines = text.lines();
        let header: Header = serde_json::from_str(lines.next().ok_or("missing journal header")?)
            .map_err(|_| "invalid journal header")?;
        if header.version != 1 || header.profile_sha256 != digest {
            return Err("journal profile/version mismatch".into());
        }
        let mut records: Entries = HashMap::new();
        for line in lines {
            let e: Entry = serde_json::from_str(line).map_err(|_| "invalid journal record")?;
            if uuid::Uuid::parse_str(&e.id).is_err()
                || e.epoch.len() > 128
                || e.reason.len() > 256
                || !(1..=2).contains(&e.action)
                || e.grace > 30000
                || (e.action == 1 && e.grace != 0)
                || ![
                    "accepted",
                    "running",
                    "succeeded",
                    "failed",
                    "indeterminate",
                ]
                .contains(&e.status.as_str())
            {
                return Err("invalid journal command".into());
            }
            let c = WorkerCommand {
                operation_id: e.id.clone(),
                action: e.action,
                drain_timeout_ms: e.grace,
                expected_epoch: e.epoch,
            };
            let r = WorkerOperation {
                operation_id: e.id.clone(),
                status: e.status,
                reason: e.reason,
            };
            if let Some((old, previous)) = records.get(&e.id) {
                if old != &c
                    || !matches!(
                        (previous.status.as_str(), r.status.as_str()),
                        ("accepted", "running" | "indeterminate")
                            | ("running", "succeeded" | "failed" | "indeterminate")
                    )
                {
                    return Err("invalid journal transition".into());
                }
            } else if r.status != "accepted" || records.len() >= 256 {
                return Err("invalid journal history".into());
            }
            records.insert(e.id, (c, r));
        }
        for (c, r) in records.values_mut() {
            if r.status == "accepted" || r.status == "running" {
                r.status = "indeterminate".into();
                r.reason = "node_restarted".into();
                journal.append(c, r)?;
            }
        }
        Ok((journal, records))
    }
    fn line(&mut self, value: &impl Serialize) -> Result<(), String> {
        let mut bytes = serde_json::to_vec(value).map_err(|_| "journal encoding failed")?;
        bytes.push(b'\n');
        if self.bytes + bytes.len() as u64 > MAX_BYTES {
            return Err("journal size limit".into());
        }
        self.file
            .write_all(&bytes)
            .and_then(|_| self.file.sync_all())
            .map_err(|_| "journal sync failed")?;
        self.bytes += bytes.len() as u64;
        Ok(())
    }
    pub fn append(&mut self, c: &WorkerCommand, r: &WorkerOperation) -> Result<(), String> {
        self.line(&Entry {
            id: c.operation_id.clone(),
            action: c.action,
            grace: c.drain_timeout_ms,
            epoch: c.expected_epoch.clone(),
            status: r.status.clone(),
            reason: r.reason.clone(),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    struct Temp(std::path::PathBuf);
    impl Temp {
        fn new() -> Self {
            let p = std::env::temp_dir().join(format!("strata-journal-{}", uuid::Uuid::new_v4()));
            std::fs::create_dir(&p).unwrap();
            #[cfg(unix)]
            {
                use std::os::unix::fs::PermissionsExt;
                std::fs::set_permissions(&p, std::fs::Permissions::from_mode(0o700)).unwrap();
            }
            Self(p)
        }
        fn file(&self) -> std::path::PathBuf {
            self.0.join("operations.jsonl")
        }
    }
    impl Drop for Temp {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }
    /// Open again after a handle was dropped. `flock` belongs to the open file description, and a child
    /// process that another test forks while the handle is open keeps that description alive until it
    /// calls exec, so the lock can outlive the `drop` by a few milliseconds under a parallel test run.
    /// Waiting for it is the test's job; the production rule (a held lock refuses) stays strict.
    fn reopen(path: &std::path::Path, profile: &Profile) -> Result<(Journal, Entries), String> {
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
        loop {
            match Journal::open(path, profile) {
                Err(error)
                    if error.contains("already owned") && std::time::Instant::now() < deadline =>
                {
                    std::thread::sleep(std::time::Duration::from_millis(10));
                }
                other => return other,
            }
        }
    }
    fn profile() -> Profile {
        Profile {
            schema_version: 1,
            id: "fixture".into(),
            model: "synthetic".into(),
            executable: std::env::current_exe().unwrap(),
            args: vec![],
            endpoint: "127.0.0.1:18999".parse().unwrap(),
            startup_timeout_ms: 1000,
            capabilities: vec!["responses".into()],
        }
    }
    fn command() -> WorkerCommand {
        WorkerCommand {
            operation_id: uuid::Uuid::new_v4().to_string(),
            action: 2,
            drain_timeout_ms: 0,
            expected_epoch: "original".into(),
        }
    }
    fn result(c: &WorkerCommand, status: &str) -> WorkerOperation {
        WorkerOperation {
            operation_id: c.operation_id.clone(),
            status: status.into(),
            reason: String::new(),
        }
    }
    #[test]
    fn terminal_history_survives_and_incomplete_is_not_replayed() {
        let t = Temp::new();
        let p = profile();
        let (mut j, _) = Journal::open(&t.file(), &p).unwrap();
        let completed = command();
        for s in ["accepted", "running", "succeeded"] {
            j.append(&completed, &result(&completed, s)).unwrap();
        }
        let interrupted = command();
        j.append(&interrupted, &result(&interrupted, "accepted"))
            .unwrap();
        drop(j);
        let (j, records) = reopen(&t.file(), &p).unwrap();
        assert_eq!(records[&completed.operation_id].1.status, "succeeded");
        assert_eq!(records[&interrupted.operation_id].1.status, "indeterminate");
        drop(j);
        let (_, again) = reopen(&t.file(), &p).unwrap();
        assert_eq!(again[&interrupted.operation_id].1.reason, "node_restarted");
    }
    #[test]
    fn exclusive_lock_profile_fingerprint_and_torn_tail_fail_closed() {
        let t = Temp::new();
        let p = profile();
        let (j, _) = Journal::open(&t.file(), &p).unwrap();
        assert!(Journal::open(&t.file(), &p).is_err());
        drop(j);
        let mut other = p.clone();
        other.args.push("changed".into());
        assert!(Journal::open(&t.file(), &other).is_err());
        OpenOptions::new()
            .append(true)
            .open(t.file())
            .unwrap()
            .write_all(b"{torn")
            .unwrap();
        assert!(Journal::open(&t.file(), &p).is_err());
        assert!(
            std::fs::read_to_string(t.file())
                .unwrap()
                .ends_with("{torn")
        );
    }
    #[test]
    fn impossible_history_and_limit_rejected() {
        let t = Temp::new();
        let p = profile();
        let (mut j, _) = Journal::open(&t.file(), &p).unwrap();
        let c = command();
        j.append(&c, &result(&c, "succeeded")).unwrap();
        drop(j);
        assert!(Journal::open(&t.file(), &p).is_err());
        let file = t.0.join("oversized");
        let f = File::create(&file).unwrap();
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            f.set_permissions(std::fs::Permissions::from_mode(0o600))
                .unwrap();
        }
        f.set_len(MAX_BYTES + 1).unwrap();
        drop(f);
        assert_eq!(
            Journal::open(&file, &p).err().unwrap(),
            "journal size limit"
        );
    }
    #[test]
    #[cfg(unix)] // Windows byte-range locks make the open journal unreadable for the comparison read; the leleka-cli journal is not part of serving
    fn append_failure_preserves_existing_evidence() {
        let t = Temp::new();
        let p = profile();
        let (mut j, _) = Journal::open(&t.file(), &p).unwrap();
        let before = std::fs::read(t.file()).unwrap();
        j.bytes = MAX_BYTES;
        let c = command();
        assert!(j.append(&c, &result(&c, "accepted")).is_err());
        drop(j);
        assert_eq!(std::fs::read(t.file()).unwrap(), before);
        assert!(reopen(&t.file(), &p).unwrap().1.is_empty());
    }
    #[tokio::test]
    async fn recovered_uncertainty_blocks_new_mutation_and_preserves_lookup() {
        let t = Temp::new();
        let p = profile();
        let (mut j, _) = Journal::open(&t.file(), &p).unwrap();
        let c = command();
        j.append(&c, &result(&c, "accepted")).unwrap();
        drop(j);
        drop(reopen(&t.file(), &p).unwrap());
        let g = p
            .gateway("synthetic-journal-token-32-bytes-value".into())
            .unwrap();
        let manager = crate::managed_worker::Manager::with_journal(p, g, Some(&t.file())).unwrap();
        assert_eq!(
            manager.operation(&c.operation_id).unwrap().status,
            "indeterminate"
        );
        assert_eq!(manager.state().reason, "reconciliation_required");
        assert_eq!(
            manager.submit(command()).unwrap_err().code(),
            tonic::Code::FailedPrecondition
        );
        assert_eq!(manager.submit(c).unwrap().status, "indeterminate");
        drop(manager);
        tokio::task::yield_now().await;
    }
}
