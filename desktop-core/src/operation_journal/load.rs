//! The checks `Journal::open` runs, one per stage: path, file, header and records.
use super::{Entries, Entry, Header, MAX_BYTES};
use crate::{
    managed_worker::Profile,
    node::proto::{WorkerCommand, WorkerOperation},
};
use sha2::{Digest, Sha256};
use std::{
    collections::HashMap,
    fs::{File, Metadata, OpenOptions},
    path::Path,
};

const STATUSES: [&str; 5] = [
    "accepted",
    "running",
    "succeeded",
    "failed",
    "indeterminate",
];

/// The parent must be a real private directory; returns it.
pub(super) fn check_parent(path: &Path) -> Result<&Path, String> {
    if !path.is_absolute() {
        return Err("journal path must be absolute".into());
    }
    let parent = path.parent().ok_or("journal parent required")?;
    let parent_meta = std::fs::symlink_metadata(parent).map_err(|_| "journal parent must exist")?;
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
    Ok(parent)
}

/// An existing journal must be a regular file.
pub(super) fn check_existing(path: &Path) -> Result<(), String> {
    if let Ok(m) = std::fs::symlink_metadata(path)
        && (!m.is_file() || m.file_type().is_symlink())
    {
        return Err("journal must be a regular file".into());
    }
    Ok(())
}

pub(super) fn open_file(path: &Path) -> Result<File, String> {
    let mut options = OpenOptions::new();
    options.create(true).read(true).append(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.mode(0o600);
    }
    Ok(options.open(path).map_err(|_| "cannot open journal")?)
}

/// Takes the ownership lock, then checks mode, hard links and size.
pub(super) fn lock_and_inspect(file: &File) -> Result<Metadata, String> {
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
    Ok(meta)
}

pub(super) fn profile_digest(profile: &Profile) -> Result<String, String> {
    let bytes = serde_json::to_vec(profile).map_err(|_| "invalid profile")?;
    Ok(Sha256::digest(bytes)
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect::<String>())
}

/// Header and records of a non-empty journal, with every transition checked.
pub(super) fn parse(text: &str, digest: &str) -> Result<Entries, String> {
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
        check_entry(&e)?;
        let id = e.id.clone();
        let pair = pair_of(e);
        check_history(&records, &pair)?;
        records.insert(id, pair);
    }
    Ok(records)
}

fn check_entry(e: &Entry) -> Result<(), String> {
    if uuid::Uuid::parse_str(&e.id).is_err()
        || e.epoch.len() > 128
        || e.reason.len() > 256
        || !(1..=2).contains(&e.action)
        || e.grace > 30000
        || (e.action == 1 && e.grace != 0)
        || !STATUSES.contains(&e.status.as_str())
    {
        return Err("invalid journal command".into());
    }
    Ok(())
}

fn pair_of(e: Entry) -> (WorkerCommand, WorkerOperation) {
    let c = WorkerCommand {
        operation_id: e.id.clone(),
        action: e.action,
        drain_timeout_ms: e.grace,
        expected_epoch: e.epoch,
    };
    let r = WorkerOperation {
        operation_id: e.id,
        status: e.status,
        reason: e.reason,
    };
    (c, r)
}

/// A record repeats its command and only moves forward; a new id starts as accepted within the bound.
fn check_history(records: &Entries, pair: &(WorkerCommand, WorkerOperation)) -> Result<(), String> {
    let (c, r) = pair;
    if let Some((old, previous)) = records.get(&c.operation_id) {
        if old != c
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
    Ok(())
}
