use super::{Path, USAGE};
use std::{
    fs::{File, OpenOptions},
    io::{Read, Write},
};

fn random() -> Result<[u8; 32], String> {
    let mut bytes = [0u8; 32];
    getrandom::fill(&mut bytes).map_err(|_| "OS random source failed; key not created")?;
    Ok(bytes)
}

fn existing(path: &Path) -> Result<bool, String> {
    match std::fs::symlink_metadata(path) {
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(false),
        Err(_) => {
            return Err("cannot open existing key safely; no replacement performed".into());
        }
        Ok(m) if !m.is_file() => {
            return Err("existing key must be a regular file; no replacement performed".into());
        }
        Ok(_) => (),
    }
    let file = File::open(path)
        .map_err(|_| "cannot open existing key safely; no replacement performed")?;
    let mut bytes = Vec::new();
    file.take(515)
        .read_to_end(&mut bytes)
        .map_err(|_| "cannot read existing key")?;
    crate::auth::parse_token(&bytes)
        .map_err(|_| "existing key is invalid; no replacement performed")?;
    Ok(true)
}

struct Temporary(std::path::PathBuf);
impl Drop for Temporary {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

fn check_parent(directory: &Path) -> Result<(), String> {
    let m = std::fs::symlink_metadata(directory)
        .map_err(|_| "key parent must be an existing directory, not a link")?;
    if !m.is_dir() || m.file_type().is_symlink() {
        return Err("key parent must be an existing directory, not a link".into());
    }
    Ok(())
}

/// A new temporary file next to the target (never over an existing one) with the token written and synced.
fn write_temporary(directory: &Path) -> Result<Temporary, String> {
    let temporary = directory.join(format!(".strata-key-{}", hex::encode(random()?)));
    let mut file = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&temporary)
        .map_err(|_| "cannot create temporary key; no replacement performed")?;
    let guard = Temporary(temporary);
    let token = hex::encode(random()?);
    file.write_all(token.as_bytes())
        .and_then(|_| file.write_all(b"\n"))
        .and_then(|_| file.sync_all())
        .map_err(|_| "key write failed; target not published")?;
    drop(file);
    Ok(guard)
}

/// A hard link never replaces an existing target (NTFS); `true` when this call created the key.
fn publish(guard: &Temporary, path: &Path) -> Result<bool, String> {
    match std::fs::hard_link(&guard.0, path) {
        Ok(()) => Ok(true),
        Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {
            if !existing(path)? {
                return Err("concurrent key disappeared; retry init to reconcile".into());
            }
            Ok(false)
        }
        Err(_) => {
            Err("cannot publish key (the volume must be NTFS); no replacement performed".into())
        }
    }
}

pub(super) fn init(path: &Path) -> Result<bool, String> {
    let directory = path.parent().ok_or(USAGE)?;
    check_parent(directory)?;
    if existing(path)? {
        return Ok(false);
    }
    let guard = write_temporary(directory)?;
    // The temporary name is removed afterwards.
    let created = publish(&guard, path)?;
    drop(guard);
    Ok(created)
}
