//! The WSL2 file system check: the model volume must not sit on a Windows or network mount.

use super::{Check, Facts, Level, check, is_slow_foreign_fs, pass};

pub(super) fn check_wsl_filesystem(facts: &Facts, checks: &mut Vec<Check>) {
    if !facts.wsl {
        return;
    }
    let slow = slow_mounts(facts);
    if slow.is_empty() {
        checks.push(pass(
            "wsl",
            "WSL2",
            "model volume is on the Linux file system".into(),
        ));
        return;
    }
    checks.push(check(
        "wsl",
        Level::Fail,
        "WSL2 file system",
        format!(
            "{} is on a Windows/network mount; mapped and direct reads are far too slow there",
            slow.join(", ")
        ),
        Some("put --assets (and --state-dir) on the WSL ext4 disk, e.g. under ~/leleka, not under /mnt/c".into()),
    ));
}

/// The model directories that sit on a Windows or network mount, as `path (fs type)`.
fn slow_mounts(facts: &Facts) -> Vec<String> {
    ["assets", "state", "prefix"]
        .iter()
        .filter_map(|key| facts.dirs.get(*key))
        .filter(|dir| dir.fs_type.as_deref().is_some_and(is_slow_foreign_fs))
        .map(|dir| {
            format!(
                "{} ({})",
                dir.path.display(),
                dir.fs_type.as_deref().unwrap_or("?")
            )
        })
        .collect()
}
