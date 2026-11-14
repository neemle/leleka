//! The disk space check: what the first run needs on the assets, state and prefix volumes.

use super::{ARCHIVE_BYTES, Check, Facts, GIB, Level, Needs, check, gib, pass};

/// One volume: its label, the bytes the run needs there and the bytes free.
type Volume = (String, u64, u64);

pub(super) fn check_disk(facts: &Facts, needs: &Needs, checks: &mut Vec<Check>) {
    let (by_volume, notes) = volumes(facts, needs);
    let problems: Vec<String> = by_volume
        .iter()
        .filter(|(_, need, free)| free < need)
        .map(|(label, need, free)| format!("{label}: {} free, {} needed", gib(*free), gib(*need)))
        .collect();
    if problems.is_empty() {
        let summary: Vec<String> = by_volume
            .iter()
            .map(|(label, need, free)| {
                format!("{label}: {} free (need {})", gib(*free), gib(*need))
            })
            .collect();
        checks.push(pass(
            "disk",
            "disk space",
            [summary, notes].concat().join("; "),
        ));
    } else {
        checks.push(check(
            "disk",
            Level::Fail,
            "disk space",
            problems.join("; "),
            Some(disk_fix(needs)),
        ));
    }
}

fn disk_fix(needs: &Needs) -> String {
    format!(
        "the first run needs about {} on the model volume (shards {}, archive {}); \
         point --assets at a larger volume. Nothing was downloaded yet",
        gib(needs.shard_bytes_missing + needs.kar_bytes_missing),
        gib(needs.shard_bytes_missing),
        gib(needs
            .kar_bytes_missing
            .min(ARCHIVE_BYTES + ARCHIVE_BYTES / 5))
    )
}

/// The volumes whose free space is known, and a note for each one whose free space cannot be read.
fn volumes(facts: &Facts, needs: &Needs) -> (Vec<Volume>, Vec<String>) {
    let mut by_volume = Vec::new();
    let mut notes = Vec::new();
    for (key, need) in volume_needs(facts, needs) {
        let Some(dir) = facts.dirs.get(key) else {
            continue;
        };
        match dir.free_bytes {
            Some(free) => by_volume.push((format!("{key} {}", dir.path.display()), need, free)),
            None => notes.push(format!("cannot read free space of {}", dir.path.display())),
        }
    }
    (by_volume, notes)
}

fn volume_needs(facts: &Facts, needs: &Needs) -> [(&'static str, u64); 3] {
    let cublas_download = needs.may_install_cublas && facts.lib("libcublas.so.12").is_none();
    let prefix_need = if needs.install_binaries || needs.may_install_cublas {
        GIB + if cublas_download { 2 * GIB } else { 0 }
    } else {
        0
    };
    [
        (
            "assets",
            needs.shard_bytes_missing + needs.kar_bytes_missing + 2 * GIB,
        ),
        ("state", 2 * GIB),
        ("prefix", prefix_need),
    ]
}
