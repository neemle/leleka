//! Publication of a gather the device accepted (evict victims, map new rows, age the sixteen rows in order), the
//! `LELEKA_PLE_AHEAD` switch for read-ahead of the next chunk's packets, and collection of a finished read-ahead.

use super::{Ahead, PlannedMiss, Residents};

/// Publish a gather the device accepted: evict the victims, map the new rows, and age the sixteen rows `age_base +
/// 1..=16` in order (a row named twice keeps the later age), as the scan-based code did.
pub(super) fn publish_gather(entries: &mut Residents, misses: &[PlannedMiss], rows: &[u64; 16], age_base: u64) {
    for m in misses {
        if let Some(victim) = m.victim {
            entries.remove(&victim);
        }
        entries.insert(m.row, m.slot, age_base + 1);
    }
    for (i, row) in rows.iter().enumerate() {
        entries.touch(row, age_base + i as u64 + 1).expect("completed batch mapping");
    }
}
/// `LELEKA_PLE_AHEAD=on|off` (read once) turns the read-ahead of the next chunk's PLE packets on or off. Unset: on
/// for Windows, where the archive is a file the rows are read from at 20-45 k random reads a second (5 to 12 s of
/// every 6144-token chunk); off elsewhere, where the server profile keeps the archive in a memfd and its rows are a
/// memory read (not measured, so not changed).
pub(super) fn ahead_enabled() -> bool {
    crate::settings::process().kv.ple_ahead
}
impl Ahead {
    /// Wait for the outstanding read-ahead and keep what it read.
    pub(super) fn collect(&mut self) {
        if let Some(handle) = self.pending.take() {
            if let Ok(rows) = handle.join() {
                self.ready.extend(rows);
            }
        }
    }
}
