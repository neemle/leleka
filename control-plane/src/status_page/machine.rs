//! The figures that are too slow for the one-second sampler: the disk by category (once a minute, on a
//! blocking thread) and the per-core CPU load (every few seconds, on a blocking thread). What the machine *is*
//! is `host.rs`; this module is only the reads that cannot afford to happen every second.
//!
use std::{
    fs,
    path::{Path, PathBuf},
};

use serde::Serialize;

use super::host::{MIB, read};

/// Entries a disk walk may visit. A state directory with more than this is not walked to the end; the walk
/// stops and says nothing rather than costing the service a second.
const MAX_ENTRIES: usize = 50_000;
/// How deep a disk walk goes.
const MAX_DEPTH: usize = 8;

/// The sizes behind the disk bar, in MiB, for fixed categories only. No path and no file name is ever sent:
/// the walk happens here and only the totals leave it.
#[derive(Clone, Copy, Debug, Default, Serialize)]
pub struct Disk {
    /// Wall-clock milliseconds of the walk, so the page can say how old it is.
    pub at_ms: u64,
    /// The model archive on disk. The control plane is not told where the engine's weights are, so this is
    /// `None` until the engine reports it.
    pub model_archive_mib: Option<u64>,
    /// The service's state directory (the prefix and state files it keeps), without the logs under it.
    pub state_mib: Option<u64>,
    /// The logs of the same service.
    pub logs_mib: Option<u64>,
    /// The volume that holds them: its size and the space still free on it.
    pub volume_total_mib: Option<u64>,
    pub volume_free_mib: Option<u64>,
}

/// The state directory of the service that started this process. The supervisor tells the API where its
/// status file is; the state directory is the directory above the `run` directory that holds it.
pub fn state_dir() -> Option<PathBuf> {
    let status = crate::env_settings::supervisor_status_file()?;
    status.parent()?.parent().map(Path::to_path_buf).filter(|dir| dir.is_dir())
}

/// The disk bar: the state directory and the logs under it, and the volume that holds them. Called once a
/// minute from a blocking thread, never from the async runtime.
pub fn disk(now_ms: u64) -> Disk {
    let Some(dir) = state_dir() else {
        return Disk { at_ms: now_ms, ..Disk::default() };
    };
    let logs = dir.join("logs");
    let mut budget = MAX_ENTRIES;
    let logs_mib = if logs.is_dir() { Some(walk(&logs, &mut budget) / MIB) } else { None };
    let state_mib = walk(&dir, &mut budget).checked_sub(logs_mib.unwrap_or(0) * MIB).map(|bytes| bytes / MIB);
    let (total, free) = volume(&dir).unwrap_or((0, 0));
    Disk {
        at_ms: now_ms,
        model_archive_mib: None,
        state_mib,
        logs_mib,
        volume_total_mib: (total > 0).then_some(total / MIB),
        volume_free_mib: (free > 0).then_some(free / MIB),
    }
}

/// The bytes under `dir`, to a bounded depth and a bounded number of entries. A walk that runs out of budget
/// stops where it is.
fn walk(dir: &Path, budget: &mut usize) -> u64 {
    let mut total = 0u64;
    let mut stack = vec![(dir.to_path_buf(), 0usize)];
    while let Some((current, depth)) = stack.pop() {
        let Ok(entries) = fs::read_dir(&current) else { continue };
        for entry in entries.flatten() {
            if *budget == 0 {
                return total;
            }
            *budget -= 1;
            let Ok(kind) = entry.file_type() else { continue };
            let path = entry.path();
            if kind.is_dir() {
                if depth + 1 < MAX_DEPTH {
                    stack.push((path, depth + 1));
                }
            } else if let Ok(meta) = entry.metadata() {
                total += meta.len();
            }
        }
    }
    total
}

#[cfg(unix)]
fn volume(path: &Path) -> Option<(u64, u64)> {
    use std::{ffi::CString, os::unix::ffi::OsStrExt};
    let Ok(name) = CString::new(path.as_os_str().as_bytes()) else {
        return None;
    };
    let mut stat = std::mem::MaybeUninit::<libc::statvfs>::zeroed();
    // SAFETY: `name` is a NUL-terminated path that outlives the call, and `stat` is storage we own.
    if unsafe { libc::statvfs(name.as_ptr(), stat.as_mut_ptr()) } != 0 {
        return None;
    }
    // SAFETY: statvfs returned 0, which means it wrote the whole struct.
    let stat = unsafe { stat.assume_init() };
    let block = to_u64(stat.f_frsize);
    Some((block.checked_mul(to_u64(stat.f_blocks))?, block.checked_mul(to_u64(stat.f_bavail))?))
}

/// The width of a `statvfs` size field: `c_ulong`, so `u64` on a 64-bit target and `u32` on a
/// 32-bit one. `Into` widens either to `u64`; an `as u64` would be a no-op cast, and a Clippy
/// error, on the wide one.
#[cfg(unix)]
fn to_u64(value: impl Into<u64>) -> u64 {
    value.into()
}

#[cfg(windows)]
fn volume(path: &Path) -> Option<(u64, u64)> {
    use std::os::windows::ffi::OsStrExt;
    let name: Vec<u16> = path.as_os_str().encode_wide().chain(Some(0)).collect();
    let (mut available, mut total, mut free) = (0u64, 0u64, 0u64);
    // SAFETY: `name` is NUL-terminated UTF-16 that outlives the call and the three counters are ours.
    let ok = unsafe {
        windows_sys::Win32::Storage::FileSystem::GetDiskFreeSpaceExW(
            name.as_ptr(),
            &mut available,
            &mut total,
            &mut free,
        )
    };
    (ok != 0).then_some((total, available))
}

#[cfg(not(any(unix, windows)))]
fn volume(_path: &Path) -> Option<(u64, u64)> {
    None
}

/// The per-core heat strip: the busy percentage of every core between two readings of the operating system's
/// per-core counters. A percentage is a delta, so the reading before it has to be kept somewhere - and the
/// sampler owns that memory here, rather than the process keeping a global of its own.
#[derive(Default)]
pub struct CoreLoad {
    previous: Option<Vec<(u64, u64)>>,
}

impl CoreLoad {
    /// The busy percentage of every core since the previous call, 0..=100. `None` where this build does not
    /// read per-core load at all, which is every operating system but Linux.
    pub fn observe(&mut self) -> Option<Vec<u8>> {
        let now = read_stat_cpu()?;
        per_core(&mut self.previous, &now)
    }
}

/// `(busy, total)` ticks of every core, in core order.
/// Is this a per-core line (`cpu0`, `cpu31`) rather than the aggregate (`cpu`)?
fn core_name(name: &str) -> bool {
    name.len() > 3 && name.as_bytes()[3..].iter().all(|byte| byte.is_ascii_digit())
}

fn read_stat_cpu() -> Option<Vec<(u64, u64)>> {
    let text = read("/proc/stat")?;
    let rows: Vec<(u64, u64)> = text
        .lines()
        .filter(|line| line.starts_with("cpu"))
        .filter_map(|line| {
            let fields: Vec<&str> = line.split_whitespace().collect();
            if fields.len() < 5 || !core_name(fields[0]) {
                return None;
            }
            let values: Vec<u64> = fields[1..].iter().filter_map(|v| v.parse().ok()).collect();
            if values.len() < 4 {
                return None;
            }
            let idle = values[3] + values.get(4).copied().unwrap_or(0);
            let total: u64 = values.iter().take(8).sum();
            Some((total.saturating_sub(idle), total))
        })
        .collect();
    (!rows.is_empty()).then_some(rows)
}

/// The percentage between two readings of `/proc/stat`; the newer reading replaces the older.
fn per_core(previous: &mut Option<Vec<(u64, u64)>>, now: &[(u64, u64)]) -> Option<Vec<u8>> {
    let before = previous.replace(now.to_vec())?;
    if before.len() != now.len() {
        return None;
    }
    let rows: Vec<u8> = before
        .iter()
        .zip(now)
        .map(|((busy0, total0), (busy1, total1))| {
            let total = total1.saturating_sub(*total0);
            if total == 0 {
                return 0;
            }
            (100.0 * busy1.saturating_sub(*busy0) as f64 / total as f64).round() as u8
        })
        .collect();
    Some(rows)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Two readings of the same per-core ticks say what each core did between them, and one reading says nothing.
    #[test]
    fn the_per_core_load_is_a_delta_and_never_the_first_reading() {
        let mut previous: Option<Vec<(u64, u64)>> = None;
        let first = [(90u64, 100u64), (10, 100)];
        assert!(per_core(&mut previous, &first).is_none(), "one reading cannot be a rate");
        let second = [(190u64, 200u64), (60, 200)];
        assert_eq!(per_core(&mut previous, &second).unwrap(), [100, 50]);
        let same = [(190u64, 200u64), (60, 200)];
        assert_eq!(per_core(&mut previous, &same).unwrap(), [0, 0], "no ticks passed: idle");
    }

    /// A walk visits what is there and stops when its budget is gone; it never follows a path out of the tree.
    #[test]
    fn a_walk_counts_the_bytes_under_a_directory() {
        let root = std::env::temp_dir().join(format!("leleka-ui-stats-disk-{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        fs::create_dir_all(root.join("logs")).unwrap();
        fs::write(root.join("a"), vec![b'x'; 1_000]).unwrap();
        fs::write(root.join("logs/b"), vec![b'x'; 2_000]).unwrap();
        let mut budget = 100;
        let all = walk(&root, &mut budget);
        assert_eq!(all, 3_000);
        let mut nothing = 0;
        assert_eq!(walk(&root, &mut nothing), 0, "an empty budget walks nothing");
        fs::remove_dir_all(&root).unwrap();
    }
}
