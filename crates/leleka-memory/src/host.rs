//! What the host says about memory: `MemAvailable`, swap, the tightest cgroup v2 limit above this process, PSI, the
//! `RLIMIT_MEMLOCK`, and whether this is WSL2. Read through [`ProcSource`] so every decision is testable on fixtures.

use crate::procfs::{self, CgroupEvents, MemInfo, ProcStatus, Psi};
use serde::Serialize;
use std::collections::BTreeMap;
use std::io;

/// Where the kernel's text files come from.
pub trait ProcSource {
    /// The whole file as text; an error is "unknown".
    fn read(&self, path: &str) -> io::Result<String>;
    /// Number of entries of a directory (`/proc/self/fd`, `/proc/self/task`).
    fn count_entries(&self, path: &str) -> io::Result<usize>;
}

/// The real `/proc` and `/sys`.
#[derive(Clone, Copy, Debug, Default)]
pub struct RealProc;

#[cfg(not(windows))]
impl ProcSource for RealProc {
    fn read(&self, path: &str) -> io::Result<String> {
        use std::io::Read;
        // smaps of a process with a 55 GB mapping is a few KiB per mapping; bound it anyway
        let mut text = String::new();
        std::fs::File::open(path)?.take(64 << 20).read_to_string(&mut text)?;
        Ok(text)
    }
    fn count_entries(&self, path: &str) -> io::Result<usize> {
        Ok(std::fs::read_dir(path)?.count())
    }
}

/// Windows has no /proc: the paths the governor reads are answered from Win32 in the same text formats (`winproc.rs`).
#[cfg(windows)]
impl ProcSource for RealProc {
    fn read(&self, path: &str) -> io::Result<String> {
        crate::winproc::read(path).ok_or_else(|| io::Error::new(io::ErrorKind::NotFound, path.to_owned()))
    }
    fn count_entries(&self, path: &str) -> io::Result<usize> {
        Err(io::Error::new(io::ErrorKind::NotFound, path.to_owned()))
    }
}

/// A fixture: files by absolute path, directories by entry count.
#[derive(Clone, Debug, Default)]
pub struct FakeProc {
    pub files: BTreeMap<String, String>,
    pub dirs: BTreeMap<String, usize>,
}

impl FakeProc {
    pub fn with(mut self, path: &str, text: &str) -> Self {
        self.files.insert(path.to_owned(), text.to_owned());
        self
    }
    pub fn set(&mut self, path: &str, text: &str) {
        self.files.insert(path.to_owned(), text.to_owned());
    }
}

impl ProcSource for FakeProc {
    fn read(&self, path: &str) -> io::Result<String> {
        self.files.get(path).cloned().ok_or_else(|| io::Error::new(io::ErrorKind::NotFound, path.to_owned()))
    }
    fn count_entries(&self, path: &str) -> io::Result<usize> {
        self.dirs.get(path).copied().ok_or_else(|| io::Error::new(io::ErrorKind::NotFound, path.to_owned()))
    }
}

pub const CGROUP_ROOT: &str = "/sys/fs/cgroup";

/// One cgroup level between the process and the root.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct CgroupLevel {
    pub path: String,
    /// `memory.max`; `None` = `max`.
    pub limit: Option<u64>,
    pub current: Option<u64>,
    /// File pages the kernel can give back first (`inactive_file`).
    pub reclaimable: u64,
    /// `limit - current + reclaimable` (None without a limit or a reading).
    pub headroom: Option<u64>,
}

/// The cgroup v2 view of this process.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct CgroupFacts {
    pub path: String,
    pub levels: Vec<CgroupLevel>,
    /// The tightest `memory.max` among the levels and where it is.
    pub limit: Option<(u64, String)>,
    /// The smallest headroom among the limited levels.
    pub headroom: Option<u64>,
    /// `memory.swap.max` of the process's own cgroup (None = max or unreadable).
    pub swap_max: Option<u64>,
    pub events: Option<CgroupEvents>,
}

/// Everything the governor needs to know about the host at one instant.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct HostFacts {
    pub meminfo: MemInfo,
    pub status: ProcStatus,
    pub psi: Option<Psi>,
    pub cgroup: Option<CgroupFacts>,
    /// (soft, hard) `RLIMIT_MEMLOCK`, `u64::MAX` = unlimited.
    pub memlock: Option<(u64, u64)>,
    pub wsl: bool,
    pub kernel: Option<String>,
    /// `pswpin` / `pswpout` pages since boot (system wide).
    pub pswpin: Option<u64>,
    pub pswpout: Option<u64>,
    pub open_fds: Option<usize>,
}

impl HostFacts {
    /// `MemAvailable` limited by the cgroup headroom: what this process can still take before the kernel reclaims hard
    /// or kills. `None` = unknown (callers fail closed).
    pub fn effective_available(&self) -> Option<u64> {
        let host = self.meminfo.mem_available?;
        Some(match self.cgroup.as_ref().and_then(|c| c.headroom) {
            Some(h) => host.min(h),
            None => host,
        })
    }
    /// `MemTotal` limited by a cgroup limit.
    pub fn effective_total(&self) -> Option<u64> {
        let host = self.meminfo.mem_total?;
        Some(match self.cgroup.as_ref().and_then(|c| c.limit.as_ref()) {
            Some((l, _)) => host.min(*l),
            None => host,
        })
    }
    /// Free swap in bytes (0 when the host has none).
    pub fn swap_free(&self) -> u64 {
        self.meminfo.swap_free.unwrap_or(0)
    }
    pub fn probe(src: &dyn ProcSource) -> Self {
        let text = |p: &str| src.read(p).ok();
        let meminfo = text("/proc/meminfo").map(|t| procfs::parse_meminfo(&t)).unwrap_or_default();
        let status = text("/proc/self/status").map(|t| procfs::parse_status(&t)).unwrap_or_default();
        let psi = text("/proc/pressure/memory").and_then(|t| procfs::parse_psi(&t));
        let memlock = text("/proc/self/limits").and_then(|t| procfs::parse_memlock_limit(&t));
        let kernel = text("/proc/sys/kernel/osrelease").map(|t| t.trim().to_owned());
        let wsl = kernel.as_deref().is_some_and(|k| {
            let k = k.to_ascii_lowercase();
            k.contains("microsoft") || k.contains("wsl")
        });
        let vmstat = text("/proc/vmstat");
        let pswp = |key: &str| vmstat.as_deref().and_then(|t| procfs::flat_keyed(t, key));
        Self {
            meminfo,
            status,
            psi,
            cgroup: probe_cgroup(src),
            memlock,
            wsl,
            kernel,
            pswpin: pswp("pswpin"),
            pswpout: pswp("pswpout"),
            open_fds: src.count_entries("/proc/self/fd").ok(),
        }
    }
}

/// The cgroup levels of this process, innermost first, ending at the root. `None` when cgroup v2 is not mounted or
/// `/proc/self/cgroup` is not the unified hierarchy.
fn probe_cgroup(src: &dyn ProcSource) -> Option<CgroupFacts> {
    let text = src.read("/proc/self/cgroup").ok()?;
    // the unified hierarchy first; on a hybrid host (WSL2, older container hosts) the memory controller may still be a
    // v1 hierarchy, which is where the limit lives
    let v2 = procfs::parse_cgroup_path(&text).and_then(|rel| probe_cgroup_v2(src, rel));
    if v2.as_ref().is_some_and(|c| !c.levels.is_empty()) {
        return v2;
    }
    probe_cgroup_v1(src, &text).or(v2)
}

/// Anything that could leave the cgroup root is refused.
fn escapes_root(rel: &str) -> bool {
    rel.split('/').any(|c| c == ".." || c == ".")
}

/// The directory of a cgroup path relative to the hierarchy `root`.
fn cgroup_dir(root: &str, rel: &str) -> String {
    format!("{root}{}", if rel == "/" { String::new() } else { rel.to_owned() })
}

/// The directory above `dir`, down to and including `root`; `None` at the root.
fn parent_dir(dir: &str, root: &str) -> Option<String> {
    if dir == root {
        return None;
    }
    match dir.rfind('/') {
        Some(i) if i >= root.len() => Some(dir[..i].to_owned()),
        _ => None,
    }
}

/// The levels from `own` up to `root`, innermost first; `level` reads one directory (`None` = nothing there).
fn walk_levels(own: &str, root: &str, mut level: impl FnMut(&str) -> Option<CgroupLevel>) -> Vec<CgroupLevel> {
    let mut levels = Vec::new();
    let mut dir = Some(own.to_owned());
    while let Some(d) = dir {
        levels.extend(level(&d));
        dir = parent_dir(&d, root);
    }
    levels
}

/// The tightest limit among the levels (and where it is), and the smallest headroom.
fn tightest_and_headroom(levels: &[CgroupLevel]) -> (Option<(u64, String)>, Option<u64>) {
    let tightest = levels.iter().filter_map(|l| l.limit.map(|v| (v, l.path.clone()))).min_by_key(|(v, _)| *v);
    (tightest, levels.iter().filter_map(|l| l.headroom).min())
}

/// `limit - current + reclaimable` (the reclaimable part counted only up to what is in use).
fn headroom_of(limit: Option<u64>, current: Option<u64>, reclaimable: u64) -> Option<u64> {
    match (limit, current) {
        (Some(l), Some(c)) => Some(l.saturating_sub(c).saturating_add(reclaimable.min(c))),
        _ => None,
    }
}

/// A number in a one-line cgroup file.
fn read_number(src: &(impl ProcSource + ?Sized), path: &str) -> Option<u64> {
    src.read(path).ok().and_then(|t| t.trim().parse::<u64>().ok())
}

/// One v1 level: `limit_in_bytes` (a value near 2^63 means unlimited), `usage_in_bytes` and `memory.stat`.
fn level_v1(src: &(impl ProcSource + ?Sized), dir: &str) -> Option<CgroupLevel> {
    const UNLIMITED: u64 = 1 << 62;
    let limit = read_number(src, &format!("{dir}/memory.limit_in_bytes"));
    let current = read_number(src, &format!("{dir}/memory.usage_in_bytes"));
    let stat = src.read(&format!("{dir}/memory.stat")).ok();
    let reclaimable = stat
        .as_deref()
        .and_then(|t| procfs::flat_keyed(t, "total_inactive_file").or_else(|| procfs::flat_keyed(t, "inactive_file")))
        .unwrap_or(0);
    if limit.is_none() && current.is_none() {
        return None;
    }
    let limit = limit.filter(|l| *l < UNLIMITED);
    Some(CgroupLevel {
        path: dir.to_owned(),
        limit,
        current,
        reclaimable,
        headroom: headroom_of(limit, current, reclaimable),
    })
}

/// cgroup v1 `memory` controller: `limit_in_bytes` (a value near 2^63 means unlimited), `usage_in_bytes`, `memory.stat`
/// and the `oom_kill` counter of `memory.oom_control`.
fn probe_cgroup_v1(src: &dyn ProcSource, proc_cgroup: &str) -> Option<CgroupFacts> {
    const ROOT: &str = "/sys/fs/cgroup/memory";
    let rel = procfs::parse_cgroup_v1_memory_path(proc_cgroup)?;
    if escapes_root(&rel) {
        return None;
    }
    let own = cgroup_dir(ROOT, &rel);
    let levels = walk_levels(&own, ROOT, |dir| level_v1(src, dir));
    let (limit, headroom) = tightest_and_headroom(&levels);
    let oom_kill = src.read(&format!("{own}/memory.oom_control")).ok().and_then(|t| procfs::flat_keyed(&t, "oom_kill"));
    let events = oom_kill.map(|k| CgroupEvents { low: 0, high: 0, max: 0, oom: k, oom_kill: k });
    Some(CgroupFacts { path: rel, levels, limit, headroom, swap_max: None, events })
}

/// One v2 level: `memory.max`, `memory.current` and `memory.stat`.
fn level_v2(src: &(impl ProcSource + ?Sized), dir: &str) -> Option<CgroupLevel> {
    // limit: Some(Some(n)) = a limit, Some(None) = "max", None = unreadable (a level without the controller)
    let limit = src.read(&format!("{dir}/memory.max")).ok().and_then(|t| procfs::parse_cgroup_limit(&t));
    let current = read_number(src, &format!("{dir}/memory.current"));
    let stat = src.read(&format!("{dir}/memory.stat")).ok();
    let reclaimable = stat.as_deref().and_then(|t| procfs::flat_keyed(t, "inactive_file")).unwrap_or(0);
    if limit.is_none() && current.is_none() {
        return None;
    }
    let limit = limit.flatten();
    Some(CgroupLevel {
        path: dir.to_owned(),
        limit,
        current,
        reclaimable,
        headroom: headroom_of(limit, current, reclaimable),
    })
}

fn probe_cgroup_v2(src: &dyn ProcSource, rel: String) -> Option<CgroupFacts> {
    if escapes_root(&rel) {
        return None;
    }
    let own = cgroup_dir(CGROUP_ROOT, &rel);
    let levels = walk_levels(&own, CGROUP_ROOT, |dir| level_v2(src, dir));
    let (limit, headroom) = tightest_and_headroom(&levels);
    let swap_max =
        src.read(&format!("{own}/memory.swap.max")).ok().and_then(|t| procfs::parse_cgroup_limit(&t)).flatten();
    let events = src.read(&format!("{own}/memory.events")).ok().and_then(|t| procfs::parse_cgroup_events(&t));
    Some(CgroupFacts { path: rel, levels, limit, headroom, swap_max, events })
}

/// Advice text for the WSL2 case, appended to refusals.
pub fn wsl_advice() -> &'static str {
    "WSL2: raise the VM limit in %UserProfile%\\.wslconfig ([wsl2] memory=48GB, swap=16GB) and run `wsl --shutdown`; \
     MemTotal inside the VM is that limit, so the governor budgets against it"
}

#[cfg(test)]
mod tests;
