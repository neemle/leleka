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
    // the unified hierarchy first; on a hybrid host (WSL2, older container hosts) the memory controller may still be a v1
    // hierarchy, which is where the limit lives
    let v2 = procfs::parse_cgroup_path(&text).and_then(|rel| probe_cgroup_v2(src, rel));
    if v2.as_ref().is_some_and(|c| !c.levels.is_empty()) {
        return v2;
    }
    probe_cgroup_v1(src, &text).or(v2)
}

/// cgroup v1 `memory` controller: `limit_in_bytes` (a value near 2^63 means unlimited), `usage_in_bytes`, `memory.stat` and the
/// `oom_kill` counter of `memory.oom_control`.
fn probe_cgroup_v1(src: &dyn ProcSource, proc_cgroup: &str) -> Option<CgroupFacts> {
    const ROOT: &str = "/sys/fs/cgroup/memory";
    const UNLIMITED: u64 = 1 << 62;
    let rel = procfs::parse_cgroup_v1_memory_path(proc_cgroup)?;
    if rel.split('/').any(|c| c == ".." || c == ".") {
        return None;
    }
    let own = format!("{ROOT}{}", if rel == "/" { String::new() } else { rel.clone() });
    let mut dir = own.clone();
    let mut levels = Vec::new();
    loop {
        let limit = src.read(&format!("{dir}/memory.limit_in_bytes")).ok().and_then(|t| t.trim().parse::<u64>().ok());
        let current = src.read(&format!("{dir}/memory.usage_in_bytes")).ok().and_then(|t| t.trim().parse::<u64>().ok());
        let stat = src.read(&format!("{dir}/memory.stat")).ok();
        let reclaimable = stat
            .as_deref()
            .and_then(|t| {
                procfs::flat_keyed(t, "total_inactive_file").or_else(|| procfs::flat_keyed(t, "inactive_file"))
            })
            .unwrap_or(0);
        if limit.is_some() || current.is_some() {
            let limit = limit.filter(|l| *l < UNLIMITED);
            let headroom = match (limit, current) {
                (Some(l), Some(c)) => Some(l.saturating_sub(c).saturating_add(reclaimable.min(c))),
                _ => None,
            };
            levels.push(CgroupLevel { path: dir.clone(), limit, current, reclaimable, headroom });
        }
        if dir == ROOT {
            break;
        }
        match dir.rfind('/') {
            Some(i) if i >= ROOT.len() => dir.truncate(i),
            _ => break,
        }
    }
    let tightest = levels.iter().filter_map(|l| l.limit.map(|v| (v, l.path.clone()))).min_by_key(|(v, _)| *v);
    let headroom = levels.iter().filter_map(|l| l.headroom).min();
    let oom_kill = src.read(&format!("{own}/memory.oom_control")).ok().and_then(|t| procfs::flat_keyed(&t, "oom_kill"));
    let events = oom_kill.map(|k| CgroupEvents { low: 0, high: 0, max: 0, oom: k, oom_kill: k });
    Some(CgroupFacts { path: rel, levels, limit: tightest, headroom, swap_max: None, events })
}

fn probe_cgroup_v2(src: &dyn ProcSource, rel: String) -> Option<CgroupFacts> {
    // Refuse anything that could leave the cgroup root.
    if rel.split('/').any(|c| c == ".." || c == ".") {
        return None;
    }
    let mut dir = format!("{CGROUP_ROOT}{}", if rel == "/" { String::new() } else { rel.clone() });
    let mut levels = Vec::new();
    loop {
        let limit = src.read(&format!("{dir}/memory.max")).ok().and_then(|t| procfs::parse_cgroup_limit(&t));
        let current = src.read(&format!("{dir}/memory.current")).ok().and_then(|t| t.trim().parse::<u64>().ok());
        let stat = src.read(&format!("{dir}/memory.stat")).ok();
        let reclaimable = stat.as_deref().and_then(|t| procfs::flat_keyed(t, "inactive_file")).unwrap_or(0);
        // limit: Some(Some(n)) = a limit, Some(None) = "max", None = unreadable (a level without the controller)
        let (limit_bytes, readable) = match limit {
            Some(l) => (l, true),
            None => (None, false),
        };
        if readable || current.is_some() {
            let headroom = match (limit_bytes, current) {
                (Some(l), Some(c)) => Some(l.saturating_sub(c).saturating_add(reclaimable.min(c))),
                _ => None,
            };
            levels.push(CgroupLevel { path: dir.clone(), limit: limit_bytes, current, reclaimable, headroom });
        }
        if dir == CGROUP_ROOT {
            break;
        }
        match dir.rfind('/') {
            Some(i) if i >= CGROUP_ROOT.len() => dir.truncate(i),
            _ => break,
        }
    }
    let tightest = levels.iter().filter_map(|l| l.limit.map(|v| (v, l.path.clone()))).min_by_key(|(v, _)| *v);
    let headroom = levels.iter().filter_map(|l| l.headroom).min();
    let own = format!("{CGROUP_ROOT}{}", if rel == "/" { String::new() } else { rel.clone() });
    let swap_max =
        src.read(&format!("{own}/memory.swap.max")).ok().and_then(|t| procfs::parse_cgroup_limit(&t)).flatten();
    let events = src.read(&format!("{own}/memory.events")).ok().and_then(|t| procfs::parse_cgroup_events(&t));
    Some(CgroupFacts { path: rel, levels, limit: tightest, headroom, swap_max, events })
}

/// Advice text for the WSL2 case, appended to refusals.
pub fn wsl_advice() -> &'static str {
    "WSL2: raise the VM limit in %UserProfile%\\.wslconfig ([wsl2] memory=48GB, swap=16GB) and run `wsl --shutdown`; \
     MemTotal inside the VM is that limit, so the governor budgets against it"
}

#[cfg(test)]
mod tests {
    use super::*;

    fn server() -> FakeProc {
        FakeProc::default()
            .with("/proc/meminfo", "MemTotal: 127091644 kB\nMemAvailable: 20699384 kB\nSwapTotal: 65535996 kB\nSwapFree: 65452100 kB\nShmem: 54338244 kB\n")
            .with("/proc/self/status", "VmRSS: 100 kB\nVmPin: 52428800 kB\nThreads: 40\n")
            .with("/proc/pressure/memory", "some avg10=0.00 avg60=0.01 avg300=0.00 total=1\nfull avg10=0.00 avg60=0.01 avg300=0.00 total=1\n")
            .with("/proc/self/limits", "Max locked memory         8388608              8388608              bytes     \n")
            .with("/proc/sys/kernel/osrelease", "7.0.0-38-generic\n")
            .with("/proc/vmstat", "pswpin 10\npswpout 20\n")
            .with("/proc/self/cgroup", "0::/user.slice/user-1000.slice/session-578.scope\n")
    }

    #[test]
    fn a_host_without_a_cgroup_limit_reports_meminfo() {
        let f = HostFacts::probe(&server());
        assert_eq!(f.effective_available(), Some(20_699_384 * 1024));
        assert_eq!(f.effective_total(), Some(127_091_644 * 1024));
        assert_eq!(f.memlock, Some((8 << 20, 8 << 20)));
        assert!(!f.wsl);
        assert_eq!((f.pswpin, f.pswpout), (Some(10), Some(20)));
        assert_eq!(f.status.vm_pin, Some(52_428_800 * 1024));
        assert!(f.cgroup.is_none() || f.cgroup.as_ref().unwrap().limit.is_none());
    }

    #[test]
    fn the_tightest_cgroup_ancestor_bounds_what_is_available() {
        let mut p = server();
        let base = "/sys/fs/cgroup/user.slice/user-1000.slice/session-578.scope";
        p.set(&format!("{base}/memory.max"), "max\n");
        p.set(&format!("{base}/memory.current"), "1000000\n");
        // the parent slice is limited to 30 GiB with 28 GiB used and 1 GiB of inactive file pages
        let parent = "/sys/fs/cgroup/user.slice/user-1000.slice";
        p.set(&format!("{parent}/memory.max"), &format!("{}\n", 30u64 << 30));
        p.set(&format!("{parent}/memory.current"), &format!("{}\n", 28u64 << 30));
        p.set(&format!("{parent}/memory.stat"), &format!("inactive_file {}\nanon 1\n", 1u64 << 30));
        p.set("/sys/fs/cgroup/memory.max", "max\n");
        p.set("/sys/fs/cgroup/memory.current", "5\n");
        p.set(&format!("{base}/memory.events"), "low 0\nhigh 0\nmax 2\noom 0\noom_kill 0\n");
        let f = HostFacts::probe(&p);
        let cg = f.cgroup.as_ref().unwrap();
        assert_eq!(cg.limit, Some((30 << 30, parent.to_owned())));
        assert_eq!(cg.headroom, Some(3 << 30));
        assert_eq!(f.effective_available(), Some(3 << 30), "cgroup headroom is below MemAvailable");
        assert_eq!(f.effective_total(), Some(30 << 30));
        assert_eq!(cg.events.unwrap().max, 2);
        assert_eq!(cg.levels.len(), 3);
    }

    #[test]
    fn a_v1_memory_controller_limit_is_honoured_on_a_hybrid_host() {
        let mut p = server();
        p.set("/proc/self/cgroup", "5:memory:/docker/abc\n0::/docker/abc\n");
        let base = "/sys/fs/cgroup/memory/docker/abc";
        p.set(&format!("{base}/memory.limit_in_bytes"), &format!("{}\n", 12u64 << 30));
        p.set(&format!("{base}/memory.usage_in_bytes"), &format!("{}\n", 11u64 << 30));
        p.set(&format!("{base}/memory.stat"), &format!("cache 1\ntotal_inactive_file {}\n", 512u64 << 20));
        p.set(&format!("{base}/memory.oom_control"), "oom_kill_disable 0\nunder_oom 0\noom_kill 2\n");
        p.set("/sys/fs/cgroup/memory/memory.limit_in_bytes", "9223372036854771712\n");
        p.set("/sys/fs/cgroup/memory/memory.usage_in_bytes", "123\n");
        let f = HostFacts::probe(&p);
        let cg = f.cgroup.as_ref().unwrap();
        assert_eq!(cg.limit, Some((12 << 30, base.to_owned())));
        assert_eq!(cg.headroom, Some((1u64 << 30) + (512 << 20)));
        assert_eq!(f.effective_available(), Some((1u64 << 30) + (512 << 20)));
        assert_eq!(cg.events.unwrap().oom_kill, 2);
    }

    #[test]
    fn a_path_that_climbs_out_of_the_cgroup_root_is_not_followed() {
        let mut p = server();
        p.set("/proc/self/cgroup", "0::/../../etc\n");
        assert!(HostFacts::probe(&p).cgroup.is_none());
    }

    #[test]
    fn wsl_is_recognised_from_the_kernel_release() {
        let mut p = server();
        p.set("/proc/sys/kernel/osrelease", "6.6.87.2-microsoft-standard-WSL2\n");
        assert!(HostFacts::probe(&p).wsl);
    }

    #[test]
    fn unknown_telemetry_stays_unknown() {
        let f = HostFacts::probe(&FakeProc::default());
        assert_eq!(f.effective_available(), None);
        assert_eq!(f.effective_total(), None);
        assert_eq!(f.swap_free(), 0);
    }
}
