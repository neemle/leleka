//! Pure parsers for the kernel text interfaces the memory governor reads: `/proc/meminfo`, `/proc/self/status`,
//! `/proc/self/limits`, `/proc/self/smaps`, `/proc/vmstat`, `/proc/pressure/memory` and the cgroup v2 files.
//!
//! Every parser takes text, never touches the file system, allocates only what it returns and treats malformed input
//! as "unknown" (`None`) rather than as zero: a governor that read a missing number as 0 would either shed everything
//! or admit everything. They are the part of the crate that runs under Miri.

const KIB: u64 = 1024;

fn kib(value: &str, unit: Option<&str>) -> Option<u64> {
    let n: u64 = value.parse().ok()?;
    match unit {
        Some("kB") => n.checked_mul(KIB),
        None => Some(n),
        Some(_) => None,
    }
}

/// `/proc/meminfo`, in bytes. A field the kernel did not print is `None`.
#[derive(Clone, Debug, Default, PartialEq, Eq, serde::Serialize)]
pub struct MemInfo {
    pub mem_total: Option<u64>,
    pub mem_free: Option<u64>,
    pub mem_available: Option<u64>,
    pub buffers: Option<u64>,
    pub cached: Option<u64>,
    pub swap_cached: Option<u64>,
    pub swap_total: Option<u64>,
    pub swap_free: Option<u64>,
    pub shmem: Option<u64>,
    pub mlocked: Option<u64>,
    pub unevictable: Option<u64>,
    pub anon_pages: Option<u64>,
    pub active_file: Option<u64>,
    pub inactive_file: Option<u64>,
    pub hugetlb: Option<u64>,
    pub hugepages_total: Option<u64>,
    pub hugepage_size: Option<u64>,
}

/// Parse `/proc/meminfo` text. A duplicated key makes that field unknown (never "the last one wins").
pub fn parse_meminfo(text: &str) -> MemInfo {
    let mut info = MemInfo::default();
    let mut seen: Vec<&str> = Vec::new();
    let mut poisoned: Vec<&str> = Vec::new();
    for line in text.lines() {
        let Some((key, rest)) = line.split_once(':') else { continue };
        let mut fields = rest.split_ascii_whitespace();
        let (Some(value), unit) = (fields.next(), fields.next()) else { continue };
        if fields.next().is_some() {
            poisoned.push(key);
            continue;
        }
        if seen.contains(&key) {
            poisoned.push(key);
            continue;
        }
        seen.push(key);
        let parsed = if key == "HugePages_Total" { value.parse().ok() } else { kib(value, unit) };
        let slot = match key {
            "MemTotal" => &mut info.mem_total,
            "MemFree" => &mut info.mem_free,
            "MemAvailable" => &mut info.mem_available,
            "Buffers" => &mut info.buffers,
            "Cached" => &mut info.cached,
            "SwapCached" => &mut info.swap_cached,
            "SwapTotal" => &mut info.swap_total,
            "SwapFree" => &mut info.swap_free,
            "Shmem" => &mut info.shmem,
            "Mlocked" => &mut info.mlocked,
            "Unevictable" => &mut info.unevictable,
            "AnonPages" => &mut info.anon_pages,
            "Active(file)" => &mut info.active_file,
            "Inactive(file)" => &mut info.inactive_file,
            "Hugetlb" => &mut info.hugetlb,
            "HugePages_Total" => &mut info.hugepages_total,
            "Hugepagesize" => &mut info.hugepage_size,
            _ => continue,
        };
        *slot = parsed;
    }
    for key in poisoned {
        match key {
            "MemTotal" => info.mem_total = None,
            "MemFree" => info.mem_free = None,
            "MemAvailable" => info.mem_available = None,
            "SwapTotal" => info.swap_total = None,
            "SwapFree" => info.swap_free = None,
            "Shmem" => info.shmem = None,
            _ => {}
        }
    }
    info
}

/// `/proc/self/status` memory and task fields, in bytes (counts for threads).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Serialize)]
pub struct ProcStatus {
    pub vm_rss: Option<u64>,
    pub vm_hwm: Option<u64>,
    pub vm_swap: Option<u64>,
    /// Locked with `mlock` (`VmLck`).
    pub vm_lck: Option<u64>,
    /// Long-term pinned by drivers (`VmPin`, `cuMemHostRegister`/`cuMemHostAlloc` pages).
    pub vm_pin: Option<u64>,
    pub rss_anon: Option<u64>,
    pub rss_file: Option<u64>,
    pub rss_shmem: Option<u64>,
    pub threads: Option<u64>,
    /// `CapEff` bitmask (bit 14 is CAP_IPC_LOCK: mlock without the RLIMIT_MEMLOCK ceiling).
    pub cap_eff: Option<u64>,
}

pub fn parse_status(text: &str) -> ProcStatus {
    let mut status = ProcStatus::default();
    for line in text.lines() {
        let Some((key, rest)) = line.split_once(':') else { continue };
        let mut fields = rest.split_ascii_whitespace();
        let (Some(value), unit) = (fields.next(), fields.next()) else { continue };
        let slot = match key {
            "VmRSS" => &mut status.vm_rss,
            "VmHWM" => &mut status.vm_hwm,
            "VmSwap" => &mut status.vm_swap,
            "VmLck" => &mut status.vm_lck,
            "VmPin" => &mut status.vm_pin,
            "RssAnon" => &mut status.rss_anon,
            "RssFile" => &mut status.rss_file,
            "RssShmem" => &mut status.rss_shmem,
            "Threads" => {
                status.threads = value.parse().ok();
                continue;
            }
            "CapEff" => {
                status.cap_eff = u64::from_str_radix(value, 16).ok();
                continue;
            }
            _ => continue,
        };
        *slot = kib(value, unit);
    }
    status
}

/// `Max locked memory` of `/proc/self/limits`: (soft, hard), `u64::MAX` = unlimited.
pub fn parse_memlock_limit(text: &str) -> Option<(u64, u64)> {
    let line = text.lines().find(|l| l.starts_with("Max locked memory"))?;
    let rest = line["Max locked memory".len()..].split_ascii_whitespace().collect::<Vec<_>>();
    let value = |s: &str| if s == "unlimited" { Some(u64::MAX) } else { s.parse::<u64>().ok() };
    let (soft, hard) = (value(rest.first()?)?, value(rest.get(1)?)?);
    Some((soft, hard))
}

/// One `some`/`full` line of a PSI file.
#[derive(Clone, Copy, Debug, Default, PartialEq, serde::Serialize)]
pub struct PsiLine {
    pub avg10: f64,
    pub avg60: f64,
    pub avg300: f64,
    pub total_us: u64,
}

/// `/proc/pressure/memory` (or a cgroup's `memory.pressure`).
#[derive(Clone, Copy, Debug, Default, PartialEq, serde::Serialize)]
pub struct Psi {
    pub some: PsiLine,
    pub full: PsiLine,
}

pub fn parse_psi(text: &str) -> Option<Psi> {
    let mut psi = Psi::default();
    let (mut some, mut full) = (false, false);
    for line in text.lines() {
        let mut fields = line.split_ascii_whitespace();
        let kind = fields.next()?;
        let mut parsed = PsiLine::default();
        let mut complete = 0;
        for field in fields {
            let (key, value) = field.split_once('=')?;
            match key {
                "avg10" => (parsed.avg10, complete) = (value.parse().ok()?, complete + 1),
                "avg60" => (parsed.avg60, complete) = (value.parse().ok()?, complete + 1),
                "avg300" => (parsed.avg300, complete) = (value.parse().ok()?, complete + 1),
                "total" => (parsed.total_us, complete) = (value.parse().ok()?, complete + 1),
                _ => {}
            }
        }
        if complete != 4 || !parsed.avg10.is_finite() || !parsed.avg60.is_finite() || !parsed.avg300.is_finite() {
            return None;
        }
        match kind {
            "some" => (psi.some, some) = (parsed, true),
            "full" => (psi.full, full) = (parsed, true),
            _ => return None,
        }
    }
    (some && full).then_some(psi)
}

/// `key value` files (`memory.stat`, `memory.events`, `/proc/vmstat`): the value of `wanted`, if printed exactly once.
pub fn flat_keyed(text: &str, wanted: &str) -> Option<u64> {
    let mut found = None;
    for line in text.lines() {
        let mut fields = line.split_ascii_whitespace();
        if fields.next() == Some(wanted) {
            if found.is_some() {
                return None;
            }
            let value = fields.next()?.parse::<u64>().ok()?;
            if fields.next().is_some() {
                return None;
            }
            found = Some(value);
        }
    }
    found
}

/// A cgroup v2 limit file: `max` = no limit (`None` inside `Some`), a number, or unreadable (`None`).
pub fn parse_cgroup_limit(text: &str) -> Option<Option<u64>> {
    let t = text.trim();
    if t == "max" {
        return Some(None);
    }
    t.parse::<u64>().ok().map(Some)
}

/// The unified (v2) hierarchy path of `/proc/self/cgroup`: the line `0::/path`.
pub fn parse_cgroup_path(text: &str) -> Option<String> {
    text.lines().find_map(|l| l.strip_prefix("0::")).map(|p| p.trim().to_owned())
}

/// The `memory` controller line of a cgroup v1 (or hybrid) `/proc/self/cgroup`: `5:memory:/path`.
pub fn parse_cgroup_v1_memory_path(text: &str) -> Option<String> {
    text.lines().find_map(|line| {
        let mut parts = line.splitn(3, ':');
        let (_id, controllers, path) = (parts.next()?, parts.next()?, parts.next()?);
        controllers.split(',').any(|c| c == "memory").then(|| path.trim().to_owned())
    })
}

/// `memory.events` counters.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Serialize)]
pub struct CgroupEvents {
    pub low: u64,
    pub high: u64,
    pub max: u64,
    pub oom: u64,
    pub oom_kill: u64,
}

pub fn parse_cgroup_events(text: &str) -> Option<CgroupEvents> {
    Some(CgroupEvents {
        low: flat_keyed(text, "low")?,
        high: flat_keyed(text, "high")?,
        max: flat_keyed(text, "max")?,
        oom: flat_keyed(text, "oom")?,
        oom_kill: flat_keyed(text, "oom_kill")?,
    })
}

/// One mapping of `/proc/self/smaps`, bytes.
#[derive(Clone, Debug, Default, PartialEq, Eq, serde::Serialize)]
pub struct SmapsEntry {
    pub start: u64,
    pub end: u64,
    pub perms: String,
    pub path: String,
    pub size: u64,
    pub rss: u64,
    pub swap: u64,
    pub locked: u64,
    pub shmem_pmd_mapped: u64,
}

/// Parse `/proc/self/smaps`. A malformed header or counter line stops the entry (never fabricates numbers).
pub fn parse_smaps(text: &str) -> Vec<SmapsEntry> {
    let mut entries: Vec<SmapsEntry> = Vec::new();
    for line in text.lines() {
        let first = line.split_ascii_whitespace().next().unwrap_or("");
        let is_header = first.contains('-') && first.chars().all(|c| c.is_ascii_hexdigit() || c == '-') && !first.ends_with(':');
        if is_header {
            let mut fields = line.split_ascii_whitespace();
            let range = fields.next().unwrap_or("");
            let perms = fields.next().unwrap_or("").to_owned();
            // offset dev inode [path...]
            let _offset = fields.next();
            let _dev = fields.next();
            let _inode = fields.next();
            let path = fields.collect::<Vec<_>>().join(" ");
            let Some((a, b)) = range.split_once('-') else { continue };
            let (Ok(start), Ok(end)) = (u64::from_str_radix(a, 16), u64::from_str_radix(b, 16)) else { continue };
            entries.push(SmapsEntry { start, end, perms, path, ..SmapsEntry::default() });
        } else if let Some(entry) = entries.last_mut() {
            let Some((key, rest)) = line.split_once(':') else { continue };
            let mut fields = rest.split_ascii_whitespace();
            let (Some(value), unit) = (fields.next(), fields.next()) else { continue };
            let Some(bytes) = kib(value, unit) else { continue };
            match key {
                "Size" => entry.size = bytes,
                "Rss" => entry.rss = bytes,
                "Swap" => entry.swap = bytes,
                "Locked" => entry.locked = bytes,
                "ShmemPmdMapped" => entry.shmem_pmd_mapped = bytes,
                _ => {}
            }
        }
    }
    entries
}

#[cfg(test)]
mod tests {
    use super::*;

    const MEMINFO: &str = "MemTotal:       127091644 kB\nMemFree:         2612464 kB\nMemAvailable:   20699384 kB\nBuffers:           37200 kB\n\
Cached:         73044620 kB\nSwapCached:        22052 kB\nSwapTotal:      65535996 kB\nSwapFree:       65452100 kB\nShmem:          54338244 kB\n\
Mlocked:            8724 kB\nUnevictable:        8724 kB\nHugePages_Total:       0\nHugepagesize:       2048 kB\nHugetlb:               0 kB\n";

    #[test]
    fn meminfo_reads_the_5090_server_snapshot() {
        let m = parse_meminfo(MEMINFO);
        assert_eq!(m.mem_total, Some(127_091_644 * 1024));
        assert_eq!(m.mem_available, Some(20_699_384 * 1024));
        assert_eq!(m.swap_total, Some(65_535_996 * 1024));
        assert_eq!(m.shmem, Some(54_338_244 * 1024));
        assert_eq!(m.hugepages_total, Some(0));
        assert_eq!(m.hugepage_size, Some(2048 * 1024));
        assert_eq!(m.hugetlb, Some(0));
    }

    #[test]
    fn meminfo_never_turns_a_malformed_or_duplicated_number_into_a_value() {
        for bad in [
            "MemAvailable: -1 kB\n",
            "MemAvailable: 1 MB\n",
            "MemAvailable: x kB\n",
            "MemAvailable: 18446744073709551615 kB\n",
            "MemAvailable: 1 kB extra\n",
            "MemAvailable: 1 kB\nMemAvailable: 2 kB\n",
        ] {
            assert_eq!(parse_meminfo(bad).mem_available, None, "{bad:?}");
        }
        assert_eq!(parse_meminfo("").mem_total, None);
        assert_eq!(parse_meminfo("MemAvailableX: 5 kB\n").mem_available, None);
        assert_eq!(parse_meminfo("MemAvailable:\t7\tkB\r\n").mem_available, Some(7 * 1024));
    }

    #[test]
    fn status_reads_pinned_locked_and_swap() {
        let t = "Name:\tleleka\nVmPeak:\t 1 kB\nVmPin:\t 52428800 kB\nVmHWM:\t 70000000 kB\nVmRSS:\t 61000000 kB\nRssAnon:\t 1000 kB\nRssFile:\t 2000 kB\n\
RssShmem:\t 3000 kB\nVmSwap:\t 12 kB\nVmLck:\t 8 kB\nThreads:\t 41\nCapEff:\t0000000000004000\n";
        let s = parse_status(t);
        assert_eq!(s.vm_pin, Some(52_428_800 * 1024));
        assert_eq!(s.vm_rss, Some(61_000_000 * 1024));
        assert_eq!(s.vm_swap, Some(12 * 1024));
        assert_eq!(s.vm_lck, Some(8 * 1024));
        assert_eq!(s.threads, Some(41));
        assert_eq!(s.cap_eff.map(|c| c & (1 << 14) != 0), Some(true));
        assert_eq!(parse_status("VmRSS: 5 MB\n").vm_rss, None);
    }

    #[test]
    fn memlock_limit_reads_numbers_and_unlimited() {
        let t = "Limit                     Soft Limit           Hard Limit           Units     \nMax locked memory         8388608              8388608              bytes     \nMax address space         unlimited            unlimited            bytes     \n";
        assert_eq!(parse_memlock_limit(t), Some((8 << 20, 8 << 20)));
        let u = "Max locked memory         unlimited            unlimited            bytes     \n";
        assert_eq!(parse_memlock_limit(u), Some((u64::MAX, u64::MAX)));
        assert_eq!(parse_memlock_limit("Max stack size 1 2 bytes\n"), None);
    }

    #[test]
    fn psi_needs_both_lines_and_all_fields() {
        let t = "some avg10=0.00 avg60=0.01 avg300=0.00 total=2586497190\nfull avg10=1.50 avg60=0.01 avg300=0.00 total=2572226352\n";
        let p = parse_psi(t).unwrap();
        assert_eq!(p.some.total_us, 2_586_497_190);
        assert!((p.full.avg10 - 1.5).abs() < 1e-9);
        assert!(parse_psi("some avg10=0.00 avg60=0.01 avg300=0.00 total=1\n").is_none());
        assert!(parse_psi("some avg10=nan avg60=0 avg300=0 total=1\nfull avg10=0 avg60=0 avg300=0 total=1\n").is_none());
        assert!(parse_psi("some avg10=0 avg60=0 total=1\nfull avg10=0 avg60=0 avg300=0 total=1\n").is_none());
    }

    #[test]
    fn keyed_files_reject_duplicates_and_trailing_fields() {
        assert_eq!(flat_keyed("pswpout 12\npswpin 3\n", "pswpout"), Some(12));
        assert_eq!(flat_keyed("a 1\na 2\n", "a"), None);
        assert_eq!(flat_keyed("a 1 2\n", "a"), None);
        assert_eq!(flat_keyed("a x\n", "a"), None);
        assert_eq!(flat_keyed("", "a"), None);
    }

    #[test]
    fn cgroup_files() {
        assert_eq!(parse_cgroup_limit("max\n"), Some(None));
        assert_eq!(parse_cgroup_limit("1073741824\n"), Some(Some(1 << 30)));
        assert_eq!(parse_cgroup_limit("lots"), None);
        assert_eq!(parse_cgroup_path("0::/user.slice/user-1000.slice/session-578.scope\n").as_deref(), Some("/user.slice/user-1000.slice/session-578.scope"));
        assert_eq!(parse_cgroup_path("12:memory:/x\n"), None);
        assert_eq!(parse_cgroup_v1_memory_path("0::/init.scope\n5:memory:/docker/abc\n").as_deref(), Some("/docker/abc"));
        assert_eq!(parse_cgroup_v1_memory_path("5:cpu,cpuacct:/x\n0::/y\n"), None);
        let e = parse_cgroup_events("low 0\nhigh 3\nmax 4\noom 1\noom_kill 1\n").unwrap();
        assert_eq!((e.high, e.max, e.oom, e.oom_kill), (3, 4, 1, 1));
        assert!(parse_cgroup_events("low 0\nhigh 3\n").is_none());
    }

    #[test]
    fn smaps_finds_the_memfd_mapping_with_its_swap() {
        let t = "7f0000000000-7f0100000000 r--s 00000000 00:01 4242                       /memfd:kar-archive (deleted)\n\
Size:           4194304 kB\nKernelPageSize:        4 kB\nRss:             4000000 kB\nSwap:             194304 kB\nLocked:           0 kB\n\
55e0-55e1 r-xp 00000000 08:01 1 /usr/bin/x\nSize: 4 kB\nRss: 4 kB\nSwap: 0 kB\nLocked: 0 kB\n";
        let e = parse_smaps(t);
        assert_eq!(e.len(), 2);
        assert_eq!(e[0].path, "/memfd:kar-archive (deleted)");
        assert_eq!(e[0].swap, 194_304 * 1024);
        assert_eq!(e[0].rss, 4_000_000 * 1024);
        assert_eq!(e[0].end - e[0].start, 0x1_0000_0000);
        assert_eq!(e[1].path, "/usr/bin/x");
        assert!(parse_smaps("garbage\nSwap: 1 kB\n").is_empty());
    }
}
