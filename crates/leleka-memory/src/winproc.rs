//! Windows host facts rendered as the `/proc` text the governor already parses.
//!
//! The governor reads the host through [`crate::host::ProcSource`], a map from `/proc/...` paths to text. On Windows
//! the adapter answers the handful of paths below from Win32 (`GlobalMemoryStatusEx`, `GetProcessMemoryInfo`,
//! `GetProcessTimes`, `GetSystemTimes`) so that every parser, policy and report stays the one that runs on Linux.
//!
//! The formatters are pure and tested on every platform; the Win32 calls that feed them live in the adapter crate
//! `leleka-memory-os` (`windows_host.rs`), so this crate links no operating-system API.
//! Fields Windows cannot answer (`Threads`, `VmLck`, `VmPin`, cgroups, PSI, `/proc/vmstat`) are left out, which the
//! parsers read as "unknown" and the governor fails closed on, exactly as for a kernel without that file.
//!
//! Approximations, stated once: `MemAvailable` is `ullAvailPhys` (free plus standby pages, the closest Windows figure);
//! swap is the commit limit minus physical memory (the page file); `RssAnon` is the working set that is private commit
//! (`min(PagefileUsage, WorkingSetSize)`), `RssFile` the rest of the working set (mapped file pages).

/// `GlobalMemoryStatusEx`, in bytes.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SystemMemory {
    pub total_phys: u64,
    pub avail_phys: u64,
    /// Commit limit: physical memory plus page file.
    pub total_commit: u64,
    pub avail_commit: u64,
}

/// `GetProcessMemoryInfo`, in bytes.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ProcessMemory {
    pub working_set: u64,
    pub peak_working_set: u64,
    /// `PagefileUsage`: the process's private commit charge.
    pub private_commit: u64,
}

fn kb(bytes: u64) -> u64 {
    bytes / 1024
}

/// `/proc/meminfo`.
pub fn meminfo_text(m: &SystemMemory) -> String {
    let swap_total = m.total_commit.saturating_sub(m.total_phys);
    let swap_used =
        m.total_commit.saturating_sub(m.avail_commit).saturating_sub(m.total_phys.saturating_sub(m.avail_phys));
    let swap_free = swap_total.saturating_sub(swap_used);
    format!(
        "MemTotal:       {} kB\n\
         MemFree:        {} kB\n\
         MemAvailable:   {} kB\n\
         SwapTotal:      {} kB\n\
         SwapFree:       {} kB\n",
        kb(m.total_phys),
        kb(m.avail_phys),
        kb(m.avail_phys),
        kb(swap_total),
        kb(swap_free)
    )
}

/// `/proc/self/status` (memory fields only).
pub fn status_text(p: &ProcessMemory) -> String {
    let anon = p.private_commit.min(p.working_set);
    let file = p.working_set - anon;
    format!(
        "VmRSS:\t{} kB\nVmHWM:\t{} kB\nRssAnon:\t{} kB\nRssFile:\t{} kB\n",
        kb(p.working_set),
        kb(p.peak_working_set),
        kb(anon),
        kb(file)
    )
}

/// `/proc/self/limits`: Windows has no `RLIMIT_MEMLOCK`; `VirtualLock` is bounded by the working-set quota and reports
/// its own failure, so the limit is reported unlimited (the lock plan then attempts and the attempt decides).
pub fn limits_text() -> String {
    concat!(
        "Limit                     Soft Limit           Hard Limit           Units\n",
        "Max locked memory         unlimited            unlimited            bytes\n"
    )
    .to_owned()
}

/// `/proc/self/stat` with only the fields the CPU telemetry reads: `utime` and `stime` (fields 14 and 15) in 10 ms
/// ticks.
pub fn self_stat_text(user_ticks: u64, kernel_ticks: u64) -> String {
    format!("1 (leleka) R 0 0 0 0 0 0 0 0 0 0 {user_ticks} {kernel_ticks} 0 0 20 0 1 0 0\n")
}

/// `/proc/stat` first line from `GetSystemTimes` (10 ms ticks; the kernel time includes the idle time).
pub fn stat_text(idle_ticks: u64, kernel_ticks: u64, user_ticks: u64) -> String {
    let system = kernel_ticks.saturating_sub(idle_ticks);
    format!("cpu  {user_ticks} 0 {system} {idle_ticks} 0 0 0 0\n")
}

/// FILETIME units (100 ns) to the 10 ms ticks `USER_HZ = 100` of the Linux readers.
pub fn ticks_of_100ns(units: u64) -> u64 {
    units / 100_000
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{procfs, telemetry};

    const GIB: u64 = 1 << 30;

    #[test]
    fn meminfo_round_trips_through_the_linux_parser() {
        let text = meminfo_text(&SystemMemory {
            total_phys: 48 * GIB,
            avail_phys: 30 * GIB,
            total_commit: 80 * GIB,
            avail_commit: 55 * GIB,
        });
        let info = procfs::parse_meminfo(&text);
        assert_eq!(info.mem_total, Some(48 * GIB));
        assert_eq!(info.mem_available, Some(30 * GIB));
        // page file 32 GiB, of which 7 GiB used: commit used 25 GiB less physical used 18 GiB
        assert_eq!(info.swap_total, Some(32 * GIB));
        assert_eq!(info.swap_free, Some(25 * GIB));
    }

    #[test]
    fn status_and_limits_round_trip() {
        let status = procfs::parse_status(&status_text(&ProcessMemory {
            working_set: 10 * GIB,
            peak_working_set: 12 * GIB,
            private_commit: 3 * GIB,
        }));
        assert_eq!(status.vm_rss, Some(10 * GIB));
        assert_eq!(status.vm_hwm, Some(12 * GIB));
        assert_eq!(status.rss_anon, Some(3 * GIB));
        assert_eq!(status.rss_file, Some(7 * GIB));
        assert_eq!(status.vm_lck, None);
        assert_eq!(procfs::parse_memlock_limit(&limits_text()), Some((u64::MAX, u64::MAX)));
        // a commit charge above the working set (pages out) never makes the file part negative
        let paged = procfs::parse_status(&status_text(&ProcessMemory {
            working_set: GIB,
            peak_working_set: GIB,
            private_commit: 4 * GIB,
        }));
        assert_eq!((paged.rss_anon, paged.rss_file), (Some(GIB), Some(0)));
    }

    #[test]
    fn cpu_text_round_trips_through_the_telemetry_parsers() {
        assert_eq!(telemetry::parse_self_stat_ticks(&self_stat_text(1200, 300)), Some(1500));
        // busy = user + (kernel - idle) = 400 + 100; total adds the idle 900
        assert_eq!(telemetry::parse_stat_cpu(&stat_text(900, 1000, 400)), Some((500, 1400)));
        assert_eq!(ticks_of_100ns(10_000_000), 100);
    }
}
