//! Windows host facts rendered as the `/proc` text the governor already parses.
//!
//! The governor reads the host through [`crate::host::ProcSource`], a map from `/proc/...` paths to text. On Windows
//! `RealProc` answers the handful of paths below from Win32 (`GlobalMemoryStatusEx`, `GetProcessMemoryInfo`,
//! `GetProcessTimes`, `GetSystemTimes`) so that every parser, policy and report stays the one that runs on Linux.
//!
//! The formatters are pure and tested on every platform; only [`read`] (the Win32 calls) is Windows-only.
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

/// The text for `path`, or `None` when Windows has nothing to say (the caller reports NotFound).
#[cfg(windows)]
pub fn read(path: &str) -> Option<String> {
    match path {
        "/proc/meminfo" => system_memory().map(|m| meminfo_text(&m)),
        "/proc/self/status" => process_memory().map(|p| status_text(&p)),
        "/proc/self/limits" => Some(limits_text()),
        "/proc/self/stat" => process_times().map(|(user, kernel)| self_stat_text(user, kernel)),
        "/proc/stat" => system_times().map(|(idle, kernel, user)| stat_text(idle, kernel, user)),
        _ => None,
    }
}

/// Trim this process's working set (Windows only; `false` elsewhere or on failure). Windows counts the mapped pages a
/// process still has in its working set as in use, so a file-mapped expert bank that was touched looks like pressure to
/// the governor although the OS could reclaim it.
pub fn trim_working_set() -> bool {
    #[cfg(windows)]
    {
        win32::trim_working_set()
    }
    #[cfg(not(windows))]
    {
        false
    }
}

#[cfg(windows)]
#[allow(unsafe_code)]
mod win32 {
    use super::{ProcessMemory, SystemMemory, ticks_of_100ns};
    use windows_sys::Win32::{
        Foundation::FILETIME,
        System::{
            ProcessStatus::{EmptyWorkingSet, GetProcessMemoryInfo, PROCESS_MEMORY_COUNTERS},
            SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX},
            Threading::{GetCurrentProcess, GetProcessTimes, GetSystemTimes},
        },
    };

    fn filetime(t: &FILETIME) -> u64 {
        (u64::from(t.dwHighDateTime) << 32) | u64::from(t.dwLowDateTime)
    }

    pub fn system_memory() -> Option<SystemMemory> {
        let mut s = MEMORYSTATUSEX {
            dwLength: std::mem::size_of::<MEMORYSTATUSEX>() as u32,
            dwMemoryLoad: 0,
            ullTotalPhys: 0,
            ullAvailPhys: 0,
            ullTotalPageFile: 0,
            ullAvailPageFile: 0,
            ullTotalVirtual: 0,
            ullAvailVirtual: 0,
            ullAvailExtendedVirtual: 0,
        };
        // SAFETY: a writable MEMORYSTATUSEX with dwLength set, as the API requires.
        if unsafe { GlobalMemoryStatusEx(&mut s) } == 0 {
            return None;
        }
        Some(SystemMemory {
            total_phys: s.ullTotalPhys,
            avail_phys: s.ullAvailPhys,
            total_commit: s.ullTotalPageFile,
            avail_commit: s.ullAvailPageFile,
        })
    }

    pub fn process_memory() -> Option<ProcessMemory> {
        // SAFETY: an all-zero PROCESS_MEMORY_COUNTERS is a valid value (plain integers).
        let mut c: PROCESS_MEMORY_COUNTERS = unsafe { std::mem::zeroed() };
        c.cb = std::mem::size_of::<PROCESS_MEMORY_COUNTERS>() as u32;
        // SAFETY: the pseudo handle of the current process is always valid; `c` is writable and `cb` is its size.
        if unsafe { GetProcessMemoryInfo(GetCurrentProcess(), &mut c, c.cb) } == 0 {
            return None;
        }
        Some(ProcessMemory {
            working_set: c.WorkingSetSize as u64,
            peak_working_set: c.PeakWorkingSetSize as u64,
            private_commit: c.PagefileUsage as u64,
        })
    }

    /// Move every trimmable page of this process (mapped expert-bank pages; page-locked and pinned ones stay) from its
    /// working set to the standby list: they stay cached, count as available again and come back with a soft fault.
    pub fn trim_working_set() -> bool {
        // SAFETY: the pseudo handle of the current process is always valid.
        unsafe { EmptyWorkingSet(GetCurrentProcess()) != 0 }
    }

    /// (user, kernel) ticks of this process.
    pub fn process_times() -> Option<(u64, u64)> {
        let zero = FILETIME { dwLowDateTime: 0, dwHighDateTime: 0 };
        let (mut created, mut exited, mut kernel, mut user) = (zero, zero, zero, zero);
        // SAFETY: the current-process pseudo handle and four writable FILETIMEs.
        if unsafe { GetProcessTimes(GetCurrentProcess(), &mut created, &mut exited, &mut kernel, &mut user) } == 0 {
            return None;
        }
        Some((ticks_of_100ns(filetime(&user)), ticks_of_100ns(filetime(&kernel))))
    }

    /// (idle, kernel including idle, user) ticks of the whole system.
    pub fn system_times() -> Option<(u64, u64, u64)> {
        let zero = FILETIME { dwLowDateTime: 0, dwHighDateTime: 0 };
        let (mut idle, mut kernel, mut user) = (zero, zero, zero);
        // SAFETY: three writable FILETIMEs.
        if unsafe { GetSystemTimes(&mut idle, &mut kernel, &mut user) } == 0 {
            return None;
        }
        Some((ticks_of_100ns(filetime(&idle)), ticks_of_100ns(filetime(&kernel)), ticks_of_100ns(filetime(&user))))
    }
}

#[cfg(windows)]
use win32::{process_memory, process_times, system_memory, system_times};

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

    #[cfg(windows)]
    #[test]
    fn the_win32_readers_answer_plausible_numbers() {
        let info = procfs::parse_meminfo(&read("/proc/meminfo").unwrap());
        assert!(info.mem_total.unwrap() > GIB && info.mem_available.unwrap() <= info.mem_total.unwrap());
        let status = procfs::parse_status(&read("/proc/self/status").unwrap());
        assert!(status.vm_rss.unwrap() > 0);
        assert!(telemetry::parse_self_stat_ticks(&read("/proc/self/stat").unwrap()).is_some());
        assert!(telemetry::parse_stat_cpu(&read("/proc/stat").unwrap()).is_some());
        assert!(read("/proc/vmstat").is_none());
    }
}
