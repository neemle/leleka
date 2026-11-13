//! Windows host facts for the memory governor: Win32 answers rendered as the `/proc` text the governor parses.
//!
//! `leleka_memory::winproc` holds the pure formatters (tested on every platform); this module makes the Win32 calls
//! that feed them and implements the `ProcSource` port over them. Paths Windows cannot answer (`/proc/vmstat`, cgroups,
//! PSI) report NotFound, which the parsers read as "unknown" and the governor fails closed on.

use leleka_memory::ProcSource;
use leleka_memory::winproc::{limits_text, meminfo_text, self_stat_text, stat_text, status_text};
use std::io;

/// The Windows host: [`ProcSource`] answered from Win32.
#[derive(Clone, Copy, Debug, Default)]
pub struct WindowsProc;

/// The text for `path`, or `None` when Windows has nothing to say (the caller reports NotFound).
fn read_text(path: &str) -> Option<String> {
    match path {
        "/proc/meminfo" => win32::system_memory().map(|m| meminfo_text(&m)),
        "/proc/self/status" => win32::process_memory().map(|p| status_text(&p)),
        "/proc/self/limits" => Some(limits_text()),
        "/proc/self/stat" => win32::process_times().map(|(user, kernel)| self_stat_text(user, kernel)),
        "/proc/stat" => win32::system_times().map(|(idle, kernel, user)| stat_text(idle, kernel, user)),
        _ => None,
    }
}

impl ProcSource for WindowsProc {
    fn read(&self, path: &str) -> io::Result<String> {
        read_text(path).ok_or_else(|| io::Error::new(io::ErrorKind::NotFound, path.to_owned()))
    }
    fn count_entries(&self, path: &str) -> io::Result<usize> {
        Err(io::Error::new(io::ErrorKind::NotFound, path.to_owned()))
    }
    /// Windows counts the mapped pages a process still has in its working set as in use, so a file-mapped expert bank
    /// that was touched looks like pressure to the governor although the OS could reclaim it.
    fn trim_working_set(&self) -> bool {
        win32::trim_working_set()
    }
}

#[allow(unsafe_code)]
mod win32 {
    use leleka_memory::winproc::{ProcessMemory, SystemMemory, ticks_of_100ns};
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

#[cfg(test)]
mod tests {
    use super::*;
    use leleka_memory::{procfs, telemetry};

    const GIB: u64 = 1 << 30;

    #[test]
    fn the_win32_readers_answer_plausible_numbers() {
        let host = WindowsProc;
        let info = procfs::parse_meminfo(&host.read("/proc/meminfo").unwrap());
        assert!(info.mem_total.unwrap() > GIB && info.mem_available.unwrap() <= info.mem_total.unwrap());
        let status = procfs::parse_status(&host.read("/proc/self/status").unwrap());
        assert!(status.vm_rss.unwrap() > 0);
        assert!(telemetry::parse_self_stat_ticks(&host.read("/proc/self/stat").unwrap()).is_some());
        assert!(telemetry::parse_stat_cpu(&host.read("/proc/stat").unwrap()).is_some());
        assert!(host.read("/proc/vmstat").is_err());
    }
}
