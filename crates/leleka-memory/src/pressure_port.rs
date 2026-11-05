//! The port the governor reads host memory through (STRA-338 S14).
//!
//! [`MemoryPressure`] answers "what does the host say about memory right now?" as one [`HostFacts`] reading, from
//! which the governor takes the available bytes, PSI, the cgroup event counters and the swap-out counter that feed the
//! [`crate::pressure::Monitor`]. It is also a [`ProcSource`], because the residency guard and the census still read
//! single files (`/proc/self/smaps`) through the same object.
//!
//! * [`ProcPressure`] is the adapter for production: `/proc` and `/sys` on Linux, the Win32 text renderings of
//!   `winproc.rs` on Windows, parsed by [`HostFacts::probe`] exactly as before.
//! * [`ScriptedPressure`] is the fixture: a list of readings handed out one per probe, the last one repeating, so a
//!   test can play a rising, falling or flapping host without touching the real one.
use crate::host::{FakeProc, HostFacts, ProcSource};
use std::io;
use std::sync::Mutex;

/// One reading of the host per call.
pub trait MemoryPressure: ProcSource + Send + Sync {
    /// The host facts now.
    fn facts(&self) -> HostFacts;
}

impl<T: ProcSource + ?Sized> ProcSource for std::sync::Arc<T> {
    fn read(&self, path: &str) -> io::Result<String> {
        (**self).read(path)
    }
    fn count_entries(&self, path: &str) -> io::Result<usize> {
        (**self).count_entries(path)
    }
}

/// The real host, read through a [`ProcSource`] (`RealProc` in production).
#[derive(Clone, Copy, Debug, Default)]
pub struct ProcPressure<S>(pub S);

impl<S: ProcSource> ProcSource for ProcPressure<S> {
    fn read(&self, path: &str) -> io::Result<String> {
        self.0.read(path)
    }
    fn count_entries(&self, path: &str) -> io::Result<usize> {
        self.0.count_entries(path)
    }
}

impl<S: ProcSource + Send + Sync> MemoryPressure for ProcPressure<S> {
    fn facts(&self) -> HostFacts {
        HostFacts::probe(&self.0)
    }
}

/// A scripted host: reading `n` of the script is the answer of probe `n`; past the end the last one repeats.
#[derive(Debug)]
pub struct ScriptedPressure {
    script: Vec<HostFacts>,
    state: Mutex<usize>,
}

impl ScriptedPressure {
    /// A script of ready readings (at least one).
    pub fn new(script: Vec<HostFacts>) -> Self {
        assert!(
            !script.is_empty(),
            "a scripted host needs at least one reading"
        );
        Self {
            script,
            state: Mutex::new(0),
        }
    }

    /// A script of hosts that differ only in `MemAvailable`, in MiB, with 121 GiB in total and no swap.
    pub fn available_mib(readings: &[u64]) -> Self {
        Self::new(
            readings
                .iter()
                .map(|mib| host_with_available(*mib))
                .collect(),
        )
    }

    /// How many times the host was probed.
    pub fn probes(&self) -> usize {
        *self.state.lock().unwrap_or_else(|p| p.into_inner())
    }
}

fn host_with_available(mib: u64) -> HostFacts {
    let meminfo = format!(
        "MemTotal: {} kB\nMemAvailable: {} kB\nSwapTotal: 0 kB\nSwapFree: 0 kB\n",
        121 * 1024 * 1024,
        mib * 1024
    );
    let status = "VmRSS: 1000 kB\nThreads: 3\n";
    HostFacts::probe(
        &FakeProc::default()
            .with("/proc/meminfo", &meminfo)
            .with("/proc/self/status", status),
    )
}

impl ProcSource for ScriptedPressure {
    fn read(&self, path: &str) -> io::Result<String> {
        Err(io::Error::new(io::ErrorKind::NotFound, path.to_owned()))
    }
    fn count_entries(&self, path: &str) -> io::Result<usize> {
        Err(io::Error::new(io::ErrorKind::NotFound, path.to_owned()))
    }
}

impl MemoryPressure for ScriptedPressure {
    fn facts(&self) -> HostFacts {
        let mut next = self.state.lock().unwrap_or_else(|p| p.into_inner());
        let facts = self.script[(*next).min(self.script.len() - 1)].clone();
        *next += 1;
        facts
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::host::RealProc;

    #[test]
    fn the_script_plays_in_order_and_repeats_its_last_reading() {
        let host = ScriptedPressure::available_mib(&[8000, 2000]);
        let seen: Vec<_> = (0..4).map(|_| host.facts().effective_available()).collect();
        assert_eq!(
            seen,
            [
                Some(8000 << 20),
                Some(2000 << 20),
                Some(2000 << 20),
                Some(2000 << 20)
            ]
        );
        assert_eq!(host.probes(), 4);
    }

    #[test]
    fn a_scripted_host_has_no_files_so_file_based_facts_read_as_unknown() {
        let host = ScriptedPressure::available_mib(&[1]);
        assert!(host.read("/proc/self/smaps").is_err());
        assert!(host.count_entries("/proc/self/fd").is_err());
    }

    #[test]
    fn the_real_adapter_probes_through_its_source() {
        let fake = FakeProc::default().with(
            "/proc/meminfo",
            "MemTotal: 2048 kB\nMemAvailable: 1024 kB\n",
        );
        let pressure = ProcPressure(fake);
        assert_eq!(pressure.facts().effective_available(), Some(1024 << 10));
        assert_eq!(pressure.facts(), HostFacts::probe(&pressure));
        let _real: ProcPressure<RealProc> = ProcPressure::default();
    }
}
