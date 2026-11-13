//! The operating-system side of `leleka-memory` (STRA-338): everything that calls `libc` or Win32.
//!
//! `leleka-memory` decides (plans, levels, sheds, lock decisions) and stays free of OS crates; this crate implements
//! the ports it defines:
//!
//! * [`LinuxPageLocking`] is `leleka_memory::lock::PageLocking` over `mmap`, `mlock`, `mincore` and `madvise`;
//! * [`WindowsProc`] is `leleka_memory::ProcSource` over Win32, rendered in the `/proc` text formats;
//! * [`heap`] gives freed glibc heap pages back to the kernel and reads allocator totals.
//!
//! The composition roots (`leleka-engine-qwen35-cuda`, `leleka-deploy`) build the governor from these.

pub mod heap;

#[cfg(all(target_os = "linux", target_pointer_width = "64"))]
mod linux_page_locking;
#[cfg(windows)]
mod windows_host;

#[cfg(all(target_os = "linux", target_pointer_width = "64"))]
pub use linux_page_locking::LinuxPageLocking;
#[cfg(windows)]
pub use windows_host::WindowsProc;

/// The real host as a [`leleka_memory::ProcSource`]: Win32 facts on Windows, the `/proc` and `/sys` files elsewhere.
#[cfg(windows)]
pub type HostProc = WindowsProc;
/// The real host as a [`leleka_memory::ProcSource`]: Win32 facts on Windows, the `/proc` and `/sys` files elsewhere.
#[cfg(not(windows))]
pub type HostProc = leleka_memory::RealProc;

/// A governor over the real host: the host facts of this platform and, on 64-bit Linux, the page-locking adapter of the
/// archive guard.
pub fn real_governor(cfg: leleka_memory::GovernorConfig) -> leleka_memory::Governor {
    use leleka_memory::{Governor, ProcPressure};
    use leleka_obs::time::AnyClock;
    let pressure = ProcPressure(HostProc::default());
    #[cfg(all(target_os = "linux", target_pointer_width = "64"))]
    {
        Governor::with_page_locking(cfg, pressure, AnyClock::System, std::sync::Arc::new(LinuxPageLocking))
    }
    #[cfg(not(all(target_os = "linux", target_pointer_width = "64")))]
    {
        Governor::with_parts(cfg, pressure, AnyClock::System)
    }
}
