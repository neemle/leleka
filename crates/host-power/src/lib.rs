//! The adapter of `leleka_engine_core::host_activity::PowerRequests` for the system this binary was built for. It only
//! asks the system to stay up while work runs: it never changes a power plan, a timeout, the registry or a lock
//! setting.

use leleka_engine_core::host_activity::PowerRequests;

#[cfg(not(windows))]
mod no_requests;
#[cfg(windows)]
mod windows_requests;

/// The power requests of this host: Windows power requests, or nothing on a system without an adapter.
pub fn platform_power_requests() -> Box<dyn PowerRequests> {
    #[cfg(windows)]
    let requests = windows_requests::WindowsPowerRequests::new();
    #[cfg(not(windows))]
    let requests = no_requests::NoPowerRequests;
    Box::new(requests)
}
