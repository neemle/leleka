//! The memory services of one engine: the governor (with its inventory and the report it publishes) and the sampler
//! threads that drive it. The composition root creates one `MemoryServices` per engine and hands the same handle to
//! every owner that accounts or asks for memory, so nothing reaches the governor through a process-wide cell and a test
//! builds its own.

use crate::governor::{Governor, SamplerGuard};
use std::fmt;
use std::sync::{Arc, Mutex};

#[derive(Default)]
struct Slot {
    governor: Option<Governor>,
    /// RAM the start plan keeps for the hot part of a file-mapped expert bank (0: the bank is a RAM copy).
    mapped_working_set: u64,
    /// Stops the sampler threads when the last handle of the services is dropped.
    sampler: Option<SamplerGuard>,
}

/// The governor of one engine, empty until the engine's start installs it. Cheap to clone: every clone is the same
/// services.
#[derive(Clone, Default)]
pub struct MemoryServices {
    slot: Arc<Mutex<Slot>>,
}

impl MemoryServices {
    /// Services with no governor yet: every owner that asks sees "no governor", as a process that never installed one.
    pub fn new() -> Self {
        Self::default()
    }

    /// Services that already hold `governor`, without a sampler thread: a test's own governor.
    pub fn with_governor(governor: Governor) -> Self {
        let services = Self::new();
        services.slot().governor = Some(governor);
        services
    }

    fn slot(&self) -> std::sync::MutexGuard<'_, Slot> {
        self.slot.lock().unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    /// Record the RAM the start plan expects the hot part of a file-mapped expert bank to hold (0 for a RAM copy): the
    /// cache budgets of the stack's open subtract it from what the host has.
    pub fn set_mapped_working_set(&self, bytes: u64) {
        self.slot().mapped_working_set = bytes;
    }

    /// What `set_mapped_working_set` recorded (0 before the start plan ran).
    pub fn mapped_working_set(&self) -> u64 {
        self.slot().mapped_working_set
    }

    /// The governor, once installed (a handle to the one governor of these services).
    pub fn governor(&self) -> Option<Governor> {
        self.slot().governor.clone()
    }

    /// Make `governor` the governor of these services (the first install wins; later ones are returned unchanged) and
    /// start the sampler of the installed one, once. Returns the installed governor.
    pub fn install(&self, governor: Governor) -> Governor {
        let mut slot = self.slot();
        let installed = slot.governor.get_or_insert(governor).clone();
        if slot.sampler.is_none() {
            slot.sampler = Some(installed.spawn_sampler());
        }
        installed
    }

    /// The last report the sampler published (JSON text), for the status surface; `None` before a governor exists.
    pub fn published_report(&self) -> Option<String> {
        self.governor()?.published_report()
    }
}

impl fmt::Debug for MemoryServices {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("MemoryServices").field("governor_installed", &self.slot().governor.is_some()).finish()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::governor::GovernorConfig;
    use crate::host::FakeProc;
    use crate::inventory::{Entry, Space, When};
    use crate::plan::Policy;

    fn governor() -> Governor {
        Governor::new(GovernorConfig::new(Policy::for_host(16 << 30, false)), Arc::new(FakeProc::default()))
    }

    fn rows(governor: &Governor) -> usize {
        governor.inventory().to_json()["entries"].as_array().unwrap().len()
    }

    fn one_class() -> Entry {
        Entry::new("kv", "host", Space::HostPinned, When::Startup, "formula").bytes(7)
    }

    #[test]
    fn services_start_empty_and_the_first_install_wins() {
        let services = MemoryServices::new();
        assert!(services.governor().is_none());
        assert!(services.published_report().is_none());
        let first = services.install(governor());
        first.inventory().set(one_class());
        let second = services.install(governor());
        assert_eq!(rows(&second), 1, "the second install returns the first governor");
        assert_eq!(rows(&services.governor().expect("installed")), 1);
    }

    #[test]
    fn two_services_hold_two_governors_with_their_own_inventory_and_report() {
        let (a, b) = (MemoryServices::with_governor(governor()), MemoryServices::with_governor(governor()));
        let (ga, gb) = (a.governor().unwrap(), b.governor().unwrap());
        ga.inventory().set(one_class());
        assert_eq!((rows(&ga), rows(&gb)), (1, 0));
        ga.publish();
        assert!(a.published_report().is_some());
        assert!(b.published_report().is_none());
    }
}
