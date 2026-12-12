//! Keeping the host awake while model work runs: the port to the operating system's power requests and the count of
//! the work that holds them. It keeps a machine from going to sleep and, on request, from idle-locking; it has no
//! say over the GPU's power limit.

use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

/// One thing the host can be asked to keep up.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum KeepUp {
    /// The machine does not go to sleep when idle and this process is not suspended. The screen may still turn off.
    Machine,
    /// The screen stays on. THIS BLOCKS THE IDLE LOCK that follows the screen turning off.
    Display,
}

/// The port to the operating system's power requests. `HostActivity` never asks twice for what it already holds.
pub trait PowerRequests: Send + Sync {
    /// `false`: nothing is held (the adapter reports why), so there is nothing to release.
    fn request(&self, what: KeepUp) -> bool;
    fn release(&self, what: KeepUp);
}

#[derive(Default)]
struct Holding {
    /// Loads and requests in flight.
    work: usize,
    display_wanted: bool,
    machine_held: bool,
    display_held: bool,
}

/// Counts the work in flight and holds the power requests exactly while there is some.
pub struct HostActivity {
    port: Box<dyn PowerRequests>,
    holding: Mutex<Holding>,
}

/// One unit of model work. The host is kept up until the last one is dropped.
#[must_use = "the host is kept up only while the hold lives"]
pub struct WorkHold(Arc<HostActivity>);

impl HostActivity {
    pub fn new(port: Box<dyn PowerRequests>) -> Arc<Self> {
        Arc::new(Self { port, holding: Mutex::new(Holding::default()) })
    }

    pub fn hold(self: &Arc<Self>) -> WorkHold {
        self.change(|holding| holding.work += 1);
        WorkHold(Arc::clone(self))
    }

    /// Whether work also keeps the screen on, and so blocks the idle lock. Applies to the work in flight too.
    pub fn keep_display_on_while_working(&self, wanted: bool) {
        self.change(|holding| holding.display_wanted = wanted);
    }

    /// Change the facts and bring the requests in line with them, under one lock so the two cannot cross.
    fn change(&self, edit: impl FnOnce(&mut Holding)) {
        let mut holding = self.lock();
        edit(&mut holding);
        let busy = holding.work > 0;
        holding.machine_held = self.bring(KeepUp::Machine, holding.machine_held, busy);
        let display = busy && holding.display_wanted;
        holding.display_held = self.bring(KeepUp::Display, holding.display_held, display);
    }

    /// Whether `what` is held after moving from `held` towards `wanted`.
    fn bring(&self, what: KeepUp, held: bool, wanted: bool) -> bool {
        match (held, wanted) {
            (false, true) => self.port.request(what),
            (true, false) => {
                self.port.release(what);
                false
            }
            _ => held,
        }
    }

    /// A release must not be lost to a panic elsewhere, so a poisoned lock is still used.
    fn lock(&self) -> MutexGuard<'_, Holding> {
        self.holding.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

impl Drop for WorkHold {
    fn drop(&mut self) {
        self.0.change(|holding| holding.work -= 1);
    }
}

#[cfg(test)]
mod tests;
