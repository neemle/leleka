//! Systems without an adapter: nothing is asked and nothing is held.

use leleka_engine_core::host_activity::{KeepUp, PowerRequests};

pub(crate) struct NoPowerRequests;

impl PowerRequests for NoPowerRequests {
    fn request(&self, _: KeepUp) -> bool {
        false
    }
    fn release(&self, _: KeepUp) {}
}
