//! The clock of the asynchronous code of `strata-desktop-core`: the tokio runtime's own, so a test that pauses tokio
//! time (`tokio::time::pause`) moves every deadline and wait here at once.
//!
//! A deadline is read as `RuntimeClock.now() + timeout` and handed to `timeout_at` or compared in a poll loop. Code
//! that owns its state (the node, the pool) keeps a `leleka_obs::time` clock instead and can be given a manual one.

use tokio::time::Instant;

/// A source of tokio-clock readings.
pub trait Clock {
    /// The current reading of the runtime clock.
    fn now(&self) -> Instant;
}

/// The runtime clock the production code runs on.
#[derive(Clone, Copy, Debug, Default)]
pub struct RuntimeClock;

impl Clock for RuntimeClock {
    fn now(&self) -> Instant {
        Instant::now()
    }
}
