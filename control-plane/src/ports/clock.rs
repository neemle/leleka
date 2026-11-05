//! The gateway's source of time, injectable so queue deadlines, uptime and response timestamps can be tested
//! without sleeping.

use std::time::{Duration, SystemTime, UNIX_EPOCH};
use tokio::time::Instant;

/// What `AppState` and the adapters hold.
pub type SharedClock = std::sync::Arc<dyn Clock>;

pub trait Clock: Send + Sync {
    /// Monotonic time (queue deadlines, activity stamps). It is tokio's `Instant`, so a test that pauses the tokio
    /// clock moves this one too.
    fn now(&self) -> Instant;

    /// Wall-clock time (response `created_at`, `started_at`, uptime).
    fn system_time(&self) -> SystemTime;

    /// The wall clock as the time since the Unix epoch; zero for a clock set before it.
    fn unix_time(&self) -> Duration {
        self.system_time()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
    }
}
