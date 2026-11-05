use std::{
    sync::{Arc, Mutex},
    time::{Duration, SystemTime, UNIX_EPOCH},
};

use tokio::time::Instant;

use crate::ports::Clock;

/// A clock that moves only when the test says so.
pub struct ManualClock {
    base: Instant,
    epoch: SystemTime,
    elapsed: Mutex<Duration>,
}

impl ManualClock {
    /// Starts at `unix_secs` seconds after the epoch.
    pub fn new(unix_secs: u64) -> Arc<Self> {
        Arc::new(Self {
            base: Instant::now(),
            epoch: UNIX_EPOCH + Duration::from_secs(unix_secs),
            elapsed: Mutex::new(Duration::ZERO),
        })
    }

    pub fn advance(&self, by: Duration) {
        *self.elapsed.lock().unwrap() += by;
    }

    fn elapsed(&self) -> Duration {
        *self.elapsed.lock().unwrap()
    }
}

impl Clock for ManualClock {
    fn now(&self) -> Instant {
        self.base + self.elapsed()
    }

    fn system_time(&self) -> SystemTime {
        self.epoch + self.elapsed()
    }
}
