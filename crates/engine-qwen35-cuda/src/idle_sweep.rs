//! The period of the idle loop's housekeeping (STRA-338 S14).
//!
//! The serve loop wakes every 100 ms to look for a command; between commands it expires the sessions nobody has used
//! for the retention time, but not on every wake-up. [`IdleSweep`] is that decision on its own: it reads the clock
//! it is handed, so the cadence is tested without waiting.
use leleka_obs::time::Clock;
use std::time::{Duration, Instant};

/// "Is it time to sweep again?", with the period measured from the last sweep that was due.
#[derive(Clone, Copy, Debug)]
pub(crate) struct IdleSweep {
    every: Duration,
    last: Instant,
}

impl IdleSweep {
    /// A sweep that is first due `every` after `clock`'s present reading.
    pub(crate) fn new(every: Duration, clock: &impl Clock) -> Self {
        Self {
            every,
            last: clock.now(),
        }
    }

    /// True when `every` has passed since the last due sweep (or since `new`); the next period then starts now.
    pub(crate) fn due(&mut self, clock: &impl Clock) -> bool {
        let now = clock.now();
        let due = now.saturating_duration_since(self.last) >= self.every;
        if due {
            self.last = now;
        }
        due
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use leleka_obs::time::ManualClock;

    #[test]
    fn a_sweep_is_due_once_per_period_and_the_period_restarts_when_it_fires() {
        let clock = ManualClock::new();
        let mut sweep = IdleSweep::new(Duration::from_secs(15), &clock);
        assert!(!sweep.due(&clock), "not at the start");
        clock.advance_ms(14_999);
        assert!(!sweep.due(&clock), "a millisecond early");
        clock.advance_ms(1);
        assert!(sweep.due(&clock), "exactly at the period");
        assert!(!sweep.due(&clock), "the period restarted");
        clock.advance_ms(15_000);
        assert!(sweep.due(&clock));
    }

    #[test]
    fn a_long_gap_gives_one_sweep_not_a_burst() {
        let clock = ManualClock::new();
        let mut sweep = IdleSweep::new(Duration::from_secs(15), &clock);
        clock.advance(Duration::from_secs(600));
        assert!(sweep.due(&clock));
        assert!(!sweep.due(&clock));
    }
}
