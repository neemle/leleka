//! Monotonic time as a port (STRA-338 S14).
//!
//! Decision code that has a deadline, a window or an accounting period reads time through [`Clock`] instead of calling
//! `Instant::now()`. [`SystemClock`] is the adapter for production (zero-sized, one `Instant::now()`); [`ManualClock`]
//! is the fixture for tests: it moves only when the test says so. The reading is a plain [`Instant`], so a value read
//! from either clock can be stored, compared and passed on without a conversion.
//!
//! Use it at coarse points (a request, an admission decision, a sampling tick). Hot loops (per token, per layer, per
//! kernel) take the reading once and compare it themselves; a struct that holds a clock is generic over it with
//! [`SystemClock`] as the default, so nothing is boxed and nothing is dispatched dynamically. [`AnyClock`] is for the
//! rare owner that cannot be generic (a process-wide singleton).
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

/// A source of monotonic readings.
pub trait Clock {
    /// The current reading.
    fn now(&self) -> Instant;

    /// Time since `earlier`, zero when `earlier` is in the future.
    fn since(&self, earlier: Instant) -> Duration {
        self.now().saturating_duration_since(earlier)
    }
}

impl<C: Clock + ?Sized> Clock for &C {
    fn now(&self) -> Instant {
        (**self).now()
    }
}

/// The operating system's monotonic clock.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SystemClock;

impl Clock for SystemClock {
    #[inline]
    fn now(&self) -> Instant {
        Instant::now()
    }
}

/// A clock that only moves when told to; clones share one timeline. A [`Self::ticking`] clock also moves by a fixed
/// step after every reading, which makes a polling loop with a deadline finish in a known number of rounds.
#[derive(Clone, Debug)]
pub struct ManualClock {
    base: Instant,
    advanced_ns: Arc<AtomicU64>,
    tick_ns: u64,
}

impl ManualClock {
    /// A clock standing at an arbitrary starting point.
    pub fn new() -> Self {
        Self {
            base: Instant::now(),
            advanced_ns: Arc::new(AtomicU64::new(0)),
            tick_ns: 0,
        }
    }

    /// A clock that moves forward by `step` after each reading.
    pub fn ticking(step: Duration) -> Self {
        Self {
            tick_ns: u64::try_from(step.as_nanos()).unwrap_or(u64::MAX),
            ..Self::new()
        }
    }

    /// Move every clone of this clock forward.
    pub fn advance(&self, by: Duration) {
        let ns = u64::try_from(by.as_nanos()).unwrap_or(u64::MAX);
        self.advanced_ns.fetch_add(ns, Ordering::AcqRel);
    }

    /// [`Self::advance`] in milliseconds.
    pub fn advance_ms(&self, ms: u64) {
        self.advance(Duration::from_millis(ms));
    }
}

impl Default for ManualClock {
    fn default() -> Self {
        Self::new()
    }
}

impl Clock for ManualClock {
    fn now(&self) -> Instant {
        self.base + Duration::from_nanos(self.advanced_ns.fetch_add(self.tick_ns, Ordering::AcqRel))
    }
}

/// One of the two clocks, for an owner that must not be generic.
#[derive(Clone, Debug, Default)]
pub enum AnyClock {
    #[default]
    System,
    Manual(ManualClock),
}

impl Clock for AnyClock {
    fn now(&self) -> Instant {
        match self {
            Self::System => Instant::now(),
            Self::Manual(clock) => clock.now(),
        }
    }
}

impl From<ManualClock> for AnyClock {
    fn from(clock: ManualClock) -> Self {
        Self::Manual(clock)
    }
}

/// A clock and the reading it had when it was started: a scale of time since then, and still a [`Clock`] itself.
#[derive(Clone, Debug)]
pub struct Stopwatch<C: Clock> {
    clock: C,
    epoch: Instant,
}

impl<C: Clock> Stopwatch<C> {
    /// Start counting now.
    pub fn start(clock: C) -> Self {
        Self {
            epoch: clock.now(),
            clock,
        }
    }

    /// Time since [`Self::start`].
    pub fn elapsed(&self) -> Duration {
        self.clock.since(self.epoch)
    }

    /// Whole milliseconds since [`Self::start`].
    pub fn elapsed_ms(&self) -> u64 {
        u64::try_from(self.elapsed().as_millis()).unwrap_or(u64::MAX)
    }
}

impl<C: Clock> Clock for Stopwatch<C> {
    fn now(&self) -> Instant {
        self.clock.now()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_manual_clock_stands_still_until_advanced() {
        let clock = ManualClock::new();
        let first = clock.now();
        assert_eq!(clock.now(), first);
        clock.advance_ms(1500);
        assert_eq!(clock.now() - first, Duration::from_millis(1500));
        assert_eq!(clock.since(first), Duration::from_millis(1500));
    }

    #[test]
    fn clones_share_one_timeline_and_since_never_underflows() {
        let clock = ManualClock::new();
        let other = clock.clone();
        let start = clock.now();
        other.advance(Duration::from_secs(3));
        assert_eq!(clock.since(start), Duration::from_secs(3));
        assert_eq!(start.checked_duration_since(clock.now()), None);
        assert_eq!(
            clock.since(clock.now() + Duration::from_secs(1)),
            Duration::ZERO
        );
    }

    #[test]
    fn a_ticking_clock_moves_by_its_step_after_every_reading() {
        let clock = ManualClock::ticking(Duration::from_secs(2));
        let first = clock.now();
        assert_eq!(clock.now() - first, Duration::from_secs(2));
        assert_eq!(clock.since(first), Duration::from_secs(4));
        clock.advance_ms(500);
        assert_eq!(clock.now() - first, Duration::from_millis(6500));
    }

    #[test]
    fn the_system_clock_is_monotonic_and_zero_sized() {
        let clock = SystemClock;
        let a = clock.now();
        let b = clock.now();
        assert!(b >= a);
        assert_eq!(std::mem::size_of::<SystemClock>(), 0);
    }

    #[test]
    fn any_clock_follows_the_clock_it_wraps() {
        let manual = ManualClock::new();
        let any = AnyClock::from(manual.clone());
        let start = any.now();
        manual.advance_ms(40);
        assert_eq!(any.since(start), Duration::from_millis(40));
        assert!(AnyClock::default().since(Instant::now()) < Duration::from_secs(1));
    }

    #[test]
    fn a_stopwatch_counts_from_its_start_on_the_clock_it_was_given() {
        let clock = ManualClock::new();
        clock.advance_ms(900);
        let watch = Stopwatch::start(AnyClock::from(clock.clone()));
        assert_eq!(watch.elapsed_ms(), 0);
        clock.advance_ms(1999);
        assert_eq!(
            (watch.elapsed_ms(), watch.elapsed()),
            (1999, Duration::from_millis(1999))
        );
        let mark = watch.now();
        clock.advance_ms(1);
        assert_eq!(
            watch.since(mark),
            Duration::from_millis(1),
            "it is a clock too"
        );
    }

    #[test]
    fn a_reference_to_a_clock_is_a_clock() {
        fn elapsed(clock: impl Clock, start: Instant) -> Duration {
            clock.since(start)
        }
        let manual = ManualClock::new();
        let start = manual.now();
        manual.advance_ms(7);
        assert_eq!(elapsed(&manual, start), Duration::from_millis(7));
    }
}
