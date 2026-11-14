//! Wall-clock phases of a model load, printed on stderr as one line each:
//! `leleka-load-time phase=NAME seconds=S total=T`. Always on (a handful of lines per load, no secrets,
//! no paths); `leleka` and the holder jobs read them to find where a cold start goes.
//!
//! `lap` times a phase of the loading thread since the previous lap; `span` times a phase that ran on
//! another thread (the parallel verifications), so overlapping phases can be told apart in the log.
use leleka_obs::time::{Clock as _, SystemClock};
use std::{
    io::Write,
    sync::Mutex,
    time::{Duration, Instant},
};

struct Clock {
    start: Instant,
    last: Instant,
}

static CLOCK: Mutex<Option<Clock>> = Mutex::new(None);

fn emit(phase: &str, seconds: Duration, total: Duration) {
    let _ = writeln!(
        std::io::stderr().lock(),
        "leleka-load-time phase={phase} seconds={:.2} total={:.2}",
        seconds.as_secs_f64(),
        total.as_secs_f64()
    );
}

/// Start the clock of one load.
pub(crate) fn begin() {
    let now = SystemClock.now();
    if let Ok(mut clock) = CLOCK.lock() {
        *clock = Some(Clock { start: now, last: now });
    }
}

/// The phase of the calling thread that ended now, started at the previous lap.
pub(crate) fn lap(phase: &str) {
    let now = SystemClock.now();
    if let Ok(mut guard) = CLOCK.lock()
        && let Some(clock) = guard.as_mut()
    {
        let seconds = now.duration_since(clock.last);
        let total = now.duration_since(clock.start);
        clock.last = now;
        emit(phase, seconds, total);
    }
}

/// A phase that started at `started` (possibly on another thread) and ended now. Does not move the lap mark.
pub(crate) fn span(phase: &str, started: Instant) {
    let now = SystemClock.now();
    if let Ok(guard) = CLOCK.lock()
        && let Some(clock) = guard.as_ref()
    {
        emit(phase, now.duration_since(started), now.duration_since(clock.start));
    }
}
