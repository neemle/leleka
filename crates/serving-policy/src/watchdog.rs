//! The stall watchdog (issue #29 of the Original): `include/strata/core/progress.hpp` and the
//! watchdog thread in `src/program/generate.cpp` (`--serve`).
//!
//! The engine's host loop and the GPU wait on each other through flags; a protocol bug there does
//! not crash, it spins. A request whose heartbeat stops for `STRATA_WATCHDOG_S` seconds (default 60,
//! `0` = off) ends the engine with the stage it was stuck in, so the server starts it again instead
//! of hanging. Tokens, prompt chunks and verify windows *beat*; `ticks` (layers served) tells a slow
//! step from a stopped one in the report.
//!
//! [`StallWatchdog`] is the thread's decision logic with injected time: poll it once a second with
//! a snapshot of the progress counters. [`Stage`] formats the stage text of the report.

/// `STRATA_WATCHDOG_S` default: one step (a prompt layer, a verify window) takes seconds.
pub const DEFAULT_LIMIT_S: i64 = 60;

/// C `atoi`: optional whitespace and sign, then digits; anything else is `0`.
pub fn atoi(text: &str) -> i64 {
    let trimmed = text.trim_start();
    let (negative, digits) = match trimmed.as_bytes().first() {
        Some(b'-') => (true, &trimmed[1..]),
        Some(b'+') => (false, &trimmed[1..]),
        _ => (false, trimmed),
    };
    let mut value: i64 = 0;
    for byte in digits.bytes() {
        if !byte.is_ascii_digit() {
            break;
        }
        value = value
            .saturating_mul(10)
            .saturating_add(i64::from(byte - b'0'));
    }
    if negative { -value } else { value }
}

/// The limit in seconds from the environment variable's value (`None` = unset); `<= 0` disables.
pub fn limit_from_env(value: Option<&str>) -> i64 {
    value.map_or(DEFAULT_LIMIT_S, atoi)
}

/// The counters the engine publishes (`core::Progress`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Counters {
    /// Heartbeats: tokens, prompt chunks, verify windows.
    pub beats: u64,
    /// A request is running.
    pub busy: bool,
    /// Layers served.
    pub ticks: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Verdict {
    Healthy,
    /// No heartbeat for the limit during a request: stop the engine. `layers_since` is the number
    /// of layers served since the last beat (0 = stopped, more = slow).
    Stalled {
        quiet_ms: u64,
        layers_since: u64,
    },
}

#[derive(Clone, Debug)]
pub struct StallWatchdog {
    limit_ms: Option<u64>,
    last_beats: u64,
    ticks_at: u64,
    since_ms: u64,
}

impl StallWatchdog {
    /// `limit_s <= 0` builds a watchdog that never fires (the Original starts no thread then).
    pub fn new(limit_s: i64, now_ms: u64, counters: Counters) -> Self {
        Self {
            limit_ms: u64::try_from(limit_s)
                .ok()
                .filter(|s| *s > 0)
                .map(|s| s.saturating_mul(1000)),
            last_beats: counters.beats,
            ticks_at: counters.ticks,
            since_ms: now_ms,
        }
    }

    pub fn enabled(&self) -> bool {
        self.limit_ms.is_some()
    }

    /// One poll (the Original sleeps one second between polls).
    pub fn poll(&mut self, now_ms: u64, counters: Counters) -> Verdict {
        let Some(limit) = self.limit_ms else {
            return Verdict::Healthy;
        };
        if !counters.busy || counters.beats != self.last_beats {
            self.last_beats = counters.beats;
            self.ticks_at = counters.ticks;
            self.since_ms = now_ms;
            return Verdict::Healthy;
        }
        let quiet = now_ms.saturating_sub(self.since_ms);
        if quiet < limit {
            return Verdict::Healthy;
        }
        Verdict::Stalled {
            quiet_ms: quiet,
            layers_since: counters.ticks.wrapping_sub(self.ticks_at),
        }
    }
}

/// `stage_text()`: `"<where> <detail>"`, plus the prompt chunk a batched read is in (#251).
pub fn stage_text(location: &str, detail: i64, chunk: i64) -> String {
    let mut text = format!("{location} {detail}");
    if chunk >= 0 {
        text.push_str(&format!(" of the prompt chunk from token {chunk}"));
    }
    text
}

/// The line the watchdog prints before it stops the engine.
pub fn stall_message(limit_s: i64, stage: &str) -> String {
    format!(
        "strata serve: no progress for {limit_s} s during a request ({stage}) - stopping the engine so the server \
            starts it again (issue #29)"
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn busy(beats: u64, ticks: u64) -> Counters {
        Counters {
            beats,
            busy: true,
            ticks,
        }
    }

    #[test]
    fn atoi_follows_c() {
        for (text, want) in [
            ("60", 60),
            ("  12abc", 12),
            ("-5", -5),
            ("+7", 7),
            ("abc", 0),
            ("", 0),
            ("0", 0),
            ("3.9", 3),
            ("99999999999999999999999", i64::MAX),
        ] {
            assert_eq!(atoi(text), want, "{text:?}");
        }
        assert_eq!(limit_from_env(None), 60);
        assert_eq!(limit_from_env(Some("0")), 0);
        assert_eq!(limit_from_env(Some("x")), 0);
        assert_eq!(limit_from_env(Some("5")), 5);
    }

    #[test]
    fn fires_only_after_the_limit_of_silence_during_a_request() {
        let mut dog = StallWatchdog::new(3, 0, busy(0, 0));
        assert_eq!(dog.poll(1000, busy(0, 0)), Verdict::Healthy);
        assert_eq!(dog.poll(2000, busy(0, 5)), Verdict::Healthy);
        assert_eq!(dog.poll(2999, busy(0, 9)), Verdict::Healthy);
        assert_eq!(
            dog.poll(3000, busy(0, 9)),
            Verdict::Stalled {
                quiet_ms: 3000,
                layers_since: 9
            }
        );
    }

    #[test]
    fn a_beat_restarts_the_clock_and_the_layer_baseline() {
        let mut dog = StallWatchdog::new(2, 0, busy(0, 0));
        assert_eq!(dog.poll(1900, busy(1, 40)), Verdict::Healthy);
        assert_eq!(dog.poll(3800, busy(1, 40)), Verdict::Healthy);
        assert_eq!(
            dog.poll(3900, busy(1, 40)),
            Verdict::Stalled {
                quiet_ms: 2000,
                layers_since: 0
            }
        );
    }

    #[test]
    fn idle_engine_never_stalls_and_resets_the_baseline() {
        let mut dog = StallWatchdog::new(2, 0, Counters::default());
        for second in 1..100 {
            let idle = Counters {
                beats: 0,
                busy: false,
                ticks: second,
            };
            assert_eq!(dog.poll(second * 1000, idle), Verdict::Healthy);
        }
        // The clock restarts at the last idle poll (99 s), not at the request's start: the Original polls once a
        // second, so a request can be flagged up to one poll early.
        assert_eq!(dog.poll(100_000, busy(0, 100)), Verdict::Healthy);
        assert_eq!(dog.poll(100_999, busy(0, 100)), Verdict::Healthy);
        assert!(matches!(
            dog.poll(101_000, busy(0, 100)),
            Verdict::Stalled { .. }
        ));
    }

    #[test]
    fn a_disabled_watchdog_never_fires() {
        for limit in [0, -1] {
            let mut dog = StallWatchdog::new(limit, 0, busy(0, 0));
            assert!(!dog.enabled());
            assert_eq!(dog.poll(10_000_000, busy(0, 0)), Verdict::Healthy);
        }
    }

    #[test]
    fn stage_text_names_the_prompt_chunk() {
        assert_eq!(stage_text("layer", 12, -1), "layer 12");
        assert_eq!(
            stage_text("prefill", 3, 8192),
            "prefill 3 of the prompt chunk from token 8192"
        );
        assert_eq!(
            stall_message(60, "layer 12"),
            "strata serve: no progress for 60 s during a request (layer 12) - stopping the engine so the server starts \
                it again (issue #29)"
        );
    }
}
