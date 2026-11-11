//! The hang detector: judges the engine from what the API says about itself, and says what to restart.
//!
//! A crashed engine is seen by the supervisor at once (its process ends). A *hung* engine is a live process that serves
//! nothing: a GPU kernel that never returns, a deadlock in the host loop, a stuck driver call. The detector looks at
//! `GET /metrics` of the API, which holds the control plane's own view and does not depend on the engine answering:
//!
//! * **API unreachable** for `fail`: the API process is wedged (not the engine); restart the API.
//! * **worker not ready** for `fail`: the API lost the engine (its stream broke, or the engine stopped answering its
//!   health check) and did not get it back; restart the engine. A request that stalls reaches this state by itself: the
//!   API cancels a generation with no event for `stall_timeout_s` (`strata.json`, set by `leleka up`), and an engine
//!   that does not answer the cancellation is declared lost.
//! * **a request active for longer than `max_request`**: the API's own deadline (`generation_timeout_s`) should have
//!   ended it; if it is still active, nothing is moving; restart the engine.
//!
//! The engine's telemetry is deliberately not used: the API copies it only when it is idle, so mid-request it is stale.
//! The judgement is a pure function of the samples and the clock passed in, so it is tested without a process.
use serde_json::Value;
use std::time::{Duration, Instant};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Limits {
    /// How long the API may be unreachable, or its worker not ready, before something is restarted.
    pub fail: Duration,
    /// Longest a single request may stay active.
    pub max_request: Duration,
}

impl Default for Limits {
    fn default() -> Self {
        Limits {
            fail: Duration::from_secs(120),
            max_request: Duration::from_secs(3900),
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub enum Sample {
    /// No answer, a transport error, a non-200 status or an unparsable body.
    Unreachable(String),
    Metrics {
        /// The worker's state is `ready`.
        worker_ready: bool,
        /// Seconds the active request has been running, `None` when idle.
        active_s: Option<f64>,
    },
}

/// Read a `GET /metrics` body (the JSON form).
pub fn parse_metrics(body: &str) -> Sample {
    let Ok(value) = serde_json::from_str::<Value>(body) else {
        return Sample::Unreachable("the metrics body is not JSON".into());
    };
    let Some(worker) = value.get("worker").and_then(Value::as_str) else {
        return Sample::Unreachable("the metrics body has no worker state".into());
    };
    let active = value
        .get("active")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let elapsed = value
        .get("active_elapsed_ms")
        .and_then(Value::as_f64)
        .map(|ms| ms / 1000.0);
    Sample::Metrics {
        worker_ready: worker == "ready",
        active_s: if active { elapsed } else { None },
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Verdict {
    Healthy,
    /// Something is off, not yet long enough to act on.
    Suspect(String),
    /// Restart the engine; the text is the reason for the log.
    RestartEngine(String),
    /// Restart the API process.
    RestartApi(String),
}

#[derive(Debug)]
pub struct Watchdog {
    limits: Limits,
    unreachable_since: Option<Instant>,
    not_ready_since: Option<Instant>,
}

impl Watchdog {
    pub fn new(limits: Limits) -> Self {
        Watchdog {
            limits,
            unreachable_since: None,
            not_ready_since: None,
        }
    }

    /// Forget everything (something was just restarted, or a reconfigure is in progress).
    pub fn reset(&mut self) {
        self.unreachable_since = None;
        self.not_ready_since = None;
    }

    pub fn observe(&mut self, now: Instant, sample: &Sample) -> Verdict {
        match sample {
            Sample::Unreachable(why) => self.observe_unreachable(now, why),
            Sample::Metrics {
                worker_ready,
                active_s,
            } => self.observe_metrics(now, *worker_ready, *active_s),
        }
    }

    fn observe_unreachable(&mut self, now: Instant, why: &str) -> Verdict {
        self.not_ready_since = None;
        let since = *self.unreachable_since.get_or_insert(now);
        let down = now.saturating_duration_since(since);
        let why = format!("the API does not answer: {why}");
        if down >= self.limits.fail {
            Verdict::RestartApi(format!("{why} (for {} s)", down.as_secs()))
        } else {
            Verdict::Suspect(why)
        }
    }

    fn observe_metrics(
        &mut self,
        now: Instant,
        worker_ready: bool,
        active_s: Option<f64>,
    ) -> Verdict {
        self.unreachable_since = None;
        if !worker_ready {
            let since = *self.not_ready_since.get_or_insert(now);
            let down = now.saturating_duration_since(since);
            let why = "the API has lost the engine (worker not ready)".to_owned();
            return if down >= self.limits.fail {
                Verdict::RestartEngine(format!("{why} for {} s", down.as_secs()))
            } else {
                Verdict::Suspect(why)
            };
        }
        self.not_ready_since = None;
        match active_s {
            Some(seconds) if seconds >= self.limits.max_request.as_secs_f64() => {
                Verdict::RestartEngine(self.stall_reason(seconds))
            }
            _ => Verdict::Healthy,
        }
    }

    fn stall_reason(&self, seconds: f64) -> String {
        format!(
            concat!(
                "a request has been active for {seconds:.0} s, beyond the longest allowed ({} s): ",
                "the engine makes no progress"
            ),
            self.limits.max_request.as_secs(),
            seconds = seconds
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn at(base: Instant, s: u64) -> Instant {
        base + Duration::from_secs(s)
    }

    fn metrics(ready: bool, active: Option<f64>) -> Sample {
        Sample::Metrics {
            worker_ready: ready,
            active_s: active,
        }
    }

    #[test]
    fn the_metrics_document_is_read_as_the_api_writes_it() {
        let idle = r#"{"worker":"ready","up":true,"active":false,"active_elapsed_ms":null}"#;
        assert_eq!(parse_metrics(idle), metrics(true, None));
        let busy = r#"{"worker":"ready","active":true,"active_elapsed_ms":61500}"#;
        assert_eq!(parse_metrics(busy), metrics(true, Some(61.5)));
        let lost = r#"{"worker":"failed","active":false,"active_elapsed_ms":null}"#;
        assert_eq!(parse_metrics(lost), metrics(false, None));
        assert!(matches!(parse_metrics("<html>"), Sample::Unreachable(_)));
        assert!(matches!(parse_metrics("{}"), Sample::Unreachable(_)));
    }

    #[test]
    fn a_long_request_is_fine_until_the_limit_and_an_idle_engine_is_always_fine() {
        let (base, mut dog) = (Instant::now(), Watchdog::new(Limits::default()));
        assert_eq!(
            dog.observe(at(base, 0), &metrics(true, Some(250.0))),
            Verdict::Healthy
        );
        assert_eq!(
            dog.observe(at(base, 10), &metrics(true, Some(3899.0))),
            Verdict::Healthy
        );
        let Verdict::RestartEngine(why) = dog.observe(at(base, 20), &metrics(true, Some(3901.0)))
        else {
            panic!()
        };
        assert!(why.contains("3901") && why.contains("3900"), "{why}");
        for s in 0..100u64 {
            assert_eq!(
                dog.observe(at(base, 100 + s * 100), &metrics(true, None)),
                Verdict::Healthy
            );
        }
    }

    #[test]
    fn a_lost_engine_is_tolerated_briefly_and_recovery_resets_the_clock() {
        let (base, mut dog) = (Instant::now(), Watchdog::new(Limits::default()));
        assert!(matches!(
            dog.observe(at(base, 0), &metrics(false, None)),
            Verdict::Suspect(_)
        ));
        assert!(matches!(
            dog.observe(at(base, 100), &metrics(false, None)),
            Verdict::Suspect(_)
        ));
        assert_eq!(
            dog.observe(at(base, 110), &metrics(true, None)),
            Verdict::Healthy
        );
        check_the_clock_restarts_after_recovery(base, &mut dog);
    }

    fn check_the_clock_restarts_after_recovery(base: Instant, dog: &mut Watchdog) {
        // After recovery the 120 s count starts again.
        assert!(matches!(
            dog.observe(at(base, 120), &metrics(false, None)),
            Verdict::Suspect(_)
        ));
        assert!(matches!(
            dog.observe(at(base, 230), &metrics(false, None)),
            Verdict::Suspect(_)
        ));
        let Verdict::RestartEngine(why) = dog.observe(at(base, 241), &metrics(false, None)) else {
            panic!()
        };
        assert!(
            why.contains("lost the engine") && why.contains("121"),
            "{why}"
        );
        dog.reset();
        assert!(matches!(
            dog.observe(at(base, 242), &metrics(false, None)),
            Verdict::Suspect(_)
        ));
    }

    #[test]
    fn an_unanswering_api_is_an_api_restart_not_an_engine_restart() {
        let (base, mut dog) = (Instant::now(), Watchdog::new(Limits::default()));
        assert!(matches!(
            dog.observe(at(base, 0), &Sample::Unreachable("timeout".into())),
            Verdict::Suspect(_)
        ));
        let Verdict::RestartApi(why) =
            dog.observe(at(base, 125), &Sample::Unreachable("timeout".into()))
        else {
            panic!()
        };
        assert!(why.contains("timeout"), "{why}");
        // A flapping API (answers now and then) never accumulates.
        let mut dog = Watchdog::new(Limits::default());
        for step in 0..20u64 {
            dog.observe(at(base, step * 100), &Sample::Unreachable("x".into()));
            assert_eq!(
                dog.observe(at(base, step * 100 + 50), &metrics(true, None)),
                Verdict::Healthy
            );
        }
    }
}
