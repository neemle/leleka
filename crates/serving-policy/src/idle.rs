//! Idle unload (`Service.unload` / `start_idle_unload` of `serve/server.py`): give the GPU back
//! after a period without requests so other programs can use it; the next request loads the model
//! again. Pure decision logic with injected time; the supervisor in `control-plane` performs the
//! actual stop.

/// `--idle-unload SECONDS` polling interval: `max(1, min(30, idle / 4))` seconds.
pub fn poll_interval_s(idle_s: f64) -> f64 {
    (idle_s / 4.0).clamp(0.0, 30.0).max(1.0)
}

/// The outcome strings `/unload` answers with.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Outcome {
    Unloaded,
    NotLoaded,
    Busy,
    Unsupported,
}

impl Outcome {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Unloaded => "unloaded",
            Self::NotLoaded => "not loaded",
            Self::Busy => "busy",
            Self::Unsupported => "unsupported",
        }
    }
}

/// What the supervisor knows when asked to unload.
#[derive(Clone, Copy, Debug)]
pub struct Situation {
    /// The engine can be unloaded at all (`hasattr(engine, "unload")`).
    pub supported: bool,
    /// The engine process is running.
    pub loaded: bool,
    /// A request is running or waiting.
    pub busy: bool,
    /// Seconds since a request last started or finished (or since start).
    pub idle_s: f64,
}

/// `Service.unload(idle_for)`: `idle_for = None` is the explicit `/unload`, `Some(n)` the idle
/// thread (only if no request ran within the last `n` seconds).
pub fn decide(situation: Situation, idle_for: Option<f64>) -> Outcome {
    if !situation.supported {
        return Outcome::Unsupported;
    }
    if !situation.loaded {
        return Outcome::NotLoaded;
    }
    if situation.busy {
        return Outcome::Busy;
    }
    if idle_for.is_some_and(|limit| situation.idle_s < limit) {
        return Outcome::Busy;
    }
    Outcome::Unloaded
}

#[cfg(test)]
mod tests {
    use super::*;

    fn situation(loaded: bool, busy: bool, idle_s: f64) -> Situation {
        Situation {
            supported: true,
            loaded,
            busy,
            idle_s,
        }
    }

    #[test]
    fn poll_interval_follows_the_originals_formula() {
        assert_eq!(poll_interval_s(1.0), 1.0);
        assert_eq!(poll_interval_s(8.0), 2.0);
        assert_eq!(poll_interval_s(60.0), 15.0);
        assert_eq!(poll_interval_s(600.0), 30.0);
        assert_eq!(poll_interval_s(0.5), 1.0);
    }

    #[test]
    fn explicit_unload_ignores_idle_time_but_not_a_running_request() {
        assert_eq!(decide(situation(true, false, 0.0), None), Outcome::Unloaded);
        assert_eq!(decide(situation(true, true, 99.0), None), Outcome::Busy);
        assert_eq!(
            decide(situation(false, false, 99.0), None),
            Outcome::NotLoaded
        );
        assert_eq!(
            decide(
                Situation {
                    supported: false,
                    ..situation(true, false, 0.0)
                },
                None
            ),
            Outcome::Unsupported
        );
    }

    #[test]
    fn the_idle_thread_waits_for_the_full_idle_period() {
        assert_eq!(
            decide(situation(true, false, 59.9), Some(60.0)),
            Outcome::Busy
        );
        assert_eq!(
            decide(situation(true, false, 60.0), Some(60.0)),
            Outcome::Unloaded
        );
        assert_eq!(
            decide(situation(false, false, 1e9), Some(60.0)),
            Outcome::NotLoaded
        );
        assert_eq!(Outcome::NotLoaded.as_str(), "not loaded");
    }
}
