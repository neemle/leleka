//! The runtime pressure state machine: from periodic samples of `MemAvailable`, PSI, the cgroup event counters and
//! the swap-out rate to one of three levels, with hysteresis so a reading on a threshold does not flap.
//!
//! * [`Level::Normal`]: caches grow under their budgets.
//! * [`Level::Shed`]: the caches stop admitting and give memory back (prefix cache evicted, conversation checkpoints
//!   dropped); requests are still served.
//! * [`Level::Reject`]: new requests are refused with 503 `memory_pressure` and `Retry-After`; everything sheddable
//!   is shed.
//!
//! Unknown telemetry never reads as "plenty": a missing `MemAvailable` holds the level at `Shed`.

use crate::plan::Policy;
use crate::procfs::{CgroupEvents, Psi};
use serde::Serialize;

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Level {
    Normal = 0,
    Shed = 1,
    Reject = 2,
}

impl Level {
    pub fn from_u8(v: u8) -> Level {
        match v {
            0 => Level::Normal,
            1 => Level::Shed,
            _ => Level::Reject,
        }
    }
    pub fn as_str(self) -> &'static str {
        match self {
            Level::Normal => "normal",
            Level::Shed => "shed",
            Level::Reject => "reject",
        }
    }
}

/// One reading.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Sample {
    /// Milliseconds since an arbitrary epoch (monotonic).
    pub at_ms: u64,
    /// Effective available bytes (`MemAvailable` limited by the cgroup headroom).
    pub available: Option<u64>,
    pub psi: Option<Psi>,
    pub events: Option<CgroupEvents>,
    /// System-wide `pswpout` counter.
    pub pswpout: Option<u64>,
}

/// Why a level was chosen (for the log and the report).
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct Reason(pub String);

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Transition {
    pub from: Level,
    pub to: Level,
    pub reason: Reason,
}

/// What the level was last evaluated from, for the report.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize)]
pub struct Observed {
    pub available: Option<u64>,
    pub psi_some_avg10: Option<f64>,
    pub psi_full_avg10: Option<f64>,
    pub swapout_pages_per_s: Option<u64>,
    pub cgroup_high_delta: u64,
    pub cgroup_max_delta: u64,
    pub cgroup_oom_delta: u64,
}

#[derive(Clone, Debug)]
pub struct Monitor {
    policy: Policy,
    level: Level,
    /// Consecutive samples that would allow a lower level.
    calm: u32,
    prev_events: Option<CgroupEvents>,
    prev_swap: Option<(u64, u64)>,
    pub observed: Observed,
}

/// Calm samples needed to step down one level.
pub const CALM_SAMPLES: u32 = 3;

impl Monitor {
    pub fn new(policy: Policy) -> Self {
        Self {
            policy,
            level: Level::Normal,
            calm: 0,
            prev_events: None,
            prev_swap: None,
            observed: Observed::default(),
        }
    }
    pub fn level(&self) -> Level {
        self.level
    }
    pub fn policy(&self) -> &Policy {
        &self.policy
    }
    pub fn set_policy(&mut self, policy: Policy) {
        self.policy = policy;
    }

    /// Feed one sample. Escalation is immediate; stepping down one level needs [`CALM_SAMPLES`] calm samples.
    pub fn update(&mut self, s: &Sample) -> Option<Transition> {
        let (wanted, why, relaxed) = self.target(s);
        let from = self.level;
        if wanted > from {
            self.level = wanted;
            self.calm = 0;
            return Some(Transition { from, to: wanted, reason: Reason(why) });
        }
        if wanted == from && relaxed >= from {
            self.calm = 0;
            return None;
        }
        // the sample would allow a lower level than the current one (wanted < from), but only count it as calm when
        // the margin-adjusted view also allows it
        if relaxed < from {
            self.calm += 1;
            if self.calm >= CALM_SAMPLES {
                self.calm = 0;
                let to = if from == Level::Reject { Level::Shed.max(relaxed) } else { relaxed };
                self.level = to;
                return Some(Transition { from, to, reason: Reason(format!("recovered: {why}")) });
            }
        } else {
            self.calm = 0;
        }
        None
    }

    /// Retry-After for a refusal at this level, seconds.
    pub fn retry_after_secs(&self) -> u64 {
        match self.level {
            Level::Normal => 0,
            Level::Shed => 5,
            Level::Reject => 15,
        }
    }
}

mod ask;

#[cfg(test)]
mod tests;
