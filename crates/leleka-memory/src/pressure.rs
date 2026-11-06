//! The runtime pressure state machine: from periodic samples of `MemAvailable`, PSI, the cgroup event counters and
//! the swap-out rate to one of three levels, with hysteresis so a reading on a threshold does not flap.
//!
//! * [`Level::Normal`]: caches grow under their budgets.
//! * [`Level::Shed`]: the caches stop admitting and give memory back (prefix cache evicted, conversation checkpoints
//!   dropped); requests are still served.
//! * [`Level::Reject`]: new requests are refused with 503 `memory_pressure` and `Retry-After`; everything sheddable is shed.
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

    /// The level the sample asks for, with the margin added to every threshold when `relaxed` (stepping down).
    fn target(&mut self, s: &Sample) -> (Level, String, Level) {
        let p = &self.policy;
        let mut level = Level::Normal;
        let mut why = String::from("within budget");
        // the level the sample asks for if the hysteresis margin is applied (to decide a step down)
        let mut relaxed_level = Level::Normal;
        let raise = |l: Level, relaxed: Level, reason: String, level: &mut Level, why: &mut String, rl: &mut Level| {
            if l > *level {
                *level = l;
                *why = reason;
            }
            if relaxed > *rl {
                *rl = relaxed;
            }
        };
        match s.available {
            None => raise(
                Level::Shed,
                Level::Shed,
                "available memory unknown (fail closed)".into(),
                &mut level,
                &mut why,
                &mut relaxed_level,
            ),
            Some(a) => {
                let (hard, soft, h) = (p.hard_floor, p.soft_floor, p.hysteresis);
                let at = |floor: u64| a < floor;
                let at_relaxed = |floor: u64| a < floor.saturating_add(h);
                if at(hard) {
                    raise(
                        Level::Reject,
                        Level::Reject,
                        format!("available {} MiB below the hard floor {} MiB", a >> 20, hard >> 20),
                        &mut level,
                        &mut why,
                        &mut relaxed_level,
                    );
                } else if at(soft) {
                    raise(
                        Level::Shed,
                        Level::Shed,
                        format!("available {} MiB below the soft floor {} MiB", a >> 20, soft >> 20),
                        &mut level,
                        &mut why,
                        &mut relaxed_level,
                    );
                }
                // what the relaxed (stepping-down) view still holds
                let r = if at_relaxed(hard) {
                    Level::Reject
                } else if at_relaxed(soft) {
                    Level::Shed
                } else {
                    Level::Normal
                };
                if r > relaxed_level {
                    relaxed_level = r;
                }
            }
        }
        // stalls count only while memory is not plentiful (see `Policy::psi_guard_available`); unknown available memory counts
        let psi_counts = s.available.is_none_or(|a| a < p.psi_guard_available);
        if let Some(psi) = s.psi.filter(|_| psi_counts) {
            self.observed.psi_some_avg10 = Some(psi.some.avg10);
            self.observed.psi_full_avg10 = Some(psi.full.avg10);
            if psi.full.avg10 >= p.psi_full_reject {
                raise(
                    Level::Reject,
                    Level::Reject,
                    format!("PSI full avg10 {:.1}% (limit {:.1}%)", psi.full.avg10, p.psi_full_reject),
                    &mut level,
                    &mut why,
                    &mut relaxed_level,
                );
            } else if psi.some.avg10 >= p.psi_some_shed {
                raise(
                    Level::Shed,
                    Level::Shed,
                    format!("PSI some avg10 {:.1}% (limit {:.1}%)", psi.some.avg10, p.psi_some_shed),
                    &mut level,
                    &mut why,
                    &mut relaxed_level,
                );
            }
            // PSI avg10 decays smoothly; stepping down needs it clearly below the limit
            if psi.full.avg10 >= p.psi_full_reject / 2.0 {
                relaxed_level = relaxed_level.max(Level::Shed);
            }
            if psi.some.avg10 >= p.psi_some_shed / 2.0 {
                relaxed_level = relaxed_level.max(Level::Shed);
            }
        } else {
            self.observed.psi_some_avg10 = s.psi.map(|p| p.some.avg10);
            self.observed.psi_full_avg10 = s.psi.map(|p| p.full.avg10);
        }
        if let (Some(now), Some(before)) = (s.events, self.prev_events) {
            let d = |a: u64, b: u64| a.saturating_sub(b);
            self.observed.cgroup_high_delta = d(now.high, before.high);
            self.observed.cgroup_max_delta = d(now.max, before.max);
            self.observed.cgroup_oom_delta = d(now.oom, before.oom).max(d(now.oom_kill, before.oom_kill));
            if self.observed.cgroup_oom_delta > 0 {
                raise(
                    Level::Reject,
                    Level::Reject,
                    format!("cgroup oom events +{}", self.observed.cgroup_oom_delta),
                    &mut level,
                    &mut why,
                    &mut relaxed_level,
                );
            } else if self.observed.cgroup_max_delta > 0 || self.observed.cgroup_high_delta > 0 {
                raise(
                    Level::Shed,
                    Level::Shed,
                    format!(
                        "cgroup memory.high +{} / memory.max +{} events",
                        self.observed.cgroup_high_delta, self.observed.cgroup_max_delta
                    ),
                    &mut level,
                    &mut why,
                    &mut relaxed_level,
                );
            }
        }
        if s.events.is_some() {
            self.prev_events = s.events;
        }
        if let Some(out) = s.pswpout {
            if let Some((t0, o0)) = self.prev_swap {
                let dt = s.at_ms.saturating_sub(t0);
                if dt >= 500 {
                    let rate = out.saturating_sub(o0) * 1000 / dt;
                    self.observed.swapout_pages_per_s = Some(rate);
                    if rate >= p.swapout_pages_per_s_shed {
                        raise(
                            Level::Shed,
                            Level::Shed,
                            format!("swap-out {rate} pages/s (limit {})", p.swapout_pages_per_s_shed),
                            &mut level,
                            &mut why,
                            &mut relaxed_level,
                        );
                    }
                    if rate >= p.swapout_pages_per_s_shed / 2 {
                        relaxed_level = relaxed_level.max(Level::Shed);
                    }
                    self.prev_swap = Some((s.at_ms, out));
                }
            } else {
                self.prev_swap = Some((s.at_ms, out));
            }
        }
        self.observed.available = s.available;
        (level, why, relaxed_level)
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

#[cfg(test)]
mod tests;
