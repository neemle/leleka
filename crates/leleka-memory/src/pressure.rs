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
        Self { policy, level: Level::Normal, calm: 0, prev_events: None, prev_swap: None, observed: Observed::default() }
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
                    raise(Level::Reject, Level::Reject, format!("available {} MiB below the hard floor {} MiB", a >> 20, hard >> 20), &mut level, &mut why, &mut relaxed_level);
                } else if at(soft) {
                    raise(Level::Shed, Level::Shed, format!("available {} MiB below the soft floor {} MiB", a >> 20, soft >> 20), &mut level, &mut why, &mut relaxed_level);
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
                raise(Level::Reject, Level::Reject, format!("PSI full avg10 {:.1}% (limit {:.1}%)", psi.full.avg10, p.psi_full_reject), &mut level, &mut why, &mut relaxed_level);
            } else if psi.some.avg10 >= p.psi_some_shed {
                raise(Level::Shed, Level::Shed, format!("PSI some avg10 {:.1}% (limit {:.1}%)", psi.some.avg10, p.psi_some_shed), &mut level, &mut why, &mut relaxed_level);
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
                raise(Level::Reject, Level::Reject, format!("cgroup oom events +{}", self.observed.cgroup_oom_delta), &mut level, &mut why, &mut relaxed_level);
            } else if self.observed.cgroup_max_delta > 0 || self.observed.cgroup_high_delta > 0 {
                raise(
                    Level::Shed,
                    Level::Shed,
                    format!("cgroup memory.high +{} / memory.max +{} events", self.observed.cgroup_high_delta, self.observed.cgroup_max_delta),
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
                        raise(Level::Shed, Level::Shed, format!("swap-out {rate} pages/s (limit {})", p.swapout_pages_per_s_shed), &mut level, &mut why, &mut relaxed_level);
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
mod tests {
    use super::*;
    use crate::plan::GIB;
    use crate::procfs::PsiLine;

    fn monitor() -> Monitor {
        Monitor::new(Policy::for_host(121 * GIB, false))
    }
    fn avail(m: &mut Monitor, at_ms: u64, bytes: u64) -> Option<Transition> {
        m.update(&Sample { at_ms, available: Some(bytes), ..Sample::default() })
    }

    #[test]
    fn plenty_of_memory_stays_normal() {
        let mut m = monitor();
        for i in 0..10 {
            assert!(avail(&mut m, i * 1000, 20 * GIB).is_none());
        }
        assert_eq!(m.level(), Level::Normal);
    }

    #[test]
    fn dropping_below_the_floors_escalates_at_once() {
        let mut m = monitor();
        let t = avail(&mut m, 0, 3 * GIB).unwrap();
        assert_eq!((t.from, t.to), (Level::Normal, Level::Shed));
        assert!(t.reason.0.contains("soft floor"), "{:?}", t.reason);
        let t = avail(&mut m, 1000, GIB).unwrap();
        assert_eq!((t.from, t.to), (Level::Shed, Level::Reject));
        assert_eq!(m.retry_after_secs(), 15);
    }

    #[test]
    fn stepping_down_needs_calm_samples_and_the_hysteresis_margin() {
        let mut m = monitor();
        avail(&mut m, 0, GIB);
        assert_eq!(m.level(), Level::Reject);
        // just above the hard floor but inside the hysteresis band: stays
        for i in 1..10 {
            assert!(avail(&mut m, i * 1000, 2 * GIB + GIB / 2).is_none(), "inside the band at sample {i}");
        }
        assert_eq!(m.level(), Level::Reject);
        // clearly above hard + margin, below soft: steps down to Shed after 3 calm samples
        assert!(avail(&mut m, 20_000, 3 * GIB + GIB / 2).is_none());
        assert!(avail(&mut m, 21_000, 3 * GIB + GIB / 2).is_none());
        let t = avail(&mut m, 22_000, 3 * GIB + GIB / 2).unwrap();
        assert_eq!((t.from, t.to), (Level::Reject, Level::Shed));
        // and to Normal only well above the soft floor + margin
        for i in 0..2 {
            assert!(avail(&mut m, 30_000 + i * 1000, 6 * GIB).is_none());
        }
        let t = avail(&mut m, 33_000, 6 * GIB).unwrap();
        assert_eq!(t.to, Level::Normal);
    }

    #[test]
    fn one_calm_sample_between_bad_ones_does_not_step_down() {
        let mut m = monitor();
        avail(&mut m, 0, 3 * GIB);
        for i in 0..6u64 {
            let a = if i % 2 == 0 { 20 * GIB } else { 3 * GIB };
            avail(&mut m, 1000 * (i + 1), a);
        }
        assert_eq!(m.level(), Level::Shed);
    }

    #[test]
    fn unknown_available_memory_holds_shed() {
        let mut m = monitor();
        let t = m.update(&Sample::default()).unwrap();
        assert_eq!(t.to, Level::Shed);
        assert!(t.reason.0.contains("unknown"));
        for i in 1..10 {
            assert!(m.update(&Sample { at_ms: i * 1000, ..Sample::default() }).is_none());
        }
        assert_eq!(m.level(), Level::Shed);
    }

    #[test]
    fn psi_stalls_shed_and_reject_independent_of_available_memory() {
        let mut m = monitor();
        let psi = |some: f64, full: f64| Some(Psi { some: PsiLine { avg10: some, ..Default::default() }, full: PsiLine { avg10: full, ..Default::default() } });
        // above the PSI guard (3 x the soft floor) stalls are not about us: a page-cache reader on a host with 30 GiB free changes nothing
        assert!(m.update(&Sample { at_ms: 0, available: Some(30 * GIB), psi: psi(60.0, 20.0), ..Sample::default() }).is_none());
        assert_eq!(m.level(), Level::Normal);
        // below it they count, independently of the floors
        let t = m.update(&Sample { at_ms: 1000, available: Some(10 * GIB), psi: psi(30.0, 0.0), ..Sample::default() }).unwrap();
        assert_eq!(t.to, Level::Shed);
        assert!(t.reason.0.contains("PSI some"));
        let t = m.update(&Sample { at_ms: 2000, available: Some(10 * GIB), psi: psi(40.0, 9.0), ..Sample::default() }).unwrap();
        assert_eq!(t.to, Level::Reject);
        // a quiet PSI recovers after the calm samples
        for i in 0..3 {
            m.update(&Sample { at_ms: 3000 + i * 1000, available: Some(10 * GIB), psi: psi(0.0, 0.0), ..Sample::default() });
        }
        assert_eq!(m.level(), Level::Shed);
    }

    #[test]
    fn cgroup_oom_and_high_events_escalate_by_their_delta() {
        let mut m = monitor();
        let ev = |high, max, oom, kill| Some(CgroupEvents { low: 0, high, max, oom, oom_kill: kill });
        assert!(m.update(&Sample { at_ms: 0, available: Some(30 * GIB), events: ev(5, 5, 0, 0), ..Sample::default() }).is_none(), "the first reading is the baseline");
        assert!(m.update(&Sample { at_ms: 1000, available: Some(30 * GIB), events: ev(5, 5, 0, 0), ..Sample::default() }).is_none());
        let t = m.update(&Sample { at_ms: 2000, available: Some(30 * GIB), events: ev(6, 5, 0, 0), ..Sample::default() }).unwrap();
        assert_eq!(t.to, Level::Shed);
        let t = m.update(&Sample { at_ms: 3000, available: Some(30 * GIB), events: ev(6, 5, 1, 0), ..Sample::default() }).unwrap();
        assert_eq!(t.to, Level::Reject);
        assert_eq!(m.observed.cgroup_oom_delta, 1);
    }

    #[test]
    fn a_swap_out_storm_sheds() {
        let mut m = monitor();
        m.update(&Sample { at_ms: 0, available: Some(30 * GIB), pswpout: Some(1000), ..Sample::default() });
        let t = m.update(&Sample { at_ms: 1000, available: Some(30 * GIB), pswpout: Some(1000 + 100_000), ..Sample::default() }).unwrap();
        assert_eq!(t.to, Level::Shed);
        assert_eq!(m.observed.swapout_pages_per_s, Some(100_000));
    }
}
