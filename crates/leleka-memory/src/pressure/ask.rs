//! The level a sample asks for: one step per signal (available memory, PSI, cgroup events, swap-out rate), each
//! raising the asked level and the level that still holds once the hysteresis margin is added.

use super::{Level, Monitor, Policy, Psi, Sample};

/// The level a sample asks for, why, and the level that still holds with the hysteresis margin added to every
/// threshold (to decide a step down).
struct Ask {
    level: Level,
    why: String,
    relaxed: Level,
}

impl Ask {
    fn new() -> Self {
        Self { level: Level::Normal, why: String::from("within budget"), relaxed: Level::Normal }
    }

    /// A signal asks for `level` (and still holds it relaxed).
    fn raise(&mut self, level: Level, reason: String) {
        if level > self.level {
            self.level = level;
            self.why = reason;
        }
        self.hold(level);
    }

    /// The relaxed view still holds at least `level`.
    fn hold(&mut self, level: Level) {
        self.relaxed = self.relaxed.max(level);
    }
}

/// Available memory against the floors, and against the floors plus the margin.
fn ask_available_known(a: u64, p: &Policy, ask: &mut Ask) {
    let (hard, soft, h) = (p.hard_floor, p.soft_floor, p.hysteresis);
    if a < hard {
        ask.raise(Level::Reject, format!("available {} MiB below the hard floor {} MiB", a >> 20, hard >> 20));
    } else if a < soft {
        ask.raise(Level::Shed, format!("available {} MiB below the soft floor {} MiB", a >> 20, soft >> 20));
    }
    // what the relaxed (stepping-down) view still holds
    let relaxed = if a < hard.saturating_add(h) {
        Level::Reject
    } else if a < soft.saturating_add(h) {
        Level::Shed
    } else {
        Level::Normal
    };
    ask.hold(relaxed);
}

/// Stalls: `full` refuses, `some` sheds; stepping down needs them clearly below the limit.
fn ask_psi_levels(psi: Psi, p: &Policy, ask: &mut Ask) {
    if psi.full.avg10 >= p.psi_full_reject {
        ask.raise(Level::Reject, format!("PSI full avg10 {:.1}% (limit {:.1}%)", psi.full.avg10, p.psi_full_reject));
    } else if psi.some.avg10 >= p.psi_some_shed {
        ask.raise(Level::Shed, format!("PSI some avg10 {:.1}% (limit {:.1}%)", psi.some.avg10, p.psi_some_shed));
    }
    // PSI avg10 decays smoothly; stepping down needs it clearly below the limit
    if psi.full.avg10 >= p.psi_full_reject / 2.0 || psi.some.avg10 >= p.psi_some_shed / 2.0 {
        ask.hold(Level::Shed);
    }
}

impl Monitor {
    /// The level the sample asks for, why, and the level that holds with the margin added to every threshold.
    pub(super) fn target(&mut self, s: &Sample) -> (Level, String, Level) {
        let mut ask = Ask::new();
        match s.available {
            None => ask.raise(Level::Shed, "available memory unknown (fail closed)".into()),
            Some(a) => ask_available_known(a, &self.policy, &mut ask),
        }
        self.ask_psi(s, &mut ask);
        self.ask_cgroup(s, &mut ask);
        self.ask_swapout(s, &mut ask);
        self.observed.available = s.available;
        (ask.level, ask.why, ask.relaxed)
    }

    fn ask_psi(&mut self, s: &Sample, ask: &mut Ask) {
        self.observed.psi_some_avg10 = s.psi.map(|p| p.some.avg10);
        self.observed.psi_full_avg10 = s.psi.map(|p| p.full.avg10);
        // stalls count only while memory is not plentiful (see `Policy::psi_guard_available`); unknown available memory
        // counts
        let psi_counts = s.available.is_none_or(|a| a < self.policy.psi_guard_available);
        if let Some(psi) = s.psi.filter(|_| psi_counts) {
            ask_psi_levels(psi, &self.policy, ask);
        }
    }

    fn ask_cgroup(&mut self, s: &Sample, ask: &mut Ask) {
        if let (Some(now), Some(before)) = (s.events, self.prev_events) {
            let d = |a: u64, b: u64| a.saturating_sub(b);
            let o = &mut self.observed;
            o.cgroup_high_delta = d(now.high, before.high);
            o.cgroup_max_delta = d(now.max, before.max);
            o.cgroup_oom_delta = d(now.oom, before.oom).max(d(now.oom_kill, before.oom_kill));
            if o.cgroup_oom_delta > 0 {
                ask.raise(Level::Reject, format!("cgroup oom events +{}", o.cgroup_oom_delta));
            } else if o.cgroup_max_delta > 0 || o.cgroup_high_delta > 0 {
                let reason =
                    format!("cgroup memory.high +{} / memory.max +{} events", o.cgroup_high_delta, o.cgroup_max_delta);
                ask.raise(Level::Shed, reason);
            }
        }
        if s.events.is_some() {
            self.prev_events = s.events;
        }
    }

    /// The system-wide swap-out rate between two samples at least 500 ms apart.
    fn ask_swapout(&mut self, s: &Sample, ask: &mut Ask) {
        let Some(out) = s.pswpout else { return };
        let Some((t0, o0)) = self.prev_swap else {
            self.prev_swap = Some((s.at_ms, out));
            return;
        };
        let dt = s.at_ms.saturating_sub(t0);
        if dt < 500 {
            return;
        }
        let limit = self.policy.swapout_pages_per_s_shed;
        let rate = out.saturating_sub(o0) * 1000 / dt;
        self.observed.swapout_pages_per_s = Some(rate);
        if rate >= limit {
            ask.raise(Level::Shed, format!("swap-out {rate} pages/s (limit {limit})"));
        }
        if rate >= limit / 2 {
            ask.hold(Level::Shed);
        }
        self.prev_swap = Some((s.at_ms, out));
    }
}
