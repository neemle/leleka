//! Whether a CPU expert group runs the page-touch pass over its mapped experts before the compute
//! (`PrefetchVirtualMemory` on the three matrices of each expert, then a touching phase on every worker), or leaves
//! the page-ins to the compute itself.
//!
//! Measured on the 3080 laptop (docs/laptop-vs-vanilla.md sections 7 and 8): with a warm page cache the pass is pure
//! overhead (decode at 233k tokens: 8.70 -> 10.58 tok/s without it); with a cold one the pass's parallel page-ins win
//! (the first decode of a fresh engine: 6.85 tok/s with it, 5.22 without). So the choice is made by measurement: the
//! cost per expert of each mode is tracked as a moving average, the faster mode is used, and the other one is tried
//! on every [`PROBE_EVERY`]th group so a change of the cache's state is noticed. The bytes read and the arithmetic
//! are the same in both modes. Pure and model-free: the pool feeds it times, it answers a bool.

/// Moving-average weight of a new sample once the first samples are in.
const ALPHA: f64 = 0.05;
/// Samples of each mode before the two averages are compared (the pass first, as a cold start is the case it wins).
pub(super) const WARM: u32 = 16;
/// One group in this many uses the mode that is not preferred.
pub(super) const PROBE_EVERY: u64 = 16;
/// The other mode takes over when its average is this much lower (3 %: near-ties keep the current mode).
const MARGIN: f64 = 0.97;

/// `LELEKA_CPU_PREFETCH`: `on` / `off` are hard overrides, anything else (or unset on Windows) is adaptive; elsewhere
/// unset means on.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Mode {
    On,
    Off,
    Adaptive,
}
impl Mode {
    pub(super) fn from_value(value: Option<&str>, windows: bool) -> Self {
        match value {
            Some("on") => Mode::On,
            Some("off") => Mode::Off,
            _ if windows => Mode::Adaptive,
            _ => Mode::On,
        }
    }
}

const PASS: usize = 0;
const SKIP: usize = 1;

#[derive(Debug)]
pub(super) struct PrefetchPolicy {
    mode: Mode,
    /// Average cost per expert (ms) of the groups that ran the pass / skipped it, and how many samples each holds.
    cost: [f64; 2],
    samples: [u32; 2],
    preferred: usize,
    groups: u64,
}

impl PrefetchPolicy {
    pub(super) fn new(mode: Mode) -> Self {
        Self { mode, cost: [0.0; 2], samples: [0; 2], preferred: PASS, groups: 0 }
    }

    /// Run the pass for the next group? `forced_skip`: a bring-up file asks for the pass to be skipped (A/B inside
    /// one engine).
    pub(super) fn decide(&mut self, forced_skip: bool) -> bool {
        if forced_skip {
            return false;
        }
        match self.mode {
            Mode::On => return true,
            Mode::Off => return false,
            Mode::Adaptive => {}
        }
        self.groups += 1;
        if self.samples[PASS] < WARM {
            return true;
        }
        if self.samples[SKIP] < WARM {
            return false;
        }
        let other = 1 - self.preferred;
        let use_mode = if self.groups.is_multiple_of(PROBE_EVERY) { other } else { self.preferred };
        use_mode == PASS
    }

    /// The group that just ran took `ms_per_expert` (open + compute, over the experts the CPU served) in the mode
    /// `used_pass`.
    pub(super) fn record(&mut self, used_pass: bool, ms_per_expert: f64) {
        if self.mode != Mode::Adaptive || !ms_per_expert.is_finite() || ms_per_expert <= 0.0 {
            return;
        }
        let at = if used_pass { PASS } else { SKIP };
        self.samples[at] = self.samples[at].saturating_add(1);
        let weight = (1.0 / f64::from(self.samples[at])).max(ALPHA);
        self.cost[at] += weight * (ms_per_expert - self.cost[at]);
        if self.samples[PASS] >= WARM && self.samples[SKIP] >= WARM {
            let other = 1 - self.preferred;
            if self.cost[other] < self.cost[self.preferred] * MARGIN {
                self.preferred = other;
            }
        }
    }

    /// One line about the choice, on every 64th group of an adaptive policy (for the engine log), else `None`.
    pub(super) fn status_line(&self) -> Option<String> {
        if self.mode != Mode::Adaptive || self.groups == 0 || !self.groups.is_multiple_of(64) {
            return None;
        }
        Some(format!(
            "leleka-serve cpu expert pool: page-touch pass {} (groups {}; ms per expert: pass {:.3} over {} groups, \
             skip {:.3} over {})",
            if self.preferred == PASS { "preferred" } else { "skipped" },
            self.groups,
            self.cost[PASS],
            self.samples[PASS],
            self.cost[SKIP],
            self.samples[SKIP]
        ))
    }

    #[cfg(test)]
    fn preferred_is_pass(&self) -> bool {
        self.preferred == PASS
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Drive `groups` groups where the pass costs `pass` and a skip costs `skip` ms per expert; returns how many ran
    /// the pass.
    fn drive(policy: &mut PrefetchPolicy, groups: u64, pass: f64, skip: f64) -> u64 {
        let mut ran = 0;
        for _ in 0..groups {
            let used = policy.decide(false);
            ran += u64::from(used);
            policy.record(used, if used { pass } else { skip });
        }
        ran
    }

    #[test]
    fn the_environment_value_is_a_hard_override_and_unset_depends_on_the_platform() {
        assert_eq!(Mode::from_value(Some("on"), true), Mode::On);
        assert_eq!(Mode::from_value(Some("off"), false), Mode::Off);
        assert_eq!(Mode::from_value(None, true), Mode::Adaptive);
        assert_eq!(Mode::from_value(None, false), Mode::On, "Linux keeps the pass");
        assert_eq!(Mode::from_value(Some("auto"), true), Mode::Adaptive);
    }

    #[test]
    fn forced_modes_never_change_and_never_measure() {
        let mut on = PrefetchPolicy::new(Mode::On);
        let mut off = PrefetchPolicy::new(Mode::Off);
        for _ in 0..100 {
            assert!(on.decide(false));
            assert!(!off.decide(false));
            on.record(true, 5.0);
            off.record(false, 0.1);
        }
        assert_eq!(on.samples, [0, 0]);
        assert!(!on.decide(true), "the bring-up file skips the pass even under `on`");
    }

    #[test]
    fn a_cold_start_runs_the_pass_first_and_then_tries_the_skip() {
        let mut p = PrefetchPolicy::new(Mode::Adaptive);
        for _ in 0..WARM {
            assert!(p.decide(false), "the pass first");
            p.record(true, 1.0);
        }
        for _ in 0..WARM {
            assert!(!p.decide(false), "then the skip, so both are measured");
            p.record(false, 1.0);
        }
    }

    #[test]
    fn the_cheaper_mode_wins_and_the_other_is_probed_one_group_in_sixteen() {
        // warm cache: skipping costs half
        let mut p = PrefetchPolicy::new(Mode::Adaptive);
        drive(&mut p, 400, 1.0, 0.5);
        assert!(!p.preferred_is_pass());
        let ran = drive(&mut p, 1600, 1.0, 0.5);
        assert!((95..=105).contains(&ran), "about 1600 / 16 probes ran the pass, got {ran}");
        // cold cache: the pass is cheaper
        let mut q = PrefetchPolicy::new(Mode::Adaptive);
        drive(&mut q, 400, 0.5, 1.0);
        assert!(q.preferred_is_pass());
        let ran = drive(&mut q, 1600, 0.5, 1.0);
        assert!((1495..=1505).contains(&ran), "all but about 100 probes ran the pass, got {ran}");
    }

    #[test]
    fn it_follows_the_cache_from_cold_to_warm_and_back() {
        let mut p = PrefetchPolicy::new(Mode::Adaptive);
        drive(&mut p, 600, 0.5, 1.0); // cold: the pass wins
        assert!(p.preferred_is_pass());
        drive(&mut p, 3000, 1.0, 0.5); // the cache warmed: the probes find the skip cheaper
        assert!(!p.preferred_is_pass());
        drive(&mut p, 3000, 0.5, 1.0); // pressure took the pages away again
        assert!(p.preferred_is_pass());
    }

    #[test]
    fn near_ties_keep_the_current_mode() {
        let mut p = PrefetchPolicy::new(Mode::Adaptive);
        drive(&mut p, 400, 1.0, 1.0);
        let before = p.preferred_is_pass();
        for _ in 0..50 {
            drive(&mut p, 160, 1.0, 0.98); // 2 % cheaper is inside the margin
            assert_eq!(p.preferred_is_pass(), before);
        }
    }

    #[test]
    fn the_status_line_appears_every_64_groups_of_an_adaptive_policy_only() {
        let mut p = PrefetchPolicy::new(Mode::Adaptive);
        let mut lines = 0;
        for _ in 0..640 {
            let used = p.decide(false);
            p.record(used, if used { 1.0 } else { 0.5 });
            lines += usize::from(p.status_line().is_some());
        }
        assert_eq!(lines, 10);
        let mut fixed = PrefetchPolicy::new(Mode::Off);
        for _ in 0..128 {
            fixed.decide(false);
            assert!(fixed.status_line().is_none());
        }
    }

    #[test]
    fn nonsense_samples_are_ignored() {
        let mut p = PrefetchPolicy::new(Mode::Adaptive);
        p.record(true, f64::NAN);
        p.record(true, -1.0);
        p.record(false, 0.0);
        assert_eq!(p.samples, [0, 0]);
    }
}
