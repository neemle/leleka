//! The FFN-phase device options of the verify window (docs/experiments/ffn-phase-loss-design.md, section 4):
//! three opt-in switches, all off by default, each resolved from `LELEKA_SM120_<NAME>` in
//! `original_verify_window_sm120.rs` and carried to the recorder in `WindowPolicy::ffn`.
//!
//! * `DOWN_SUB16` (D1): the routed experts' down projection with a group-strided sub8/sub16 kernel
//!   (`original_verify/original_verify_window_down.rs`, planned in `original_verify_window_moe/plan_expert_groups.rs`).
//! * `HITS_IN_COMBINE` (D2): `add_hits` folded into the combine kernel (`original_verify_window_ops/hits_combine.rs`).
//! * `WAIT_M_ROWS` (D3): the wait on flag M folded into the copy of the CPU rows
//!   (`original_verify_window_ops/wait_rows.rs`).
//!
//! With every switch off the recorded graph is the literal one, launch for launch.
use super::sm120::Sm120Switches;

/// Which FFN-phase options a window recording takes.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct FfnSwitches {
    /// D1: the routed experts' down projection as the group-strided sub8/sub16 kernel.
    pub down_sub16: bool,
    /// D2: the CPU hit rows added inside the combine kernel instead of by a separate `add_hits` launch.
    pub hits_in_combine: bool,
    /// D3: the wait on the CPU-rows flag M and the copy of the CPU rows as one launch.
    pub wait_m_rows: bool,
}

impl FfnSwitches {
    /// The literal graph: no option taken.
    pub const NONE: Self = Self { down_sub16: false, hits_in_combine: false, wait_m_rows: false };
    /// Some option is taken.
    pub const fn any(self) -> bool {
        self.down_sub16 || self.hits_in_combine || self.wait_m_rows
    }
    /// The options either side takes (a policy asks for one, the environment for another).
    pub const fn or(self, other: Self) -> Self {
        Self {
            down_sub16: self.down_sub16 || other.down_sub16,
            hits_in_combine: self.hits_in_combine || other.hits_in_combine,
            wait_m_rows: self.wait_m_rows || other.wait_m_rows,
        }
    }
}

impl From<&Sm120Switches> for FfnSwitches {
    fn from(switches: &Sm120Switches) -> Self {
        Self {
            down_sub16: switches.down_sub16,
            hits_in_combine: switches.hits_in_combine,
            wait_m_rows: switches.wait_m_rows,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::original_verify::window_record::WindowPolicy;

    #[test]
    fn the_policy_default_takes_no_ffn_option() {
        assert_eq!(WindowPolicy::mode17().ffn, FfnSwitches::NONE);
        assert_eq!(FfnSwitches::NONE, FfnSwitches::default());
        assert!(!FfnSwitches::NONE.any());
    }

    #[test]
    fn the_options_come_from_the_sm120_switches_and_combine_by_or() {
        let all = Sm120Switches { down_sub16: true, hits_in_combine: true, wait_m_rows: true, ..Default::default() };
        let from_all = FfnSwitches::from(&all);
        assert!(from_all.down_sub16 && from_all.hits_in_combine && from_all.wait_m_rows);
        assert_eq!(FfnSwitches::from(&Sm120Switches::default()), FfnSwitches::NONE);
        let only_down = FfnSwitches { down_sub16: true, ..FfnSwitches::NONE };
        let only_wait = FfnSwitches { wait_m_rows: true, ..FfnSwitches::NONE };
        assert_eq!(only_down.or(only_wait), FfnSwitches { down_sub16: true, wait_m_rows: true, ..FfnSwitches::NONE });
        assert_eq!(FfnSwitches::NONE.or(FfnSwitches::NONE), FfnSwitches::NONE);
        assert!(only_down.any());
    }
}
