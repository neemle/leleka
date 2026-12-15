use super::*;

fn env(pairs: &'static [(&'static str, &'static str)]) -> impl Fn(&str) -> Option<String> {
    move |k| pairs.iter().find(|(n, _)| *n == k).map(|(_, v)| v.to_string())
}

#[test]
fn a_switch_variable_wins_in_both_directions_on_any_card() {
    assert!(Sm120Switches::resolve(12, 0, env(&[("LELEKA_SM120_ATTN_DAILY", "1")])).attn_daily);
    assert!(Sm120Switches::resolve(12, 1, env(&[("LELEKA_SM120_ATTN_DAILY", "1")])).attn_daily);
    // below 12.x there is no sm_86 companion of the sm_120 PTX: never taken
    assert!(!Sm120Switches::resolve(8, 6, env(&[("LELEKA_SM120_ATTN_DAILY", "1")])).attn_daily);
    assert!(!Sm120Switches::resolve(12, 0, env(&[("LELEKA_SM120_ATTN_DAILY", "0")])).attn_daily);
}

#[test]
fn the_default_set_is_for_a_12_0_card_only_and_the_master_switch_turns_it_off() {
    let on = |maj, min, e| Sm120Switches::resolve(maj, min, e).attn_daily;
    assert_eq!(on(12, 0, env(&[])), DEFAULT_ON_ATTN_DAILY);
    assert!(!on(12, 1, env(&[])) && !on(10, 0, env(&[])) && !on(8, 6, env(&[])));
    assert!(!on(12, 0, env(&[("LELEKA_SM120_PERF", "0")])));
}

#[test]
fn a_model_that_asks_for_side_streams_gets_them_on_a_12_0_card_unless_a_variable_says_otherwise() {
    let q4 = leleka_model_profile::QWEN4_35B.decode;
    let flash = leleka_model_profile::FLASH_NEXT.decode;
    let side = |s: Sm120Switches| (s.side_mixer, s.side_qsa, s.side_shared);
    assert_eq!(side(Sm120Switches::resolve_for(12, 0, q4, env(&[]))), (true, true, true));
    assert_eq!(side(Sm120Switches::resolve_for(12, 0, flash, env(&[]))), (false, false, false));
    assert_eq!(side(Sm120Switches::resolve_for(8, 6, q4, env(&[]))), (false, false, false));
    let master_off = env(&[("LELEKA_SM120_PERF", "0")]);
    assert_eq!(side(Sm120Switches::resolve_for(12, 0, q4, master_off)), (false, false, false));
    let off = env(&[("LELEKA_SM120_SIDE_QSA", "0")]);
    assert_eq!(side(Sm120Switches::resolve_for(12, 0, q4, off)), (true, false, true));
    assert_eq!(Sm120Switches::resolve(12, 0, env(&[])), Sm120Switches::resolve_for(12, 0, flash, env(&[])));
}

#[test]
fn gu_swiglu_follows_its_own_variable_and_the_master_switch() {
    assert!(Sm120Switches::resolve(12, 0, env(&[("LELEKA_SM120_GU_SWIGLU", "1")])).gu_swiglu);
    assert!(!Sm120Switches::resolve(8, 9, env(&[("LELEKA_SM120_GU_SWIGLU", "1")])).gu_swiglu);
    assert!(!Sm120Switches::resolve(12, 0, env(&[("LELEKA_SM120_GU_SWIGLU", "0")])).gu_swiglu);
    assert_eq!(Sm120Switches::resolve(12, 0, env(&[])).gu_swiglu, DEFAULT_ON_GU_SWIGLU);
    assert!(!Sm120Switches::resolve(12, 0, env(&[("LELEKA_SM120_PERF", "0")])).gu_swiglu);
    assert_eq!(gu_swiglu_entry(22), Some("sm120_moe_gu_swiglu_22"));
    assert_eq!(gu_swiglu_entry(12), None);
}

#[test]
fn side_mixer_is_off_by_default_and_follows_its_variable() {
    assert_eq!(Sm120Switches::resolve(12, 0, env(&[])).side_mixer, DEFAULT_ON_SIDE_MIXER);
    assert!(Sm120Switches::resolve(12, 0, env(&[("LELEKA_SM120_SIDE_MIXER", "1")])).side_mixer);
    assert!(!Sm120Switches::resolve(12, 0, env(&[("LELEKA_SM120_SIDE_MIXER", "0")])).side_mixer);
    assert!(!Sm120Switches::resolve(12, 0, env(&[("LELEKA_SM120_PERF", "0")])).side_mixer);
}

#[test]
fn side_qsa_follows_its_own_variable_and_the_master_switch() {
    assert_eq!(Sm120Switches::resolve(12, 0, env(&[])).side_qsa, DEFAULT_ON_SIDE_QSA);
    assert!(Sm120Switches::resolve(12, 0, env(&[("LELEKA_SM120_SIDE_QSA", "1")])).side_qsa);
    assert!(!Sm120Switches::resolve(8, 6, env(&[("LELEKA_SM120_SIDE_QSA", "1")])).side_qsa);
    assert!(!Sm120Switches::resolve(12, 0, env(&[("LELEKA_SM120_SIDE_QSA", "0")])).side_qsa);
}

#[test]
fn side_shared_follows_its_own_variable_and_the_branches_union() {
    assert!(Sm120Switches::resolve(12, 0, env(&[("LELEKA_SM120_SIDE_SHARED", "1")])).side_shared);
    assert!(!Sm120Switches::resolve(8, 6, env(&[("LELEKA_SM120_SIDE_SHARED", "1")])).side_shared);
    const PAIR: [(&str, &str); 2] = [("LELEKA_SM120_SIDE_SHARED", "1"), ("LELEKA_SM120_SIDE_QSA", "1")];
    let both = Sm120Switches::resolve(12, 0, env(&PAIR)).side_branches();
    assert_eq!(both, SideBranches { gdn: false, qsa: true, shared_expert: true });
    assert!(both.any() && !SideBranches::NONE.any());
    let gdn = SideBranches { gdn: true, ..SideBranches::NONE };
    assert_eq!(both.union(gdn), SideBranches { gdn: true, qsa: true, shared_expert: true });
}

#[test]
fn accept_on_device_is_off_by_default_and_follows_its_own_variable() {
    const VAR: &str = "LELEKA_SM120_ACCEPT_ON_DEVICE";
    let accept = |major, minor, e| Sm120Switches::resolve(major, minor, e).accept_on_device;
    const { assert!(!DEFAULT_ON_ACCEPT_ON_DEVICE) };
    assert!(!accept(12, 0, env(&[])));
    assert!(accept(12, 0, env(&[(VAR, "1")])));
    assert!(accept(12, 0, env(&[(VAR, "on")])));
    assert!(!accept(12, 0, env(&[(VAR, "0")])));
    // the master switch only turns the default set off; an explicit variable still wins, as for the others
    assert!(accept(12, 0, env(&[("LELEKA_SM120_PERF", "0"), (VAR, "1")])));
    // the kernels are in the common PTX, but the switch follows the rule of the others: below 12.x never taken
    assert!(!accept(8, 6, env(&[(VAR, "1")])));
    // it is not a side-stream part
    assert!(!Sm120Switches::resolve(12, 0, env(&[(VAR, "1")])).side_branches().any());
}

#[test]
fn fused_qsa_prelude_is_off_by_default_and_follows_its_own_variable() {
    let on = |maj, min, e| Sm120Switches::resolve(maj, min, e).fused_qsa_prelude;
    assert_eq!(on(12, 0, env(&[])), DEFAULT_ON_FUSED_QSA_PRELUDE);
    assert!(!DEFAULT_ON_FUSED_QSA_PRELUDE && !on(12, 0, env(&[])));
    assert!(on(12, 0, env(&[("LELEKA_SM120_FUSED_QSA_PRELUDE", "1")])));
    assert!(!on(8, 6, env(&[("LELEKA_SM120_FUSED_QSA_PRELUDE", "1")])));
    assert!(!on(12, 0, env(&[("LELEKA_SM120_FUSED_QSA_PRELUDE", "0")])));
    // no other switch follows it
    let all = Sm120Switches::resolve(12, 0, env(&[("LELEKA_SM120_FUSED_QSA_PRELUDE", "1")]));
    assert_eq!(Sm120Switches { fused_qsa_prelude: false, ..all }, Sm120Switches::default());
}

#[test]
fn the_ffn_options_are_off_by_default_and_follow_their_own_variables() {
    const VARS: [&str; 3] = ["LELEKA_SM120_DOWN_SUB16", "LELEKA_SM120_HITS_IN_COMBINE", "LELEKA_SM120_WAIT_M_ROWS"];
    let ffn = |major, minor, pairs: &[(&str, &str)]| {
        let get = |k: &str| pairs.iter().find(|(n, _)| *n == k).map(|(_, v)| v.to_string());
        let s = Sm120Switches::resolve(major, minor, get);
        [s.down_sub16, s.hits_in_combine, s.wait_m_rows]
    };
    const { assert!(!DEFAULT_ON_DOWN_SUB16 && !DEFAULT_ON_HITS_IN_COMBINE && !DEFAULT_ON_WAIT_M_ROWS) };
    assert_eq!(ffn(12, 0, &[]), [false; 3]);
    for (i, var) in VARS.iter().enumerate() {
        let mut only_i = [false; 3];
        only_i[i] = true;
        assert_eq!(ffn(12, 0, &[(var, "1")]), only_i);
        assert_eq!(ffn(8, 6, &[(var, "1")]), [false; 3]);
        assert_eq!(ffn(12, 0, &[(var, "0")]), [false; 3]);
    }
}

#[test]
fn the_gu_swiglu_asset_is_sealed_and_exports_every_entry() {
    GU_SWIGLU.assert_sealed_and_fail_closed();
    assert_eq!(GU_SWIGLU.entries.len(), GU_SWIGLU_TYPES.len());
}

#[test]
fn the_attn_daily_asset_is_sealed_and_exports_both_entries() {
    ATTN_DAILY.assert_sealed_and_fail_closed();
    assert_eq!(ATTN_DAILY.entries.len(), 2);
}
