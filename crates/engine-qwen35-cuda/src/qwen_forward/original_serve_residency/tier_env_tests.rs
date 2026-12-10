//! Golden cases of `ExpertTierConfig::from_source`, the strict parser of the `LELEKA_ORIGINAL_SERVE_*` tier
//! switches: a value that does not parse (or fails `validate`) is refused, never ignored.
use super::{AdaptTuning, ExpertTierConfig, PathBuf, PcieMode, ResidencyState, Result};
use crate::settings::MapEnv;

const P: &str = "LELEKA_ORIGINAL_SERVE_";

fn read(pairs: &[(&str, &str)]) -> Result<ExpertTierConfig> {
    let pairs: Vec<(String, &str)> = pairs.iter().map(|(k, v)| (format!("{P}{k}"), *v)).collect();
    let env = pairs.iter().fold(MapEnv::new(), |env, (k, v)| env.with(k, v));
    ExpertTierConfig::from_source(&env)
}

fn defaults() -> ExpertTierConfig {
    ExpertTierConfig { seed_swaps: super::super::original_serve_seed::DEFAULT_SEED_SWAPS, ..ExpertTierConfig::off() }
}

#[test]
fn an_empty_environment_is_off_with_the_seed_on() {
    assert_eq!(read(&[]), Ok(defaults()));
}

#[test]
fn slots_are_auto_or_a_number_not_below_minus_one() {
    for (value, want) in [("auto", Some(-1)), ("64", Some(64)), ("0", Some(0)), ("-1", Some(-1)), ("+5", Some(5))] {
        assert_eq!(read(&[("EXPERT_SLOTS", value)]).map(|c| c.slots).ok(), want, "{value:?}");
    }
    for value in ["-2", "x", "", "1.5", " 5", "AUTO"] {
        assert!(read(&[("EXPERT_SLOTS", value)]).is_err(), "{value:?}");
    }
}

#[test]
#[rustfmt::skip]
fn per_layer_and_prefill_borrow_never_fail() {
    let layer = [("yes", true), ("1", true), ("on", true), ("no", false), ("0", false), ("true", false), ("", false)];
    for (value, want) in layer {
        assert_eq!(read(&[("EXPERT_PER_LAYER", value)]).map(|c| c.per_layer), Ok(want), "{value:?}");
    }
    let borrow = [("no", false), ("0", false), ("off", false), ("yes", true), ("1", true), ("", true), ("NO", true)];
    for (value, want) in borrow {
        assert_eq!(read(&[("PREFILL_BORROW", value)]).map(|c| c.prefill_borrow), Ok(want), "{value:?}");
    }
}

#[test]
fn the_reserves_and_adapt_counts_are_untrimmed_unsigned_numbers() {
    assert_eq!(read(&[("VRAM_RESERVE_MIB", "512")]).map(|c| c.reserve_mib), Ok(512));
    assert_eq!(read(&[("DECODE_RESERVE_MIB", "130")]).map(|c| c.decode_reserve_mib), Ok(130));
    assert_eq!(read(&[("ADAPT_EVERY", "8")]).map(|c| c.adapt_every), Ok(8));
    assert_eq!(read(&[("ADAPT_SWAPS", "4096")]).map(|c| c.adapt_swaps), Ok(4096));
    for key in ["VRAM_RESERVE_MIB", "DECODE_RESERVE_MIB", "ADAPT_EVERY", "ADAPT_SWAPS", "SEED_MAX_ROWS"] {
        for value in ["-1", "x", "", " 5", "1.5"] {
            assert!(read(&[(key, value)]).is_err(), "{key}={value:?}");
        }
    }
    assert!(read(&[("ADAPT_SWAPS", "4097")]).is_err(), "validate refuses more than 4096 swaps");
}

#[test]
fn the_pcie_share_is_a_fraction_and_marks_itself_as_set() {
    let config = read(&[("PCIE_FRAC", "0.3")]).unwrap();
    assert_eq!((config.pcie_frac, config.pcie_frac_set), (0.3, true));
    assert!(!read(&[]).unwrap().pcie_frac_set);
    for value in ["1.5", "-0.1", "NaN", "inf", "x", ""] {
        assert!(read(&[("PCIE_FRAC", value)]).is_err(), "{value:?}");
    }
    for (value, want) in [("auto", PcieMode::Auto), ("dma", PcieMode::Dma), ("kernel", PcieMode::Kernel)] {
        assert_eq!(read(&[("PCIE_MODE", value)]).map(|c| c.pcie_mode), Ok(want), "{value:?}");
    }
    for value in ["Dma", "", "copy"] {
        assert!(read(&[("PCIE_MODE", value)]).is_err(), "{value:?}");
    }
}

#[test]
fn the_seed_is_a_word_or_a_swap_count_inside_the_bank() {
    let on = super::super::original_serve_seed::DEFAULT_SEED_SWAPS;
    for (value, want) in [("off", 0), ("no", 0), ("0", 0), ("on", on), ("yes", on), ("100", 100), ("24576", 24576)] {
        assert_eq!(read(&[("SEED", value)]).map(|c| c.seed_swaps), Ok(want), "{value:?}");
    }
    for value in ["x", "", "24577", "-1", "Off"] {
        assert!(read(&[("SEED", value)]).is_err(), "{value:?}");
    }
}

#[test]
fn the_seed_weights_and_the_resident_budget_are_non_negative_numbers() {
    let config =
        read(&[("SEED_KEEP", "2.5"), ("SEED_USAGE", "0.5"), ("SEED_DECAY", "0.25"), ("RESIDENT_BUDGET_GIB", "12.5")])
            .unwrap();
    assert_eq!(
        (config.seed_keep, config.seed_usage, config.seed_decay, config.resident_budget_gib),
        (2.5, 0.5, 0.25, 12.5)
    );
    for (key, value) in [
        ("SEED_KEEP", "-1"),
        ("SEED_USAGE", "-1"),
        ("SEED_DECAY", "1.5"),
        ("SEED_DECAY", "-0.1"),
        ("RESIDENT_BUDGET_GIB", "-1"),
        ("SEED_KEEP", "x"),
    ] {
        assert!(read(&[(key, value)]).is_err(), "{key}={value:?}");
    }
}

#[test]
fn the_profile_path_is_kept_as_set_without_a_check() {
    assert_eq!(read(&[]).unwrap().profile, None);
    assert_eq!(read(&[("EXPERT_PROFILE", "/p/x.strp")]).unwrap().profile, Some(PathBuf::from("/p/x.strp")));
    assert_eq!(read(&[("EXPERT_PROFILE", "")]).unwrap().profile, Some(PathBuf::from("")));
}

#[test]
fn strata_pcie_auto_is_off_unless_asked_and_its_link_has_a_default() {
    assert_eq!(read(&[]).unwrap().strata_pcie_auto, None);
    let link = Some(super::strata_pcie_auto::DEFAULT_LINK_GBPS);
    for (value, want) in [("on", link), ("yes", link), ("1", link), ("off", None), ("no", None), ("0", None)] {
        assert_eq!(read(&[("PCIE_AUTO", value)]).map(|c| c.strata_pcie_auto), Ok(want), "{value:?}");
    }
    for value in ["", "ON", "true", "lag", "2"] {
        assert!(read(&[("PCIE_AUTO", value)]).is_err(), "{value:?}");
    }
}

#[test]
fn the_pcie_link_is_a_positive_bandwidth_up_to_a_thousand() {
    assert_eq!(read(&[("PCIE_AUTO", "on"), ("PCIE_LINK_GBPS", "26.5")]).map(|c| c.strata_pcie_auto), Ok(Some(26.5)));
    assert_eq!(read(&[("PCIE_LINK_GBPS", "26.5")]).map(|c| c.strata_pcie_auto), Ok(None), "no switch, no controller");
    for value in ["0", "-1", "1000.5", "NaN", "inf", "x", ""] {
        assert!(read(&[("PCIE_LINK_GBPS", value)]).is_err(), "{value:?}");
        assert!(read(&[("PCIE_AUTO", "on"), ("PCIE_LINK_GBPS", value)]).is_err(), "{value:?}");
    }
}

#[test]
fn the_controller_exists_only_for_the_switch_and_the_fixed_share_is_untouched() {
    let off = ExpertTierConfig::off();
    let memory = crate::settings::Settings::from_environment().memory;
    let shape = crate::model_binding::weight_binding::RoutedShape::of(leleka_cuda_driver::FLASH_NEXT.geometry.dims());
    assert!(ResidencyState::new(&off, &memory, shape).strata_pcie_link_gbps.is_none());
    let on = ExpertTierConfig { strata_pcie_auto: Some(30.0), ..off.clone() };
    assert_eq!(ResidencyState::new(&on, &memory, shape).strata_pcie_link_gbps, Some(30.0));
    assert_eq!(on.pcie_num(), off.pcie_num(), "the start share is the configured one");
}

#[test]
fn the_adaptive_tuning_travels_with_the_tier_config() {
    let tuned = MapEnv::new()
        .with("LELEKA_ADAPT_MIN_COUNT", "3")
        .with("LELEKA_ADAPT_MARGIN", "0.5")
        .with("LELEKA_ADAPT_DECAY", "0.9");
    let tier = ExpertTierConfig::from_source(&tuned).unwrap();
    assert_eq!(tier.adapt_tuning, AdaptTuning { min_count: 3.0, margin: 0.5, decay: 0.9 });
    assert_eq!(read(&[]).map(|c| c.adapt_tuning), Ok(AdaptTuning::default()));
    let outside = MapEnv::new().with("LELEKA_ADAPT_DECAY", "1.5");
    assert_eq!(ExpertTierConfig::from_source(&outside).map(|c| c.adapt_tuning.decay), Ok(0.7));
}

#[test]
fn the_residency_mode_and_the_warm_pace_are_test_overrides_of_the_profile_that_fail_loudly() {
    use leleka_cuda_driver::ExpertResidency::{All, Auto, Subset};
    assert_eq!(read(&[]).map(|c| (c.residency_override, c.warm_rate_override_mib_s)), Ok((None, None)));
    for (value, want) in [("auto", Auto), ("all", All), ("subset", Subset)] {
        assert_eq!(read(&[("EXPERT_RESIDENCY", value)]).map(|c| c.residency_override), Ok(Some(want)), "{value:?}");
    }
    for value in ["", "ALL", "yes", "every"] {
        assert!(read(&[("EXPERT_RESIDENCY", value)]).is_err(), "{value:?}");
    }
    assert_eq!(read(&[("WARM_MIB_S", "256")]).map(|c| c.warm_rate_override_mib_s), Ok(Some(256)));
    for value in ["0", "-1", "x", ""] {
        assert!(read(&[("WARM_MIB_S", value)]).is_err(), "{value:?}");
    }
}
