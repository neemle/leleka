use super::super::{ExpertTierConfig, RoutedShape};
use super::CacheCover;
use crate::qwen_forward::original_serve_pool::native_cpu_shape;
use crate::settings::{MapEnv, MemorySettings};
use leleka_cuda_driver::{FLASH_NEXT, KERNEL_SETS, QWEN4_35B};

fn config(pairs: &[(&str, &str)]) -> ExpertTierConfig {
    ExpertTierConfig::from_source(&MapEnv::of(pairs)).expect("a valid tier setting")
}

fn memory(pairs: &[(&str, &str)]) -> MemorySettings {
    MemorySettings::from_source(&MapEnv::of(pairs))
}

/// Both shares: a pageable (file-mapped) bank and a pinned one.
fn shares(config: &ExpertTierConfig) -> (u32, u32) {
    (config.pcie_num_for(true), config.pcie_num_for(false))
}

#[test]
fn a_kernel_set_has_the_cpu_tier_exactly_when_the_native_kernels_take_its_shape() {
    for set in KERNEL_SETS {
        let shape = RoutedShape::of(set.geometry.dims());
        assert_eq!(native_cpu_shape(shape), set.cpu_expert_tier, "{}", set.id);
    }
}

#[test]
fn the_flash_next_defaults_are_unchanged() {
    let tier = config(&[]).for_kernel_set(&FLASH_NEXT);
    assert_eq!(tier, config(&[]));
    assert!(!tier.enabled());
    assert_eq!(shares(&tier), (0, 115));
}

#[test]
fn a_model_without_cpu_kernels_is_cached_automatically_and_stages_every_miss() {
    let tier = config(&[]).for_kernel_set(&QWEN4_35B);
    assert!(tier.enabled());
    assert_eq!(tier.effective_slots(), -1);
    assert_eq!(shares(&tier), (256, 256));
}

#[test]
fn what_the_operator_set_is_kept() {
    let off = config(&[("LELEKA_ORIGINAL_SERVE_EXPERT_SLOTS", "0")]).for_kernel_set(&QWEN4_35B);
    assert!(!off.enabled());
    let fixed = config(&[("LELEKA_ORIGINAL_SERVE_EXPERT_SLOTS", "2048"), ("LELEKA_ORIGINAL_SERVE_PCIE_FRAC", "0.5")])
        .for_kernel_set(&QWEN4_35B);
    assert_eq!((fixed.effective_slots(), shares(&fixed)), (2048, (128, 128)));
}

#[test]
fn a_tier_without_a_cache_is_refused_by_the_model_name() {
    let tier = config(&[]).for_kernel_set(&QWEN4_35B);
    let why = tier.refusal(&QWEN4_35B, &memory(&[]), CacheCover::Absent).expect("refused");
    assert!(why.starts_with("qwen4-35b has no CPU expert kernels"), "{why}");
    assert!(why.contains("LELEKA_ORIGINAL_SERVE_EXPERT_SLOTS"), "{why}");
}

#[test]
fn a_partial_cache_refuses_each_switch_that_would_use_the_cpu() {
    let cases: [(&str, &str, &str); 5] = [
        ("LELEKA_ORIGINAL_SERVE_PCIE_FRAC", "0.65", "LELEKA_ORIGINAL_SERVE_PCIE_FRAC below 1"),
        ("LELEKA_ORIGINAL_SERVE_PCIE_AUTO", "on", "LELEKA_ORIGINAL_SERVE_PCIE_AUTO"),
        ("LELEKA_PCIE_AUTO", "on", "LELEKA_PCIE_AUTO"),
        ("LELEKA_PCIE_AUTO", "lag", "LELEKA_PCIE_AUTO"),
        ("LELEKA_PCIE_LOCKED_ONLY", "on", "LELEKA_PCIE_LOCKED_ONLY"),
    ];
    for (name, value, named) in cases {
        let pairs = [(name, value)];
        let tier = config(&pairs).for_kernel_set(&QWEN4_35B);
        let why = tier.refusal(&QWEN4_35B, &memory(&pairs), CacheCover::SomeExperts).expect(name);
        assert!(why.contains(named), "{why}");
        assert_eq!(tier.refusal(&QWEN4_35B, &memory(&pairs), CacheCover::EveryExpert), None, "{name}");
    }
}

#[test]
fn a_servable_tier_is_not_refused() {
    let tier = config(&[]).for_kernel_set(&QWEN4_35B);
    for cover in [CacheCover::SomeExperts, CacheCover::EveryExpert] {
        assert_eq!(tier.refusal(&QWEN4_35B, &memory(&[]), cover), None);
    }
    let flash = config(&[("LELEKA_PCIE_AUTO", "on")]).for_kernel_set(&FLASH_NEXT);
    for cover in [CacheCover::Absent, CacheCover::SomeExperts] {
        assert_eq!(flash.refusal(&FLASH_NEXT, &memory(&[("LELEKA_PCIE_AUTO", "on")]), cover), None);
    }
}
