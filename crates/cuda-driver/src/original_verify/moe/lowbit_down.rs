//! The down entries of the low-bit formats: only the Qwen4 kernel set's image of the expert module exports them.

use super::{AssetSpec, DOWN_ENTRIES, EXPERTS};
use leleka_model_profile::{KernelSet, QWEN4_35B};

pub(super) const LOWBIT_DOWN_ENTRIES: &[(u32, &str)] = &[
    (16, "window_moe_down_16"),
    (17, "window_moe_down_17"),
    (18, "window_moe_down_18"),
    (21, "window_moe_down_21"),
    (22, "window_moe_down_22"),
];

const ENTRY_NAMES: &[&str] = &[
    "window_moe_down_16",
    "window_moe_down_17",
    "window_moe_down_18",
    "window_moe_down_21",
    "window_moe_down_22",
];

pub(crate) static EXPERTS_LOWBIT_DOWN: AssetSpec = AssetSpec {
    name: "original_verify_window_moe_experts.ptx#lowbit-down",
    ptx: EXPERTS.ptx,
    sha: EXPERTS.sha,
    entries: ENTRY_NAMES,
    unsealed: EXPERTS.unsealed,
};

pub(super) fn lowbit_down_assets(set: &KernelSet) -> Option<&'static AssetSpec> {
    (set.id == QWEN4_35B.id).then_some(&EXPERTS_LOWBIT_DOWN)
}

pub(super) fn down_entry(set: &KernelSet, ty: u32) -> Option<&'static str> {
    let added: &[(u32, &str)] = if lowbit_down_assets(set).is_some() { LOWBIT_DOWN_ENTRIES } else { &[] };
    DOWN_ENTRIES.iter().chain(added).find(|entry| entry.0 == ty).map(|entry| entry.1)
}

pub(super) fn module_of(entry: &str) -> &'static AssetSpec {
    if ENTRY_NAMES.contains(&entry) { &EXPERTS_LOWBIT_DOWN } else { &EXPERTS }
}

#[cfg(test)]
mod tests {
    use super::*;
    use leleka_model_profile::FLASH_NEXT;

    #[test]
    fn only_the_qwen4_set_takes_the_low_bit_down_formats() {
        for (ty, name) in LOWBIT_DOWN_ENTRIES {
            assert_eq!(*name, format!("window_moe_down_{ty}"));
            assert_eq!(down_entry(&FLASH_NEXT, *ty), None);
            assert_eq!(down_entry(&QWEN4_35B, *ty), Some(*name));
            assert!(std::ptr::eq(module_of(name), &EXPERTS_LOWBIT_DOWN));
        }
        assert_eq!(down_entry(&FLASH_NEXT, 23), down_entry(&QWEN4_35B, 23));
        assert!(std::ptr::eq(module_of("window_moe_down_23"), &EXPERTS));
        assert!(lowbit_down_assets(&FLASH_NEXT).is_none());
        let names: Vec<&str> = LOWBIT_DOWN_ENTRIES.iter().map(|entry| entry.1).collect();
        assert_eq!(names, ENTRY_NAMES);
    }

    #[test]
    fn every_added_entry_is_exported_by_both_images_of_the_set() {
        for generation in [leleka_model_profile::GpuGeneration::Sm120, leleka_model_profile::GpuGeneration::Sm86] {
            let image = crate::q4_lite_image(EXPERTS.ptx, generation).expect("the expert module is swapped");
            let text = String::from_utf8_lossy(image);
            for name in ENTRY_NAMES {
                assert!(text.contains(&format!(".entry {name}(")), "{name} {generation:?}");
            }
        }
    }
}
