//! The window's grouped expert kernels for trellis experts (`original_verify_window_moe_trellis.cu`): a module of its
//! own, loaded only by a window whose formats name trellis experts, so every other window loads what it did.

use super::{AssetSpec, GU_ENTRIES, OriginalVerifyExpertFormats, lowbit_down};
use leleka_model_format::qwen4exp::TRELLIS_EXPERT_KIND;
use leleka_model_profile::KernelSet;

const GU_ENTRY: &str = "window_moe_gu_200";
const DOWN_ENTRY: &str = "window_moe_down_200";
const ENTRY_NAMES: &[&str] = &[GU_ENTRY, DOWN_ENTRY];

/// Compiled with nvcc 13.2.86 for sm_120 with the flags of the other window experts.
pub(crate) static EXPERTS_TRELLIS: AssetSpec = AssetSpec {
    name: "original_verify_window_moe_trellis.ptx",
    ptx: include_bytes!("../../original_verify_window_moe_trellis.ptx"),
    sha: [
        184, 81, 110, 49, 95, 191, 217, 251, 126, 237, 197, 156, 10, 181, 87, 65, 46, 164, 71, 197, 254, 252, 178, 64,
        130, 151, 237, 202, 96, 17, 15, 6,
    ],
    entries: ENTRY_NAMES,
    unsealed: "Original verifier asset unsealed: original_verify_window_moe_trellis.ptx (grouped trellis experts)",
};

/// The module a window of these formats loads besides the usual MoE ones.
pub(crate) fn assets(formats: &OriginalVerifyExpertFormats) -> Option<&'static AssetSpec> {
    let trellis = |&(gate_up, down): &(u32, u32)| gate_up == TRELLIS_EXPERT_KIND || down == TRELLIS_EXPERT_KIND;
    formats.formats.iter().any(trellis).then_some(&EXPERTS_TRELLIS)
}

pub(super) fn gate_up_entry(ty: u32) -> Option<&'static str> {
    if ty == TRELLIS_EXPERT_KIND {
        return Some(GU_ENTRY);
    }
    GU_ENTRIES.iter().find(|entry| entry.0 == ty).map(|entry| entry.1)
}

pub(super) fn down_entry(set: &KernelSet, ty: u32) -> Option<&'static str> {
    if ty == TRELLIS_EXPERT_KIND {
        return Some(DOWN_ENTRY);
    }
    lowbit_down::down_entry(set, ty)
}

/// The module that exports the grouped expert kernel `entry`.
pub(super) fn module_of(entry: &str) -> &'static AssetSpec {
    if ENTRY_NAMES.contains(&entry) { &EXPERTS_TRELLIS } else { lowbit_down::module_of(entry) }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_trellis_module_is_sealed_and_loaded_only_for_trellis_formats() {
        let text = String::from_utf8_lossy(EXPERTS_TRELLIS.sealed().expect("sealed"));
        for name in ENTRY_NAMES {
            assert!(text.contains(&format!(".entry {name}(")), "{name}");
        }
        let formats = |pair| OriginalVerifyExpertFormats { formats: vec![pair], n_embd: 2048, n_ff: 512 };
        assert!(assets(&formats((TRELLIS_EXPERT_KIND, TRELLIS_EXPERT_KIND))).is_some());
        assert!(assets(&formats((21, 21))).is_none());
        assert_eq!(gate_up_entry(TRELLIS_EXPERT_KIND), Some(GU_ENTRY));
        assert!(std::ptr::eq(module_of(DOWN_ENTRY), &EXPERTS_TRELLIS));
        assert!(std::ptr::eq(module_of("window_moe_gu_8"), lowbit_down::module_of("window_moe_gu_8")));
    }
}
