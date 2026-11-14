//! claude/draft-round: the fused verifier commit graph (`draft_commit.cu`, `draft_commit_qsa.cu`).
//!
//! The commit graph of the Original-literal verifier is 182 serial kernel nodes (36 GDN layers x conv commit +
//! recurrence replay, 12 QSA layers x tail restore + 8 row appends, the PLE history copy, the first mapped copy).
//! `LELEKA_DRAFT_FUSED_COMMIT=on` records it as the same first and last node plus one launch for all GDN layers and
//! one for all QSA layers (`draft_commit_gdn_layers`, `draft_commit_qsa_layers`): every state word is computed by the
//! same operations in the same order (proved by the model-free probe `tools/draft-round/commit_probe.cpp` and the
//! replay identity gate, docs/experiments/draft-round-5090.md). Off by default until its paired A/B.
use super::kernels::AssetSpec;

pub(crate) const E_GDN: &str = "draft_commit_gdn_layers";
pub(crate) const E_QSA: &str = "draft_commit_qsa_layers";

/// `draft_commit.cu` (GDN layers, precise math), sealed by `scripts/gpu-bringup/seal_pins.py` (extra-seal-plan.json,
/// group draft-round).
pub(crate) static DRAFT_COMMIT: AssetSpec = AssetSpec {
    name: "draft_commit.ptx",
    ptx: concat!(include_str!("../draft_commit.ptx"), "\0").as_bytes(),
    sha: [
        42, 84, 134, 220, 68, 111, 65, 245, 130, 212, 5, 3, 242, 10, 36, 211, 62, 194, 218, 187, 182, 163, 8, 18, 113,
        83, 194, 204, 47, 192, 99, 150,
    ],
    entries: &[E_GDN],
    unsealed: "Original verifier asset unsealed: draft_commit.ptx (fused verifier commit graph, GDN layers)",
};

/// `draft_commit_qsa.cu` (QSA layers, fast math like the Original's `original_verify_qsa.ptx`), sealed the same way.
pub(crate) static DRAFT_COMMIT_QSA: AssetSpec = AssetSpec {
    name: "draft_commit_qsa.ptx",
    ptx: concat!(include_str!("../draft_commit_qsa.ptx"), "\0").as_bytes(),
    sha: [
        223, 201, 194, 216, 75, 207, 191, 33, 97, 151, 192, 218, 191, 162, 203, 165, 182, 75, 182, 169, 170, 199, 204,
        83, 70, 33, 188, 104, 184, 119, 48, 157,
    ],
    entries: &[E_QSA],
    unsealed: "Original verifier asset unsealed: draft_commit_qsa.ptx (fused verifier commit graph, QSA layers)",
};

/// `LELEKA_DRAFT_FUSED_COMMIT=on|1`: record the commit graph with the fused kernels. Read once per process (it
/// decides which kernels the commit graph records).
pub(crate) fn fused_commit() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| fused_commit_from(crate::settings::var("LELEKA_DRAFT_FUSED_COMMIT").ok().as_deref()))
}
pub(crate) fn fused_commit_from(value: Option<&str>) -> bool {
    value.is_some_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "on" | "1" | "yes" | "true"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_fused_commit_is_opt_in() {
        assert!(!fused_commit_from(None));
        assert!(!fused_commit_from(Some("")));
        assert!(!fused_commit_from(Some("off")));
        assert!(!fused_commit_from(Some("0")));
        assert!(fused_commit_from(Some("on")));
        assert!(fused_commit_from(Some("1")));
        assert!(fused_commit_from(Some(" ON ")));
    }

    #[test]
    fn the_draft_commit_assets_are_sealed_and_export_their_entries() {
        DRAFT_COMMIT.assert_sealed_and_fail_closed();
        DRAFT_COMMIT_QSA.assert_sealed_and_fail_closed();
        assert_eq!(DRAFT_COMMIT.entries, &[E_GDN]);
        assert_eq!(DRAFT_COMMIT_QSA.entries, &[E_QSA]);
    }
}
