//! Which compiled assets the Original serve stack needs, and whether each is sealed in this build.
//!
//! The report is a probe: it launches nothing, allocates nothing and certifies no numerics. Every owner still
//! refuses an unsealed asset on its own (`UnsupportedQwenOperation`); this list exists so the serving backend
//! can select the Original path only when it can actually start, and can name the exact missing assets when an
//! operator selected it explicitly.

/// What kind of gate an entry is.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum OriginalAssetKind {
    /// A compiled PTX/program asset (`UnsupportedQwenOperation` while empty).
    CompiledAsset,
    /// A Verifier window producer with no capturable Rust owner yet (`record_all` names it).
    WindowProducer,
    /// A window kernel asset that is a placeholder or fails its SHA-256 pin (`unsealed_window_assets`);
    /// the window refuses to be recorded before capture while any is unsealed.
    WindowAsset,
}
/// One thing the Original serve path cannot run without.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct OriginalAssetStatus {
    pub name: &'static str,
    pub kind: OriginalAssetKind,
    pub sealed: bool,
}

/// Every asset gating the Original serve stack, in a fixed order.
pub fn original_serve_asset_status() -> Vec<OriginalAssetStatus> {
    let mut all: Vec<(&'static str, bool)> = Vec::new();
    all.extend(crate::native_head::head_assets_sealed());
    all.push(("original_sampler", crate::original_sampler::sampler_asset_sealed()));
    all.extend(crate::original_verify::verify_assets_sealed());
    all.extend(crate::mtp_dense_kv::session_assets_sealed());
    let mut status: Vec<OriginalAssetStatus> = all
        .into_iter()
        .map(|(name, sealed)| OriginalAssetStatus { name, kind: OriginalAssetKind::CompiledAsset, sealed })
        .collect();
    // The window producers `record_all` still cannot capture (read-only view of the recorder's own list).
    status.extend(crate::UNBOUND_PRODUCERS.iter().map(|&name| OriginalAssetStatus {
        name,
        kind: OriginalAssetKind::WindowProducer,
        sealed: false,
    }));
    status.extend(crate::unsealed_window_assets().into_iter().map(|name| OriginalAssetStatus {
        name,
        kind: OriginalAssetKind::WindowAsset,
        sealed: false,
    }));
    status
}

/// Names of the assets that are not sealed yet; empty when the Original serve stack can start.
pub fn unsealed_original_serve_assets() -> Vec<&'static str> {
    unsealed_names(&original_serve_asset_status())
}

/// Whether every gating asset is sealed in this build.
pub fn original_serve_assets_sealed() -> bool {
    unsealed_original_serve_assets().is_empty()
}

fn unsealed_names(status: &[OriginalAssetStatus]) -> Vec<&'static str> {
    status.iter().filter(|a| !a.sealed).map(|a| a.name).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unsealed_names_keep_the_probe_order_and_only_the_missing_ones() {
        let status = [
            OriginalAssetStatus { name: "a", kind: OriginalAssetKind::CompiledAsset, sealed: true },
            OriginalAssetStatus { name: "b", kind: OriginalAssetKind::CompiledAsset, sealed: false },
            OriginalAssetStatus { name: "c", kind: OriginalAssetKind::WindowProducer, sealed: true },
            OriginalAssetStatus { name: "d", kind: OriginalAssetKind::WindowProducer, sealed: false },
        ];
        assert_eq!(unsealed_names(&status), vec!["b", "d"]);
        assert!(unsealed_names(&status[..1]).is_empty());
    }

    #[test]
    fn the_probe_lists_every_gating_asset_once() {
        let status = original_serve_asset_status();
        let mut names: Vec<_> = status.iter().map(|a| a.name).collect();
        let count = names.len();
        names.sort_unstable();
        names.dedup();
        assert_eq!(names.len(), count, "an asset is listed twice");
        // The three native-head assets, the sampler, the two verifier PTX and the two MTP session assets,
        // then one entry per window producer the recorder still cannot capture and per unsealed window asset.
        assert_eq!(count, 8 + crate::UNBOUND_PRODUCERS.len() + crate::unsealed_window_assets().len());
        assert!(
            status
                .iter()
                .filter(|a| matches!(a.kind, OriginalAssetKind::WindowProducer | OriginalAssetKind::WindowAsset))
                .all(|a| !a.sealed)
        );
        assert_eq!(original_serve_assets_sealed(), status.iter().all(|a| a.sealed));
    }
}
