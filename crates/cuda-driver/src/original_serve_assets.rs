//! Which compiled assets the Original serve stack needs, and whether each is sealed in this build.
//!
//! The report is a probe: it launches nothing, allocates nothing and certifies no numerics. Every owner still
//! refuses an unsealed asset on its own (`UnsupportedQwenOperation`); this list exists so the serving backend
//! can select the Original path only when it can actually start, and can name the exact missing assets when an
//! operator selected it explicitly.

/// One compiled asset the Original serve path cannot run without.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct OriginalAssetStatus {
    pub name: &'static str,
    pub sealed: bool,
}

/// Every asset gating the Original serve stack, in a fixed order.
pub fn original_serve_asset_status() -> Vec<OriginalAssetStatus> {
    let mut all: Vec<(&'static str, bool)> = Vec::new();
    all.extend(crate::native_head::head_assets_sealed());
    all.push(("original_sampler", crate::original_sampler::sampler_asset_sealed()));
    all.extend(crate::original_verify::verify_assets_sealed());
    all.extend(crate::mtp_dense_kv::session_assets_sealed());
    all.into_iter().map(|(name, sealed)| OriginalAssetStatus { name, sealed }).collect()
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
            OriginalAssetStatus { name: "a", sealed: true },
            OriginalAssetStatus { name: "b", sealed: false },
            OriginalAssetStatus { name: "c", sealed: true },
            OriginalAssetStatus { name: "d", sealed: false },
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
        // The three native-head assets, the sampler, the two verifier PTX and the two MTP session assets.
        assert_eq!(count, 8);
        assert_eq!(original_serve_assets_sealed(), status.iter().all(|a| a.sealed));
    }
}
