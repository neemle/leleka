//! Where the routed experts live: the profile's placement values and the pure fit check that decides, from the
//! measured free VRAM, whether the whole expert set stays resident on the card.
//!
//! Nothing here reads a device or an environment. The caller measures (free VRAM, the bytes of every routed expert of
//! the bound model, what the stack has already placed) and this module returns the verdict and the numbers behind it,
//! so the serving path, its start-up log and the later autotune start from one function.

use serde::Deserialize;
use std::fmt;

/// What the profile wants for the routed experts.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ExpertResidency {
    /// All of them stay in VRAM when the fit check says they fit, else a hot subset with staging (the Flash-Next-era
    /// behaviour).
    Auto,
    /// As `Auto` but a failed fit is refused at start instead of falling back (for hosts that must not stage).
    All,
    /// Never all: the hot subset and staging, whatever the card has.
    Subset,
}

/// The placement values of one model: a profile section with a compiled default (`KernelSet::placement`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Placement {
    pub expert_residency: ExpertResidency,
    /// VRAM kept free beyond every counted item (allocator slack, fragmentation, the driver's own use).
    pub safety_margin_mib: u32,
    /// The pace at which the resident set is read from the mapped model file at load, so the disk is never read at
    /// its peak.
    pub warm_rate_mib_s: u32,
}

impl Placement {
    pub const MAX_MARGIN_MIB: u32 = 8192;
    pub const MAX_WARM_RATE_MIB_S: u32 = 65_536;

    pub const fn in_bounds(&self) -> bool {
        self.safety_margin_mib <= Self::MAX_MARGIN_MIB
            && self.warm_rate_mib_s >= 1
            && self.warm_rate_mib_s <= Self::MAX_WARM_RATE_MIB_S
    }
}

/// What the stack measured when it sizes the expert cache. Every field is MiB.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FitInputs {
    /// Free VRAM now, under the context budget: dense weights, KV, draft pack and arenas are already placed.
    pub free_mib: u64,
    /// What those owners hold (measured), for the log only: it does not enter the verdict.
    pub placed_mib: u64,
    /// Every routed expert of the model, each at its own layer's blob size.
    pub experts_mib: u64,
    /// The empty slots the prompt path borrows as its working buffers.
    pub prompt_tail_mib: u64,
    /// The window's PCIe staging blobs.
    pub staging_mib: u64,
    /// The operator's VRAM reserves (`reserve_mib` and `decode_reserve_mib`), which also hold the per-request verifier
    /// assembly (window graphs, bank, canonical state).
    pub reserve_mib: u64,
    pub safety_margin_mib: u64,
}

/// One counted item of the verdict.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FitItem {
    pub name: &'static str,
    pub mib: u64,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Fit {
    /// The items the cache still needs room for, in the order they are counted.
    pub needed: Vec<FitItem>,
    pub needed_mib: u64,
    pub free_mib: u64,
    pub placed_mib: u64,
    pub fits: bool,
}

impl Fit {
    /// The start-up log line: the numbers used and the verdict.
    pub fn report(&self, verdict: &str) -> String {
        let items: Vec<String> = self.needed.iter().map(|item| format!("{} {} MiB", item.name, item.mib)).collect();
        format!(
            "expert residency: already placed {} MiB; need {} MiB ({}); free {} MiB; {verdict}",
            self.placed_mib,
            self.needed_mib,
            items.join(", "),
            self.free_mib
        )
    }
}

impl fmt::Display for Fit {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.report(if self.fits { "fits" } else { "does not fit" }))
    }
}

/// Whether every routed expert fits next to everything else. The experts and the borrowed prompt tail are counted
/// whole; staging, the reserves (which hold the verifier) and the margin are what the rest of the run still needs.
pub fn fit(inputs: &FitInputs) -> Fit {
    let needed = vec![
        FitItem { name: "routed experts", mib: inputs.experts_mib },
        FitItem { name: "prompt tail", mib: inputs.prompt_tail_mib },
        FitItem { name: "staging", mib: inputs.staging_mib },
        FitItem { name: "reserves", mib: inputs.reserve_mib },
        FitItem { name: "margin", mib: inputs.safety_margin_mib },
    ];
    let needed_mib = needed.iter().fold(0u64, |sum, item| sum.saturating_add(item.mib));
    let fits = needed_mib <= inputs.free_mib;
    Fit { needed, needed_mib, free_mib: inputs.free_mib, placed_mib: inputs.placed_mib, fits }
}

/// The residency the stack applies: the mode of the profile (or the operator's test override) against the fit.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Residency {
    /// Seed and keep every routed expert in VRAM; nothing is staged over PCIe.
    AllResident,
    /// The hot subset with staging.
    HotSubset,
    /// `ExpertResidency::All` asked for it and it does not fit.
    Refused,
}

pub fn decide(mode: ExpertResidency, fit: &Fit) -> Residency {
    match (mode, fit.fits) {
        (ExpertResidency::Subset, _) => Residency::HotSubset,
        (_, true) => Residency::AllResident,
        (ExpertResidency::Auto, false) => Residency::HotSubset,
        (ExpertResidency::All, false) => Residency::Refused,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Numbers read off the 5090 runs of the two models (MiB). Qwen4-35B: 10,240 experts of 1.29 MB, the 28 GiB budget
    /// run placed about 4.9 GiB before the cache (27,235 of 32,110 MiB free). Flash-Next: 24,576 experts of about 2.0 MB.
    fn qwen4(free_mib: u64, placed_mib: u64) -> FitInputs {
        FitInputs {
            free_mib,
            placed_mib,
            experts_mib: 12_900,
            prompt_tail_mib: 400,
            staging_mib: 90,
            reserve_mib: 1000,
            safety_margin_mib: 512,
        }
    }
    fn flash_next(free_mib: u64, placed_mib: u64) -> FitInputs {
        FitInputs {
            free_mib,
            placed_mib,
            experts_mib: 49_000,
            prompt_tail_mib: 600,
            staging_mib: 32,
            reserve_mib: 1000,
            safety_margin_mib: 512,
        }
    }

    #[test]
    fn qwen4_fits_a_32_gib_card() {
        let verdict = fit(&qwen4(23_800, 4_900));
        assert!(verdict.fits, "{verdict}");
        assert_eq!(decide(ExpertResidency::Auto, &verdict), Residency::AllResident);
    }

    #[test]
    fn qwen4_does_not_fit_a_16_gib_card() {
        let verdict = fit(&qwen4(10_900, 4_900));
        assert!(!verdict.fits, "{verdict}");
        assert_eq!(decide(ExpertResidency::Auto, &verdict), Residency::HotSubset);
        assert_eq!(decide(ExpertResidency::All, &verdict), Residency::Refused);
    }

    #[test]
    fn flash_next_does_not_fit_a_32_gib_card_and_keeps_the_hot_subset() {
        let verdict = fit(&flash_next(23_800, 8_000));
        assert!(!verdict.fits, "{verdict}");
        assert_eq!(decide(ExpertResidency::Auto, &verdict), Residency::HotSubset);
    }

    #[test]
    fn the_subset_mode_never_goes_resident_whatever_fits() {
        let verdict = fit(&qwen4(1 << 20, 0));
        assert!(verdict.fits);
        assert_eq!(decide(ExpertResidency::Subset, &verdict), Residency::HotSubset);
    }

    #[test]
    fn the_verdict_is_the_sum_of_its_items_against_the_free_bytes_and_prints_them() {
        let inputs = qwen4(16_516, 4_900);
        let verdict = fit(&inputs);
        assert_eq!(verdict.needed_mib, 12_900 + 400 + 90 + 1000 + 512);
        assert!(verdict.fits && fit(&FitInputs { free_mib: 14_902, ..inputs }).fits);
        assert!(!fit(&FitInputs { free_mib: 14_901, ..inputs }).fits);
        let line = verdict.to_string();
        assert!(line.contains("routed experts 12900 MiB") && line.contains("free 16516 MiB") && line.contains("fits"));
    }

    #[test]
    fn an_overflowing_item_does_not_wrap_into_a_fit() {
        let verdict = fit(&FitInputs { experts_mib: u64::MAX, prompt_tail_mib: 1, ..qwen4(23_000, 0) });
        assert!(!verdict.fits);
    }
}
