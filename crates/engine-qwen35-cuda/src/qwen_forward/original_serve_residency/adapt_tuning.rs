//! The experiment knobs of the adaptive tier, parsed once into the tier configuration: the least routed count a
//! missing expert needs, the count lead over the victim, and the decay of the counts per adaptation.

use super::TieOrder;
use crate::settings::MemorySettings;

/// Default of `LELEKA_ADAPT_DECAY` (generate.cpp's constant).
const ADAPT_DECAY_DEFAULT: f32 = 0.7;

/// `LELEKA_ADAPT_MIN_COUNT` (2.0: the least routed count a missing expert needs to be swapped in),
/// `LELEKA_ADAPT_MARGIN` (1.5: the count lead over the victim), `LELEKA_ADAPT_DECAY` (0.7: counts decay per
/// adaptation). The defaults are generate.cpp's constants.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct AdaptTuning {
    pub(crate) min_count: f32,
    pub(crate) margin: f32,
    pub(crate) decay: f32,
}

impl Default for AdaptTuning {
    fn default() -> Self {
        Self { min_count: 2.0, margin: 1.5, decay: ADAPT_DECAY_DEFAULT }
    }
}

impl AdaptTuning {
    /// The tuning the operator chose; an invalid decay is replaced by the default with one line on the operator log.
    pub(crate) fn from_settings(memory: &MemorySettings) -> Self {
        let (decay, line) = adapt_decay(memory.adapt_decay.as_deref());
        if let Some(line) = line {
            eprintln!("leleka-serve {line}");
        }
        Self { min_count: memory.adapt_min_count, margin: memory.adapt_margin, decay }
    }
}

/// How many swaps one adaptation may make, in which order equal gains compete for them, and under which tuning.
#[derive(Clone, Copy)]
pub(in crate::qwen_forward) struct SwapCap {
    pub(in crate::qwen_forward) max_swaps: usize,
    pub(in crate::qwen_forward) ties: TieOrder,
    pub(in crate::qwen_forward) tuning: AdaptTuning,
}

/// `LELEKA_ADAPT_DECAY` must lie in 0..=1 (upstream 4a7e373d): above 1 the usage counts grow without end (inf after a
/// few hundred adaptations) and the swap gains turn NaN, which breaks the swap sort; below 0 the counts flip sign.
/// Anything else (out of range, not a finite number) falls back to the default, with the line to log. Unset gives the
/// default silently.
pub(super) fn adapt_decay(raw: Option<&str>) -> (f32, Option<String>) {
    let Some(text) = raw else { return (ADAPT_DECAY_DEFAULT, None) };
    match text.trim().parse::<f32>() {
        Ok(v) if v.is_finite() && (0.0..=1.0).contains(&v) => (v, None),
        _ => (
            ADAPT_DECAY_DEFAULT,
            Some(format!("LELEKA_ADAPT_DECAY={text:?} is outside 0..1; using {ADAPT_DECAY_DEFAULT}")),
        ),
    }
}
