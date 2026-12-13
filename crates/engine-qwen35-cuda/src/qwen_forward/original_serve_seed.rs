//! ON by default when the configuration is read from the environment (`LELEKA_ORIGINAL_SERVE_SEED=off` disables;
//! formerly experimental): residency seeded from the prompt's own routing.
//!
//! The seed is made only at a cold start (the prompt phase reads at least as many tokens as the request reuses).
//! The Original's adaptive tier learns which experts to keep in VRAM from the verified windows, a few rounds at a time
//! (`ADAPT_EVERY` rounds, at most `ADAPT_SWAPS` swaps), so a first request decodes on the starting profile's placement
//! while the adaptation catches up. The prompt's prefill already knows, per layer, how many of its rows each expert
//! served (the MoE stage reads the route IDs on the host to group the rows by expert,
//! `OriginalMoePromptLayer::counts`).
//! This module adds that signal to the placement: at the end of the prompt phase, after the lent slots are refilled,
//! the
//! most-routed missing experts of every layer replace the least-routed resident ones (the same ranking as the adaptive
//! tier, `choose_swaps`, with the prompt's counts as the usage) in ONE batch of swaps queued on the tier's own copy
//! stream. The verifier assembly that follows overlaps the copies; the first round's `apply_pending` lands them.
//!
//! Also here: `restore_placement`, which puts the tier back on the starting profile's set between requests, so an
//! experiment can compare first-request behaviour with and without the seed inside one process.
use super::{
    contract::{Error, Result},
    moe_weight_cache::MoeWeightCache,
    original_serve_pool::CpuExpertPool,
    original_serve_residency::{AdaptTuning, SpanCache, Swap, choose_swaps, source_spans},
    original_serve_verifier::driver_error,
};
use crate::model_binding::weight_binding::{ModelBinding, RoutedShape};
use leleka_cuda_driver::OriginalExpertCache;
use leleka_model_format::qwen4exp::ResidentExpertBankSpan;
use std::rc::Rc;

/// The Flash-Next counts the unit tests below pin; the seed itself takes the bound model's `RoutedShape`.
#[cfg(test)]
const LAYERS: usize = 48;
#[cfg(test)]
const EXPERTS: usize = 512;

/// What `LELEKA_ORIGINAL_SERVE_SEED=on` allows: every slot may change (the ranking's own gain floor decides).
pub(crate) const DEFAULT_SEED_SWAPS: usize = 4096;

/// A suggested cap for `LELEKA_ORIGINAL_SERVE_SEED_MAX_ROWS` (EXPERIMENTAL, not a default): the "agent-sized prompts
/// up to a few thousand tokens".
/// Prompts of 45k-247k tokens measured worse than no seed on the ranked upstream profile.
#[allow(dead_code)]
pub(crate) const SUGGESTED_SEED_MAX_ROWS: usize = 4096;

/// One request's seed, for the operator's lines and the experiments.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct SeedReport {
    /// Routed (layer, row) entries counted, divided by the layers and the top-k: the prompt rows the prefill routed.
    pub(crate) rows: u64,
    pub(crate) planned: usize,
    pub(crate) plan_ms: f64,
    pub(crate) queue_ms: f64,
    /// Sum of the swaps' gains (routed rows won) and the most any layer changed.
    pub(crate) gain: f64,
    pub(crate) max_layer_swaps: usize,
}

/// The seed's swaps: `counts[layer * experts + expert]` are the prompt's routed rows per expert, `keep` a credit for
/// every resident expert (the blend with the profile's placement).
pub(super) fn plan(
    shape: RoutedShape,
    counts: &[f32],
    cache: &OriginalExpertCache<'_>,
    (max_swaps, keep): (usize, f32),
    tuning: AdaptTuning,
) -> Vec<Swap> {
    let mut usage: Vec<f32> = counts.to_vec();
    if keep > 0.0 {
        for layer in 0..shape.layers {
            for expert in 0..shape.experts {
                if cache.resident_slot(layer, expert).is_some() {
                    usage[layer * shape.experts + expert] += keep;
                }
            }
        }
    }
    let resident = |layer, expert| cache.resident_slot(layer, expert).is_some();
    choose_swaps(shape, &usage, resident, max_swaps, tuning)
}

/// Where the source spans of the incoming experts come from: the binding, the weight cache, the CPU tier and the span
/// cache that remembers spans already opened.
pub(super) struct SwapSources<'a, 'ctx, 'p> {
    pub(super) binding: &'a ModelBinding,
    pub(super) moe: &'a MoeWeightCache<'ctx>,
    pub(super) cpu: &'a mut CpuExpertPool<'p>,
    pub(super) known: &'a mut SpanCache,
}

/// Queue `swaps` (any number, one expert per slot, distinct within a layer) on the tier's copy stream and arm the
/// batch;
/// the caller (or the next round's `apply_pending`) lands it. The source spans of a layer's incoming experts are opened
/// under one fence (the direct CPU tier's admission when it is on).
pub(super) fn queue_swaps<'ctx>(
    sources: &mut SwapSources<'_, 'ctx, '_>,
    cache: &mut OriginalExpertCache<'ctx>,
    swaps: &[Swap],
) -> Result<()> {
    let moe = sources.moe;
    let bank = moe.original_expert_bank().ok_or(Error::IdentityMismatch)?;
    let mut layer_swaps: Vec<Vec<&Swap>> = vec![Vec::new(); sources.binding.routed_shape().layers];
    for swap in swaps {
        layer_swaps.get_mut(swap.layer).ok_or(Error::InvalidExpert)?.push(swap);
    }
    for (layer, group) in layer_swaps.iter().enumerate() {
        if group.is_empty() {
            continue;
        }
        let incoming: Vec<u32> = group.iter().map(|s| s.incoming as u32).collect();
        let spans: Vec<[ResidentExpertBankSpan; 3]> = source_spans(sources, &bank, layer, &incoming)?;
        for (swap, spans) in group.iter().zip(spans) {
            let slot = cache.resident_slot(swap.layer, swap.outgoing).ok_or(Error::IdentityMismatch)?;
            cache.swap_slot_queued(slot, Rc::clone(&bank), spans).map_err(|e| driver_error(&e))?;
        }
    }
    cache.arm_swaps().map_err(|e| driver_error(&e))
}

/// Put the tier back on the starting placement `initial` (every slot's owner right after the profile fill, by slot):
/// the same expert in the same slot, so a run after a restore cannot differ from a run in a new process by slot order.
/// Swaps are queued in rounds and awaited (blocking); a slot whose target is still held by another slot waits for it,
/// and a
/// cycle is broken through one temporary expert. Returns the swaps made.
pub(super) fn restore_placement<'ctx>(
    sources: &mut SwapSources<'_, 'ctx, '_>,
    cache: &mut OriginalExpertCache<'ctx>,
    initial: &[Option<(usize, usize)>],
) -> Result<usize> {
    let mut made = 0usize;
    for _round in 0..64 {
        cache.wait_swaps().map_err(|e| driver_error(&e))?;
        let Some(swaps) = restore_round(sources.binding.routed_shape(), cache, initial)? else { return Ok(made) };
        made += swaps.len();
        queue_swaps(sources, cache, &swaps)?;
    }
    Err(Error::IdentityMismatch)
}
/// Which `(layer, expert)` of the model hold a cache slot right now, laid out `layer * experts + expert`.
fn mapped_experts(shape: RoutedShape, cache: &OriginalExpertCache<'_>) -> Vec<bool> {
    let mut mapped = vec![false; shape.table_len()];
    for slot in 0..cache.slots() {
        if let Some((layer, expert)) = cache.slot_owner(slot) {
            mapped[layer * shape.experts + expert] = true;
        }
    }
    mapped
}
/// The swaps of one restore round; `None` when every slot already holds its starting expert.
fn restore_round(
    shape: RoutedShape,
    cache: &OriginalExpertCache<'_>,
    initial: &[Option<(usize, usize)>],
) -> Result<Option<Vec<Swap>>> {
    let experts = shape.experts;
    let mut mapped = mapped_experts(shape, cache);
    let mut swaps = Vec::new();
    let mut stuck = None;
    for (slot, target) in initial.iter().enumerate() {
        let (Some((layer, want)), Some((_, have))) = (*target, cache.slot_owner(slot)) else { continue };
        if have == want {
            continue;
        }
        if mapped[layer * experts + want] {
            stuck.get_or_insert((layer, have));
            continue;
        }
        swaps.push(Swap { gain: 0.0, layer, incoming: want, outgoing: have });
        mapped[layer * experts + have] = false;
        mapped[layer * experts + want] = true;
    }
    if swaps.is_empty() {
        let Some((layer, have)) = stuck else { return Ok(None) };
        // only cycles are left: move one slot to an expert nobody holds, the next round resolves the rest
        let temporary = (0..experts).find(|&e| !mapped[layer * experts + e]).ok_or(Error::IdentityMismatch)?;
        swaps.push(Swap { gain: 0.0, layer, incoming: temporary, outgoing: have });
    }
    Ok(Some(swaps))
}

/// The report of a planned batch (`rows`: from the counts).
pub(super) fn summarize(shape: RoutedShape, counts: &[f32], swaps: &[Swap]) -> SeedReport {
    let mut per_layer = vec![0usize; shape.layers];
    for swap in swaps {
        per_layer[swap.layer] += 1;
    }
    SeedReport {
        rows: (counts.iter().map(|&c| f64::from(c)).sum::<f64>() / (shape.selected * shape.layers) as f64).round()
            as u64,
        planned: swaps.len(),
        plan_ms: 0.0,
        queue_ms: 0.0,
        gain: swaps.iter().map(|s| f64::from(s.gain)).sum(),
        max_layer_swaps: per_layer.into_iter().max().unwrap_or(0),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_report_counts_prompt_rows_and_the_busiest_layer() {
        let mut counts = vec![0f32; LAYERS * EXPERTS];
        // 3 rows routed to 10 experts in every layer
        for layer in 0..LAYERS {
            for expert in 0..10 {
                counts[layer * EXPERTS + expert] = 3.0;
            }
        }
        let swaps = [
            Swap { gain: 4.0, layer: 2, incoming: 1, outgoing: 2 },
            Swap { gain: 2.5, layer: 2, incoming: 3, outgoing: 4 },
            Swap { gain: 9.0, layer: 7, incoming: 5, outgoing: 6 },
        ];
        let report = summarize(flash(), &counts, &swaps);
        assert_eq!((report.rows, report.planned, report.max_layer_swaps), (3, 3, 2));
        assert_eq!(report.gain, 15.5);
        assert_eq!(summarize(flash(), &counts, &[]).max_layer_swaps, 0);
    }

    #[test]
    fn the_report_of_a_qwen4_prompt_divides_by_its_own_layers_and_experts_per_token() {
        let shape = RoutedShape::of(leleka_cuda_driver::QWEN4_35B.geometry.dims());
        let mut counts = vec![0f32; shape.table_len()];
        // 5 rows routed to 8 experts in each of the 40 layers
        for layer in 0..shape.layers {
            for expert in 0..shape.selected {
                counts[layer * shape.experts + expert] = 5.0;
            }
        }
        let swaps = [Swap { gain: 1.0, layer: 39, incoming: 255, outgoing: 0 }];
        let report = summarize(shape, &counts, &swaps);
        assert_eq!((counts.len(), report.rows, report.max_layer_swaps), (40 * 256, 5, 1));
    }

    fn flash() -> RoutedShape {
        RoutedShape::of(leleka_cuda_driver::FLASH_NEXT.geometry.dims())
    }

    #[test]
    fn the_seed_ranking_is_the_adaptive_tiers_with_the_prompts_counts() {
        let mut usage = vec![0.0f32; LAYERS * EXPERTS];
        // layer 3: resident 0 (never routed by the prompt) and 1 (routed 6 times); candidates 20 (9 rows), 21 (2 rows)
        for (e, u) in [(1, 6.0), (20, 9.0), (21, 2.0)] {
            usage[3 * EXPERTS + e] = u;
        }
        let resident = |l: usize, e: usize| l == 3 && e < 2;
        let swaps = choose_swaps(flash(), &usage, resident, DEFAULT_SEED_SWAPS, AdaptTuning::default());
        // (20 over 0): gain 9; (21 over 1): 2 < 6 + 1.5 stops
        assert_eq!(swaps.len(), 1);
        assert_eq!((swaps[0].layer, swaps[0].incoming, swaps[0].outgoing), (3, 20, 0));
    }
}
