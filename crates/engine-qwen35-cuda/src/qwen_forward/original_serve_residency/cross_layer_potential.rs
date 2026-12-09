//! Profile-only estimate of what moving slots between layers could win (`LELEKA_SERVE_PROFILE=1` with
//! `LELEKA_SERVE_PROFILE_TIER_CROSS=1`, ledger V5/V7). It costs about 0.6 ms of host time per adaptation, which lands
//! in the draft's shadow and distorts the round it is measured in, so it is its own switch.
//!
//! The adaptive swaps pair a candidate and a victim of the SAME layer, so the slot count of a layer is fixed by the
//! initial fill. At every adaptation this adds, for the usage counts the swaps are chosen from: the usage mass, the
//! mass of the experts that are not resident, and the total gain of the swaps that would be made (a) inside each
//! layer (uncapped, the present rule) and (b) over all layers together (a slot may move to another layer). Nothing
//! here changes a swap; the profile prints the average per adaptation.
use super::AdaptTuning;
use crate::model_binding::weight_binding::RoutedShape;

type Entry = (f32, usize);

/// Candidates (not resident, routed often enough) and victims (resident) of the model's layers, per layer.
fn split(
    shape: RoutedShape,
    usage: &[f32],
    resident: &impl Fn(usize, usize) -> bool,
    min_count: f32,
) -> Vec<(Vec<Entry>, Vec<Entry>)> {
    let experts = shape.experts;
    (0..shape.layers)
        .map(|layer| {
            let (mut cand, mut vict) = (Vec::new(), Vec::new());
            for (e, &v) in usage[layer * experts..(layer + 1) * experts].iter().enumerate() {
                match resident(layer, e) {
                    false if v >= min_count => cand.push((v, layer * experts + e)),
                    true => vict.push((v, layer * experts + e)),
                    false => {}
                }
            }
            (cand, vict)
        })
        .collect()
}

/// Gain and count of the pairs most-routed candidate against least-routed victim while the lead is `margin`.
fn pairing(mut cand: Vec<Entry>, mut vict: Vec<Entry>, margin: f32) -> (f64, usize) {
    cand.sort_by(|a, b| b.0.total_cmp(&a.0));
    vict.sort_by(|a, b| a.0.total_cmp(&b.0));
    let pairs = cand.iter().zip(&vict).take_while(|(c, v)| c.0 >= v.0 + margin);
    pairs.fold((0.0, 0), |(gain, n), (c, v)| (gain + f64::from(c.0 - v.0), n + 1))
}

/// Adds the estimate of one adaptation; a no-op unless the profile and its tier-cross switch are on.
pub(super) fn record(
    shape: RoutedShape,
    usage: &[f32],
    resident: impl Fn(usize, usize) -> bool,
    (tuning, tier_cross): (AdaptTuning, bool),
) {
    use super::super::original_serve_profile::{add, enabled};
    if !enabled() || !tier_cross || usage.len() != shape.table_len() {
        return;
    }
    let AdaptTuning { min_count, margin, .. } = tuning;
    let layers = split(shape, usage, &resident, min_count);
    let (mut within, mut n_within) = (0.0, 0);
    for (cand, vict) in &layers {
        let (g, n) = pairing(cand.clone(), vict.clone(), margin);
        within += g;
        n_within += n;
    }
    let all_cand = layers.iter().flat_map(|l| l.0.iter().copied()).collect();
    let all_vict = layers.iter().flat_map(|l| l.1.iter().copied()).collect();
    let (global, n_global) = pairing(all_cand, all_vict, margin);
    add("tier.cross.within_gain", within);
    add("tier.cross.global_gain", global);
    add("tier.cross.n_within", n_within as f64);
    add("tier.cross.n_global", n_global as f64);
    add("tier.cross.miss_mass", miss_mass(shape, usage, &resident));
    add("tier.cross.usage_mass", usage.iter().map(|&v| f64::from(v)).sum());
}

/// The routed count of the experts that are not resident.
fn miss_mass(shape: RoutedShape, usage: &[f32], resident: &impl Fn(usize, usize) -> bool) -> f64 {
    let experts = shape.experts;
    let missing = (0..shape.table_len()).filter(|&i| !resident(i / experts, i % experts));
    missing.map(|i| f64::from(usage[i])).sum()
}
