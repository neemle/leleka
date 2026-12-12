//! The order in which equal-gain adaptive swaps compete for the per-round cap (`adapt_swaps`, 96).
//!
//! The Original sorts all layers' swaps by gain with an unstable `std::sort`, so a tie at the cap falls where the
//! sort leaves it. The port's stable sort over swaps pushed layer by layer gives every tie to the lowest layer: when
//! more than 96 swaps are worth making (a short request that moved the tier to another topic) the late layers never
//! get theirs. `SpreadLayers` is the experimental alternative (`LELEKA_ADAPT_TIE_SPREAD=on`).

use super::Swap;

/// How swaps of equal gain are ordered before the cap cuts the list.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(in crate::qwen_forward) enum TieOrder {
    /// Ascending layer, then ascending expert (the port's order since the first version).
    LowLayerFirst,
    /// Every layer's best swap before any layer's second one; inside one rank the layers start at `round % layers`,
    /// so the layer that loses the cap changes from one adaptation round to the next.
    SpreadLayers { round: u64 },
}

impl TieOrder {
    /// Sort `swaps` (pushed in ascending layer order, best pair first inside a layer) by descending gain; `layers`
    /// are the model's.
    pub(super) fn order(self, swaps: &mut [Swap], layers: usize) {
        match self {
            Self::LowLayerFirst => swaps.sort_by(|a, b| b.gain.total_cmp(&a.gain)),
            Self::SpreadLayers { round } => spread_layers(swaps, (round, layers)),
        }
    }
}

fn spread_layers(swaps: &mut [Swap], (round, layers): (u64, usize)) {
    let mut seen = vec![0usize; layers];
    let mut keyed: Vec<(usize, usize, Swap)> = swaps
        .iter()
        .map(|swap| {
            let rank = seen[swap.layer];
            seen[swap.layer] += 1;
            (rank, (swap.layer + (round % layers as u64) as usize) % layers, *swap)
        })
        .collect();
    keyed.sort_by(|a, b| b.2.gain.total_cmp(&a.2.gain).then(a.0.cmp(&b.0)).then(a.1.cmp(&b.1)));
    for (slot, (_, _, swap)) in swaps.iter_mut().zip(keyed) {
        *slot = swap;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn swap(layer: usize, incoming: usize, gain: f32) -> Swap {
        Swap { gain, layer, incoming, outgoing: 0 }
    }

    #[test]
    fn equal_gains_go_to_the_low_layers_unless_the_layers_are_spread() {
        // layers 0 and 1 have three equal-gain swaps each, layer 40 one: a cap of three
        let swaps = [swap(0, 1, 2.0), swap(0, 2, 2.0), swap(0, 3, 2.0), swap(1, 1, 2.0), swap(40, 1, 2.0)];
        let mut low = swaps;
        TieOrder::LowLayerFirst.order(&mut low, 48);
        assert_eq!(low.iter().take(3).map(|s| s.layer).collect::<Vec<_>>(), [0, 0, 0]);
        let mut spread = swaps;
        TieOrder::SpreadLayers { round: 0 }.order(&mut spread, 48);
        assert_eq!(spread.iter().take(3).map(|s| s.layer).collect::<Vec<_>>(), [0, 1, 40]);
    }

    #[test]
    fn gain_still_decides_before_the_spread_and_the_start_layer_rotates() {
        let swaps = [swap(0, 1, 2.0), swap(0, 2, 9.0), swap(5, 1, 2.0), swap(9, 1, 2.0)];
        let mut first = swaps;
        TieOrder::SpreadLayers { round: 0 }.order(&mut first, 48);
        assert_eq!((first[0].layer, first[0].incoming), (0, 2), "gain 9 first");
        assert_eq!(first[1].layer, 0, "rank 0 of layer 0 before the rank 1 of anything");
        let mut later = swaps;
        TieOrder::SpreadLayers { round: 44 }.order(&mut later, 48);
        assert_eq!(later[2].layer, 9, "round 44 starts the rotation at layer 4, so layer 5 then 9");
        // a 40-layer model rotates over its own layers: round 44 is round 4 there, so layer 0 keeps the front
        let mut qwen4 = swaps;
        TieOrder::SpreadLayers { round: 44 }.order(&mut qwen4, 40);
        assert_eq!(qwen4.iter().map(|s| s.layer).collect::<Vec<_>>(), [0, 0, 5, 9]);
    }
}
