use super::decoder::{decode_block, state_of};
use super::encoder::BlockEncoder;
use super::shaped::Cost;
use super::value_table::{gaussian_levels, state_values};
use super::viterbi::{Ends, Workspace, search};
use super::{BLOCK_CODE_BYTES, BRANCHES, NODES, STATES};
use crate::expert_file::BLOCK_WEIGHTS;
use crate::f16_bits_to_f32;

/// The same Gaussian values on every run (SplitMix64 and Box-Muller).
fn gaussian(count: usize, seed: u64) -> Vec<f32> {
    let mut state = seed;
    let mut uniform = move || {
        state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        (((z ^ (z >> 31)) >> 11) as f64 + 0.5) / (1u64 << 53) as f64
    };
    let pair = move |_| {
        let radius = (-2.0 * uniform().ln()).sqrt();
        let angle = 2.0 * std::f64::consts::PI * uniform();
        [(radius * angle.cos()) as f32, (radius * angle.sin()) as f32]
    };
    (0..count.div_ceil(2)).flat_map(pair).take(count).collect()
}

#[test]
fn the_levels_are_odd_symmetric_and_reach_127() {
    let levels = gaussian_levels();
    assert_eq!((levels[0], levels[255]), (-127, 127));
    assert!((0..128).all(|i| levels[i] == -levels[255 - i]));
    assert!(levels.windows(2).all(|pair| pair[0] <= pair[1]));
    assert_eq!(state_values().len(), STATES);
}

/// Every path of a few symbols from every start state: the search finds one of the smallest cost.
#[test]
fn the_search_equals_the_exhaustive_search() {
    let values: Vec<f32> = state_values().into_iter().map(f32::from).collect();
    let targets: Vec<f32> = gaussian(3, 7).iter().map(|x| x * 50.0).collect();
    let cost = |start: usize, symbols: usize| {
        let mut state = start;
        targets.iter().enumerate().fold(0.0f32, |sum, (step, &target)| {
            state = (state * BRANCHES + (symbols >> (3 * step)) % BRANCHES) % STATES;
            sum + (target - values[state]) * (target - values[state])
        })
    };
    let exhaustive = (0..STATES).flat_map(|s| (0..512).map(move |c| (s, c))).map(|(s, c)| cost(s, c));
    let smallest = exhaustive.fold(f32::INFINITY, f32::min);
    let mut path = [0u16; 3];
    search(&values, (&targets, &[1.0; 3]), Ends::Free, &mut Workspace::new(), &mut path);
    let found: f32 = path.iter().zip(&targets).map(|(&s, &t)| (t - values[usize::from(s)]).powi(2)).sum();
    assert_eq!(found, smallest);
}

#[test]
fn a_block_decodes_close_to_its_weights_and_its_path_closes_on_itself() {
    let weights: Vec<f32> = gaussian(BLOCK_WEIGHTS, 11).iter().map(|x| x * 0.013).collect();
    let (mut codes, mut back) = (vec![0u8; BLOCK_CODE_BYTES], vec![0.0f32; BLOCK_WEIGHTS]);
    let scale = BlockEncoder::new().encode(&weights, &mut codes);
    decode_block(&state_values(), &codes, scale, &mut back);
    let error: f32 = weights.iter().zip(&back).map(|(a, b)| (a - b).powi(2)).sum();
    let norm: f32 = weights.iter().map(|a| a * a).sum();
    assert!((error / norm).sqrt() < 0.17, "relative error {}", (error / norm).sqrt());
    assert!(f16_bits_to_f32(scale) > 0.0);
    // Tail-biting: the state of the last weight wraps into the first symbols of the block.
    for t in 0..BLOCK_WEIGHTS {
        let newer = state_of(&codes, (t + 1) % BLOCK_WEIGHTS);
        assert_eq!(state_of(&codes, t) / BRANCHES, newer % NODES, "weight {t}");
    }
}

/// Shaping by the constant direction trades a little squared error for a far smaller sum of the errors.
#[test]
fn shaping_lowers_the_shaped_cost() {
    let weights = gaussian(64 * BLOCK_WEIGHTS, 23);
    let table = state_values();
    let directions = [0.5f32; BLOCK_WEIGHTS];
    let (mut plain, mut shaped) = ([0.0f64; 2], [0.0f64; 2]);
    let mut encoder = BlockEncoder::new();
    for block in weights.chunks(BLOCK_WEIGHTS) {
        let (mut codes, mut back) = (vec![0u8; BLOCK_CODE_BYTES], vec![0.0f32; BLOCK_WEIGHTS]);
        for (totals, shape) in [(&mut plain, false), (&mut shaped, true)] {
            let scale = if shape {
                let cost = Cost { importance: &[1.0; BLOCK_WEIGHTS], directions: &directions };
                encoder.encode_shaped(block, cost, 8, &mut codes)
            } else {
                encoder.encode(block, &mut codes)
            };
            decode_block(&table, &codes, scale, &mut back);
            let errors = || block.iter().zip(&back).map(|(a, b)| f64::from(a - b));
            totals[0] += errors().map(|e| e * e).sum::<f64>();
            totals[1] += errors().map(|e| 0.5 * e).sum::<f64>().powi(2);
        }
    }
    println!("plain |e|^2 {:.3} along {:.3}; shaped |e|^2 {:.3} along {:.3}", plain[0], plain[1], shaped[0], shaped[1]);
    assert!(shaped[0] + shaped[1] < plain[0] + plain[1]);
}

#[test]
fn a_block_of_zeros_is_stored_as_zeros() {
    let mut codes = vec![0xffu8; BLOCK_CODE_BYTES];
    assert_eq!(BlockEncoder::new().encode(&[0.0; BLOCK_WEIGHTS], &mut codes), 0);
    assert!(codes.iter().all(|&byte| byte == 0));
}
