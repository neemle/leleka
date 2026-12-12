//! The expert counts and per-layer expert bytes of a file source, for the published Qwen4 layer types (40 layers x 256
//! experts, six block formats) and for Flash-Next (48 layers x 512 experts), without a device.

use super::{EXPERTS, LAYERS, expert_bytes_of, experts_of};
use crate::Error;
use leleka_model_format::qwen4exp::LayerRole;

/// ggml type ids: IQ2_XXS 16, IQ2_XS 17, IQ3_XXS 18, IQ3_S 21, IQ2_S 22, IQ1_M 29.
fn block_bytes(kind: u32) -> usize {
    match kind {
        16 => 66,
        17 => 74,
        29 => 56,
        18 => 98,
        21 => 110,
        22 => 82,
        _ => panic!("kind {kind} is not a Qwen4 expert kind"),
    }
}

/// (gate/up kind, down kind) of every trunk layer of the published Qwen4 files.
fn qwen4_layer_kinds() -> Vec<(u32, u32)> {
    let mut kinds = vec![(21, 21); 40];
    kinds[0] = (16, 21);
    kinds[1] = (29, 21);
    kinds[2] = (16, 22);
    kinds[3] = (17, 21);
    for layer in [4, 22] {
        kinds[layer] = (22, 21);
    }
    for layer in [8, 9, 11, 12, 13, 18, 37] {
        kinds[layer] = (18, 21);
    }
    for layer in [15, 35] {
        kinds[layer] = (21, 18);
    }
    kinds
}

/// Bytes of one expert matrix: `rows` rows of `values` values in blocks of 256.
fn matrix_bytes(kind: u32, (values, rows): (usize, usize)) -> usize {
    values / 256 * block_bytes(kind) * rows
}

fn qwen4_expert_bytes(layer: usize, role: LayerRole) -> usize {
    let (gate_up, down) = qwen4_layer_kinds()[layer];
    match role {
        LayerRole::FfnDownExperts => matrix_bytes(down, (512, 2048)),
        _ => matrix_bytes(gate_up, (2048, 512)),
    }
}

#[test]
fn qwen4_banks_hold_256_experts_in_each_of_40_layers() {
    assert_eq!(experts_of(40, |_, _| Ok(256)), Ok(256));
    // Capacity is the largest model's, whatever the lease holds.
    assert_eq!((LAYERS, EXPERTS), (48, 512));
    assert_eq!(experts_of(40, |_, _| Ok(EXPERTS)), Ok(EXPERTS));
    assert_eq!(experts_of(40, |_, _| Ok(EXPERTS + 1)), Err(Error::InvalidSize));
    assert_eq!(experts_of(40, |_, _| Ok(0)), Err(Error::InvalidSize));
    // One bank of 255 experts among 256 refuses the lease.
    let one_short = |layer, role| Ok(if layer == 39 && role == LayerRole::FfnDownExperts { 255 } else { 256 });
    assert_eq!(experts_of(40, one_short), Err(Error::InvalidSize));
}

#[test]
fn qwen4_expert_bytes_follow_the_per_layer_types() {
    let (per_layer, maximum) = expert_bytes_of(40, |layer, role| Ok(qwen4_expert_bytes(layer, role))).unwrap();
    // IQ2_XXS + IQ3_S, IQ1_M + IQ3_S, IQ2_XXS + IQ2_S, IQ2_XS + IQ3_S, IQ2_S + IQ3_S.
    assert_eq!(per_layer[..5], [991_232, 909_312, 876_544, 1_056_768, 1_122_304]);
    // IQ3_XXS gate/up with IQ3_S down; IQ3_S gate/up with IQ3_XXS down; IQ3_S throughout.
    assert_eq!((per_layer[8], per_layer[15], per_layer[5]), (1_253_376, 1_302_528, 1_351_680));
    assert!(per_layer[40..].iter().all(|bytes| *bytes == 0));
    // The all-IQ3_S layers are the largest: that is the arena slot every layer's expert fits in.
    assert_eq!(maximum, 1_351_680);
    assert_eq!(per_layer[..40].iter().copied().max(), Some(maximum));
    // All experts of the model, as the three banks of every layer hold them.
    assert_eq!(per_layer.iter().sum::<usize>() * 256, 13_119_782_912);
}

#[test]
fn the_layer_count_is_bounded_by_the_table_capacity() {
    assert_eq!(expert_bytes_of(0, |_, _| Ok(1)), Err(Error::InvalidSize));
    assert_eq!(expert_bytes_of(LAYERS + 1, |_, _| Ok(1)), Err(Error::InvalidSize));
    assert!(expert_bytes_of(LAYERS, |_, _| Ok(1)).is_ok());
    assert_eq!(expert_bytes_of(1, |_, _| Ok(usize::MAX)), Err(Error::InvalidSize));
}

#[test]
fn flash_next_bytes_are_unchanged() {
    // 48 layers x 512 experts of IQ3_S gate/up (1100 B per row, 640 rows) and IQ4_NL down (360 B per row, 2560 rows).
    let (per_layer, maximum) = expert_bytes_of(48, |_, role| {
        Ok(if role == LayerRole::FfnDownExperts { 360 * 2560 } else { 1100 * 640 })
    })
    .unwrap();
    assert_eq!(per_layer[47], 2 * 1100 * 640 + 360 * 2560);
    assert_eq!(maximum, 2_329_600);
    assert_eq!(experts_of(48, |_, _| Ok(512)), Ok(512));
}
