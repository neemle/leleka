//! The widths and weight sizes of the sparse-attention prompt pipeline under each kernel set.

use super::QsaWidths;
use crate::QsaNativeKind::{Iq4Xs, Q4K, Q5K, Q6K, Q8_0};
use leleka_model_profile::{FLASH_NEXT, QWEN4_35B};

/// `(n, kv, attended, q_full, head_dim, index_dim, index_query)` of a widths value.
fn shape(w: &QsaWidths) -> (usize, usize, usize, usize, usize, usize, usize) {
    (w.n, w.kv, w.attended, w.q_full(), w.head_dim, w.index_dim, w.index_query)
}

#[test]
fn the_flash_next_widths_and_matrix_sizes_are_the_literals_they_replace() {
    let w = QsaWidths::of(FLASH_NEXT.geometry.dims());
    assert_eq!(shape(&w), (2560, 512, 6144, 12288, 256, 128, 512));
    // the sizes `weight_handles` computed from literals
    let old = [
        512 * (2560 / 256) * 210,
        512 * (2560 / 256) * 176,
        12288 * (2560 / 256) * 144,
        128 * 2560 * 2,
        512 * 2560 * 2,
    ];
    let sizes = w.matrix_sizes([Some(Q6K), Some(Q5K), Some(Q4K)], Q6K);
    assert_eq!(sizes[..5], old);
    assert_eq!(sizes[5], 2560 * (6144 / 256) * 210);
    assert_eq!(w.norm_sizes(), [1024, 1024, 512, 512]);
}

#[test]
fn the_qwen4_widths_and_matrix_sizes_follow_its_shape_and_its_bf16_and_q8_0_matrices() {
    let w = QsaWidths::of(QWEN4_35B.geometry.dims());
    assert_eq!(shape(&w), (2048, 512, 4096, 8192, 256, 128, 512));
    // K and V are BF16 in the published shards, Q is Q4_K, Out is Q8_0
    let sizes = w.matrix_sizes([None, None, Some(Q4K)], Q8_0);
    let expected = [
        2048 * 512 * 2,
        2048 * 512 * 2,
        8192 * (2048 / 256) * 144,
        128 * 2048 * 2,
        512 * 2048 * 2,
        2048 * (4096 / 32) * 34,
    ];
    assert_eq!(sizes, expected);
    assert_eq!(w.norm_sizes(), [1024, 1024, 512, 512]);
}

#[test]
fn a_row_of_each_kind_is_its_blocks() {
    let kinds = [(Q4K, 256, 144), (Q5K, 256, 176), (Q6K, 256, 210), (Iq4Xs, 256, 136), (Q8_0, 32, 34)];
    for (kind, values, block) in kinds {
        assert_eq!((kind.block_values(), kind.block()), (values, block), "{kind:?}");
        assert_eq!(kind.row_bytes(2048), 2048 / values * block, "{kind:?}");
    }
}
