//! The native batch workspace sizes: Flash-Next keeps the literal sizes it always had, Qwen4 gets its own.

use super::{buffer_sizes, total_bytes};
use crate::qsa_prompt_index::QsaWidths;
use leleka_model_profile::{FLASH_NEXT, QWEN4_35B};

fn old_flash_sizes(capacity: usize) -> [usize; 8] {
    [
        67108864,
        capacity * 6144 * 4,
        capacity * 6144 * 4,
        capacity * 6144 * 2,
        capacity * 2560 * 2,
        capacity * 2560 * 2,
        capacity * 12288 * 4,
        12,
    ]
}

#[test]
fn flash_next_sizes_are_the_literal_sizes_at_every_capacity() {
    let m = QsaWidths::of(FLASH_NEXT.geometry.dims());
    for capacity in [1, 7, 64, 513, 8192] {
        assert_eq!(buffer_sizes(m, capacity), Some(old_flash_sizes(capacity)), "capacity {capacity}");
    }
    // the constant the root exports is the capacity-64 total
    assert_eq!(total_bytes(m, 64), Some(crate::QSA_NATIVE_BATCH_BYTES));
}

#[test]
fn qwen4_sizes_follow_its_widths_and_hold_every_projection() {
    let m = QsaWidths::of(QWEN4_35B.geometry.dims());
    for capacity in [1, 7, 64, 513] {
        let s = buffer_sizes(m, capacity).unwrap();
        assert_eq!(s[1], capacity * 4096 * 4, "activations hold the Out input");
        assert_eq!(s[2], capacity * 4096 * 4, "gates");
        assert_eq!(s[3], capacity * 4096 * 2, "packed F16 rows");
        assert_eq!(s[4], capacity * 2048 * 2);
        assert_eq!(s[5], capacity * 2048 * 2);
        assert_eq!(s[6], capacity * 8192 * 4, "the output holds the gated query");
        assert_eq!(s[7], 12);
        // the dequantized scratch holds the widest matrix: Q (8192 x 2048) as F16
        assert!(s[0] >= 8192 * 2048 * 2 && s[0] >= 2048 * 4096 * 2);
    }
}

#[test]
fn an_overflowing_capacity_is_refused() {
    let m = QsaWidths::of(QWEN4_35B.geometry.dims());
    assert_eq!(buffer_sizes(m, usize::MAX / 2), None);
}
