//! The GDN widths of each kernel set: Flash-Next keeps the literals the prompt device launched with.

use super::GdnWidths;
use leleka_model_profile::{FLASH_NEXT, QWEN4_35B};

#[test]
fn flash_next_widths_are_the_literals_they_replace() {
    let w = GdnWidths::of(FLASH_NEXT.geometry.dims());
    assert_eq!((w.n, w.heads, w.state, w.conv, w.value, w.key_heads), (2560, 48, 128, 10_240, 6144, 16));
    assert_eq!((w.history_words(), w.history_words() * 4), (30_720, 122_880));
    assert_eq!(w.state_words(), 128 * 48 * 128);
    assert_eq!(w.scratch_bytes(), 52_428_800);
    assert_eq!((w.conv_tiles(), w.conv_blocks(), w.ab_width(), w.l2_heads()), (40, 80, 96, 32));
    assert_eq!((w.recurrence_blocks(), w.recurrence_key_blocks()), (192, 64));
}

#[test]
fn qwen4_widths_follow_its_value_heads_and_conv_channels() {
    let w = GdnWidths::of(QWEN4_35B.geometry.dims());
    assert_eq!((w.n, w.heads, w.state, w.conv, w.value, w.key_heads), (2048, 32, 128, 8192, 4096, 16));
    assert_eq!(w.history_words() * 4, 98_304);
    assert_eq!(w.state_words(), 128 * 32 * 128);
    assert_eq!(w.scratch_bytes(), 8192 * 2048 * 2);
    assert_eq!((w.conv_tiles(), w.conv_blocks(), w.ab_width(), w.l2_heads()), (32, 64, 64, 32));
    assert_eq!((w.recurrence_blocks(), w.recurrence_key_blocks()), (128, 64));
}
