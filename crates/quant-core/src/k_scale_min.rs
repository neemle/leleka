//! Crate-private Q4_K/Q5_K six-bit scale/minimum unpacking. Mirrors
//! `get_scale_min_k4` at llama.cpp 3cf03257f219afbe7334045ff7c6a06ac68c627d.
//! Original GGML source is MIT licensed; see ../LICENSE-GGML.

/// `subblock` is one of the eight 32-element subblocks in a complete K block.
pub(crate) fn scale_min(scales: &[u8; 12], subblock: usize) -> (u8, u8) {
    if subblock < 4 {
        (scales[subblock] & 63, scales[subblock + 4] & 63)
    } else {
        (
            (scales[subblock + 4] & 15) | ((scales[subblock - 4] >> 6) << 4),
            (scales[subblock + 4] >> 4) | ((scales[subblock] >> 6) << 4),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::scale_min;

    #[test]
    fn independent_packed_bytes_cover_both_scale_minimum_branches() {
        let packed = [
            0x41, 0x82, 0xc3, 0x04, 0x45, 0x86, 0xc7, 0x08, 0x21, 0x43, 0x65, 0x87,
        ];
        let expected = [
            (1, 5),
            (2, 6),
            (3, 7),
            (4, 8),
            (17, 18),
            (35, 36),
            (53, 54),
            (7, 8),
        ];
        for (subblock, pair) in expected.into_iter().enumerate() {
            assert_eq!(scale_min(&packed, subblock), pair);
        }
        for subblock in 0..8 {
            assert_eq!(scale_min(&[0; 12], subblock), (0, 0));
            assert_eq!(scale_min(&[255; 12], subblock), (63, 63));
        }
    }
}
