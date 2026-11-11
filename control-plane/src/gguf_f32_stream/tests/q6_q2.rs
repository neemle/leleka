//! Q6_K and Q2_K streams.

use super::common::{EDGE_HALVES, check_block_matches_oracle, check_bounded_c_stream_contract};

/// A block of position-dependent bytes whose half-precision header is an edge pattern.
fn edge_block(kind: u32, number: usize, bytes: usize) -> Vec<u8> {
    let mut block = vec![0u8; bytes];
    for (position, byte) in block.iter_mut().enumerate() {
        *byte = (number * 17 + position * 29) as u8;
    }
    let header = if kind == 14 { 208 } else { 0 };
    block[header..header + 2]
        .copy_from_slice(&EDGE_HALVES[number % EDGE_HALVES.len()].to_le_bytes());
    block
}

#[test]
fn q6_q2_streams_preserve_bounded_c_bytes_offsets_receipts_and_failure_semantics() {
    check_bounded_c_stream_contract([14, 42], edge_block);
}

/// Zeroes or fills the packed fields of a Q6_K or Q2_K block according to `variant`.
fn vary_packed_fields(kind: u32, variant: usize, block: &mut [u8]) {
    if kind == 14 {
        if variant == 1 {
            block[192..208].fill(0);
        }
        if variant == 2 {
            block[..128].fill(0);
            block[128..192].fill(0xaa);
        }
    } else if variant != 0 {
        block[2..].fill(if variant == 1 { 0x55 } else { 0 });
    }
}

#[test]
fn q6_q2_streams_preserve_nonfinite_headers_and_zero_factors() {
    for kind in [14, 42] {
        let bytes = crate::gguf::block_geometry(kind).unwrap().1;
        for bits in [
            0x0000u16, 0x8000, 0x7c00, 0xfc00, 0x7c01, 0xfc01, 0x7e00, 0xfe00,
        ] {
            for variant in 0..3 {
                let mut block = vec![0u8; bytes as usize];
                for (position, byte) in block.iter_mut().enumerate() {
                    *byte = (position * 29 + 17) as u8;
                }
                vary_packed_fields(kind, variant, &mut block);
                let header = if kind == 14 { 208 } else { 0 };
                block[header..header + 2].copy_from_slice(&bits.to_le_bytes());
                check_block_matches_oracle(kind, &block);
            }
        }
    }
}
