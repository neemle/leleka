//! IQ2_S and IQ3_XXS streams.

use super::common::{EDGE_HALVES, check_block_matches_oracle, check_bounded_c_stream_contract};

/// A block of position-dependent bytes whose half-precision header is an edge pattern.
fn edge_block(_kind: u32, number: usize, bytes: usize) -> Vec<u8> {
    let mut block = vec![0u8; bytes];
    for (position, byte) in block.iter_mut().enumerate() {
        *byte = (number * 17 + position * 29) as u8;
    }
    block[..2].copy_from_slice(&EDGE_HALVES[number % EDGE_HALVES.len()].to_le_bytes());
    block
}

#[test]
fn iq2s_iq3xxs_streams_preserve_bounded_c_bytes_offsets_receipts_and_failure_semantics() {
    check_bounded_c_stream_contract([22, 18], edge_block);
}

/// A block with the given header; `zero_fields` leaves the packed fields zero.
fn header_block(bytes: usize, bits: u16, zero_fields: bool) -> Vec<u8> {
    let mut block = vec![0; bytes];
    if !zero_fields {
        for (field, byte) in block[2..].iter_mut().enumerate() {
            *byte = (field * 29 + 17) as u8;
        }
    }
    block[..2].copy_from_slice(&bits.to_le_bytes());
    block
}

#[test]
fn iq2s_iq3xxs_streams_preserve_nonfinite_signed_zero_and_zero_packed_fields() {
    for kind in [22, 18] {
        let bytes = crate::gguf::block_geometry(kind).unwrap().1 as usize;
        for bits in [
            0x0000u16, 0x8000, 0x7c00, 0xfc00, 0x7c01, 0xfc01, 0x7e00, 0xfe00,
        ] {
            for zero_fields in [false, true] {
                check_block_matches_oracle(kind, &header_block(bytes, bits, zero_fields));
            }
        }
    }
}
