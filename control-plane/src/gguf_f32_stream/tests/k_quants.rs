//! Q4_K and Q5_K streams.

use super::common::{EDGE_HALVES, check_block_matches_oracle, check_bounded_c_stream_contract};

/// A block with two edge-pattern half-precision scales followed by position-dependent bytes.
fn edge_block(_kind: u32, number: usize, bytes: usize) -> Vec<u8> {
    let mut block = vec![0u8; bytes];
    block[..2].copy_from_slice(&EDGE_HALVES[number % EDGE_HALVES.len()].to_le_bytes());
    block[2..4].copy_from_slice(&EDGE_HALVES[(number * 7 + 3) % EDGE_HALVES.len()].to_le_bytes());
    for (position, byte) in block[4..].iter_mut().enumerate() {
        *byte = (number * 17 + position * 29) as u8;
    }
    block
}

#[test]
fn q4_q5_k_streams_preserve_bounded_c_bytes_offsets_receipts_and_failure_semantics() {
    check_bounded_c_stream_contract([12, 13], edge_block);
}

/// A block with the given scale roles; `zero_fields` leaves the packed fields zero.
fn scale_role_block(bytes: usize, d: u16, dmin: u16, zero_fields: bool) -> Vec<u8> {
    let mut block = vec![0u8; bytes];
    block[..2].copy_from_slice(&d.to_le_bytes());
    block[2..4].copy_from_slice(&dmin.to_le_bytes());
    if !zero_fields {
        for (position, byte) in block[4..].iter_mut().enumerate() {
            *byte = (position * 29 + 17) as u8;
        }
    }
    block
}

#[test]
fn q4_q5_k_streams_preserve_both_nonfinite_scale_roles_and_zero_packed_fields() {
    let scales = [
        0x0000u16, 0x8000, 0x3c00, 0xbc00, 0x7c00, 0xfc00, 0x7c01, 0xfc01, 0x7e00, 0xfe00,
    ];
    for kind in [12, 13] {
        let bytes = crate::gguf::block_geometry(kind).unwrap().1 as usize;
        for d in scales {
            for dmin in scales {
                for zero_fields in [false, true] {
                    check_block_matches_oracle(
                        kind,
                        &scale_role_block(bytes, d, dmin, zero_fields),
                    );
                }
            }
        }
    }
}
