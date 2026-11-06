//! Q8_0 and IQ4_XS streams, and one block of every target quant type.

use super::super::*;
use super::common::{PREFIX, Stream, check_block_matches_oracle, check_full_stream};
use std::io::Cursor;

/// A block with an edge-pattern half-precision scale followed by position-dependent bytes.
fn scaled_block(_kind: u32, number: usize, bytes: usize) -> Vec<u8> {
    let mut block = vec![0u8; bytes];
    let scale: u16 = [0, 0x8000, 1, 0x83ff, 0x0400, 0x3800, 0xbc00, 0x7bff][number % 8];
    block[..2].copy_from_slice(&scale.to_le_bytes());
    for (position, byte) in block[2..].iter_mut().enumerate() {
        *byte = (number * 17 + position * 29) as u8;
    }
    block
}

/// A size one byte short of the tensor is refused before any chunk is delivered.
fn check_short_size_refused(stream: &Stream) {
    let mut calls = 0;
    let result = visit(
        &mut Cursor::new(&stream.source),
        PREFIX as u64,
        stream.kind,
        stream.requested() as u64 - 1,
        |_, _| {
            calls += 1;
            Ok(())
        },
    );
    assert!(result.is_err());
    assert_eq!(calls, 0);
}

/// A source shorter than one block is refused before any chunk is delivered.
fn check_short_source_refused(stream: &Stream) {
    let mut calls = 0;
    let mut truncated = Cursor::new(&stream.source[..PREFIX + stream.bytes - 1]);
    let result = visit(
        &mut truncated,
        PREFIX as u64,
        stream.kind,
        stream.bytes as u64,
        |_, _| {
            calls += 1;
            Ok(())
        },
    );
    assert!(result.is_err());
    assert_eq!(calls, 0);
}

/// An aborting callback stops the stream after the first chunk with its own error.
fn check_first_chunk_abort(stream: &Stream) {
    let mut calls = 0;
    let mut cursor = Cursor::new(&stream.source);
    let result = visit(
        &mut cursor,
        PREFIX as u64,
        stream.kind,
        stream.requested() as u64,
        |_, _| {
            calls += 1;
            Err("owned callback abort".into())
        },
    );
    assert_eq!(result.unwrap_err(), "owned callback abort");
    assert_eq!(calls, 1);
    assert_eq!(
        cursor.position(),
        (PREFIX + stream.per_chunk * stream.bytes) as u64
    );
}

#[test]
fn q8_and_iq4xs_streams_preserve_bounded_c_bytes_offsets_and_receipts() {
    for kind in [8, 23] {
        let stream = Stream::new(kind, &scaled_block);
        check_full_stream(&stream);
        check_short_size_refused(&stream);
        check_short_source_refused(&stream);
        check_first_chunk_abort(&stream);
    }
}

#[test]
fn q8_and_iq4xs_streams_preserve_nonfinite_classification_and_infinity_bits() {
    for kind in [8, 23] {
        let bytes = gguf::block_geometry(kind).unwrap().1;
        for scale in [0x7c00u16, 0xfc00, 0x7c01, 0xfc01, 0x7e00, 0xfe00] {
            let mut block = vec![0u8; bytes as usize];
            block[..2].copy_from_slice(&scale.to_le_bytes());
            for (position, byte) in block[2..].iter_mut().enumerate() {
                *byte = (position * 29) as u8;
            }
            check_block_matches_oracle(kind, &block);
        }
    }
}

#[test]
fn actual_target_quant_types_decode_one_block_each() {
    for kind in [8, 12, 13, 14, 18, 20, 21, 22, 23, 42] {
        let (elements, bytes) = gguf::block_geometry(kind).unwrap();
        let source = vec![0u8; bytes as usize];
        let mut output = Vec::new();
        let count = visit(&mut Cursor::new(&source), 0, kind, bytes, |raw, derived| {
            assert_eq!(raw.len() as u64, bytes);
            output.extend_from_slice(derived);
            Ok(())
        })
        .unwrap();
        assert_eq!(count, elements * 4, "kind {kind}");
        assert_eq!(output.len() as u64, elements * 4, "kind {kind}");
        assert!(
            output
                .as_chunks::<4>()
                .0
                .iter()
                .all(|word| f32::from_le_bytes(*word).is_finite()),
            "kind {kind}"
        );
    }
}
