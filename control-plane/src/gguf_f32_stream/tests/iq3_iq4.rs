//! IQ3 and IQ4 streams: chunk spans, offsets, shape refusal, truncation and callback failure.

use super::super::*;
use std::io::Cursor;

#[test]
fn iq3_stream_spans_chunks_with_bounded_buffers() {
    let mut block = [0u8; iq3_s::BLOCK_BYTES];
    block[..2].copy_from_slice(&0x3c00u16.to_le_bytes());
    let source = block.repeat(257);
    let mut cursor = Cursor::new(&source);
    let mut chunks = Vec::new();
    let output_bytes = visit(&mut cursor, 0, 21, source.len() as u64, |raw, decoded| {
        assert!(raw.len() <= SOURCE_CHUNK_BYTES);
        assert!(decoded.len() <= 256 * iq3_s::BLOCK_ELEMENTS * 4);
        assert!(
            decoded
                .as_chunks::<4>()
                .0
                .iter()
                .all(|v| *v == 1f32.to_le_bytes())
        );
        chunks.push((raw.len(), decoded.len()));
        Ok(())
    })
    .unwrap();
    assert_eq!(chunks, [(SOURCE_CHUNK_BYTES, 262_144), (110, 1024)]);
    assert_eq!(output_bytes, 257 * 256 * 4);
    assert_truncated_iq3_source_is_refused(source);
}

/// `blocks` IQ4_NL blocks of edge-pattern scales behind `prefix` bytes and in front of a tail.
fn iq4_edge_source(blocks: usize, prefix: usize) -> Vec<u8> {
    let mut source = vec![0xa5; prefix];
    for block_index in 0..blocks {
        let mut block = [0u8; iq4_nl::BLOCK_BYTES];
        let scale: u16 = [0x0001, 0x03ff, 0x0400, 0x3800, 0xbc00, 0x7bff][block_index % 6];
        block[..2].copy_from_slice(&scale.to_le_bytes());
        for (position, byte) in block[2..].iter_mut().enumerate() {
            *byte = (block_index + position * 17) as u8;
        }
        source.extend_from_slice(&block);
    }
    source.extend_from_slice(&[0x5a; 31]);
    source
}

/// The reference decoder's little-endian F32 bytes of whole IQ4_NL blocks.
fn iq4_reference_bytes(raw: &[u8]) -> Vec<u8> {
    let mut reference = vec![0.0; raw.len() / iq4_nl::BLOCK_BYTES * iq4_nl::BLOCK_ELEMENTS];
    ggml_bridge::decode_into(20, raw, &mut reference).unwrap();
    reference
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect()
}

/// The stream delivers one full chunk and then the 257 remaining blocks.
fn assert_iq4_chunk_shapes(chunks: &[(usize, usize)], blocks_per_chunk: usize) {
    assert_eq!(
        chunks,
        [
            (
                blocks_per_chunk * iq4_nl::BLOCK_BYTES,
                blocks_per_chunk * iq4_nl::BLOCK_ELEMENTS * 4
            ),
            (257 * iq4_nl::BLOCK_BYTES, 257 * iq4_nl::BLOCK_ELEMENTS * 4),
        ]
    );
}

/// A chunk is bounded, block-aligned, equals the file bytes at its offset and decodes like the C reference.
fn assert_iq4_chunk(raw: &[u8], derived: &[u8], expected_raw: &[u8], blocks_per_chunk: usize) {
    assert!(raw.len() <= SOURCE_CHUNK_BYTES);
    assert!(raw.len().is_multiple_of(iq4_nl::BLOCK_BYTES));
    assert!(derived.len() <= blocks_per_chunk * iq4_nl::BLOCK_ELEMENTS * 4);
    assert_eq!(raw, expected_raw);
    assert_eq!(derived, iq4_reference_bytes(raw));
}

#[test]
fn iq4_stream_spans_chunks_with_exact_c_parity_and_source_offsets() {
    let blocks_per_chunk = SOURCE_CHUNK_BYTES / iq4_nl::BLOCK_BYTES;
    let blocks = blocks_per_chunk + 257;
    let prefix = 13;
    let source = iq4_edge_source(blocks, prefix);
    let source_bytes = blocks * iq4_nl::BLOCK_BYTES;
    let mut cursor = Cursor::new(&source);
    let mut consumed = 0;
    let mut chunks = Vec::new();
    let output_bytes = visit(
        &mut cursor,
        prefix as u64,
        20,
        source_bytes as u64,
        |raw, derived| {
            let expected_raw = &source[prefix + consumed..prefix + consumed + raw.len()];
            assert_iq4_chunk(raw, derived, expected_raw, blocks_per_chunk);
            consumed += raw.len();
            chunks.push((raw.len(), derived.len()));
            Ok(())
        },
    )
    .unwrap();
    assert_iq4_chunk_shapes(&chunks, blocks_per_chunk);
    assert_eq!(consumed, source_bytes);
    assert_eq!(output_bytes, (blocks * iq4_nl::BLOCK_ELEMENTS * 4) as u64);
    assert_eq!(cursor.position(), (prefix + source_bytes) as u64);
}

#[test]
fn iq4_stream_refuses_invalid_shapes_before_seek_or_callback() {
    for source_bytes in [0, 1, 17, 19, 37] {
        let mut cursor = Cursor::new([0u8; 64]);
        cursor.set_position(7);
        let mut calls = 0;
        let error = visit(&mut cursor, 13, 20, source_bytes, |_, _| {
            calls += 1;
            Ok(())
        })
        .unwrap_err();
        assert_eq!(error, "GGUF source tensor is empty or not block-aligned");
        assert_eq!(calls, 0);
        assert_eq!(cursor.position(), 7);
    }
}

#[test]
fn iq4_stream_truncation_never_delivers_an_incomplete_chunk() {
    let chunk_bytes = SOURCE_CHUNK_BYTES / iq4_nl::BLOCK_BYTES * iq4_nl::BLOCK_BYTES;
    for available in [
        iq4_nl::BLOCK_BYTES - 1,
        chunk_bytes + iq4_nl::BLOCK_BYTES - 1,
    ] {
        assert_truncated_iq4_is_refused(available, chunk_bytes);
    }
}

#[test]
fn iq4_stream_callback_failure_stops_without_reading_the_next_chunk() {
    let chunk_bytes = SOURCE_CHUNK_BYTES / iq4_nl::BLOCK_BYTES * iq4_nl::BLOCK_BYTES;
    for fail_on in [1, 2] {
        let mut cursor = Cursor::new(vec![0u8; chunk_bytes * 3]);
        let mut calls = 0;
        let error = visit(&mut cursor, 0, 20, (chunk_bytes * 3) as u64, |raw, _| {
            calls += 1;
            assert_eq!(raw.len(), chunk_bytes);
            if calls == fail_on {
                Err("owned callback failure".into())
            } else {
                Ok(())
            }
        })
        .unwrap_err();
        assert_eq!(error, "owned callback failure");
        assert_eq!(calls, fail_on);
        assert_eq!(cursor.position(), (chunk_bytes * fail_on) as u64);
    }
}

/// A non-finite reference stays NaN; an infinite one keeps its sign bit.
fn assert_iq4_words_match(derived: &[u8], reference: [f32; iq4_nl::BLOCK_ELEMENTS]) {
    for (word, reference) in derived.as_chunks::<4>().0.iter().zip(reference) {
        let actual = f32::from_le_bytes(*word);
        if reference.is_nan() {
            assert!(actual.is_nan());
        } else {
            assert!(reference.is_infinite());
            assert_eq!(actual.to_bits(), reference.to_bits());
        }
    }
    assert_eq!(derived.len(), iq4_nl::BLOCK_ELEMENTS * 4);
}

#[test]
fn iq4_stream_preserves_existing_nonfinite_classification_and_infinity_signs() {
    for scale in [0x7c00u16, 0xfc00, 0x7c01, 0x7fff, 0xfc01, 0xffff] {
        let mut source = AlignedSource([0u8; SOURCE_CHUNK_BYTES]);
        source.0[..2].copy_from_slice(&scale.to_le_bytes());
        for (position, byte) in source.0[2..iq4_nl::BLOCK_BYTES].iter_mut().enumerate() {
            *byte = ((position as u8) << 4) | (15 - position as u8);
        }
        let raw = &source.0[..iq4_nl::BLOCK_BYTES];
        let mut reference = [0.0; iq4_nl::BLOCK_ELEMENTS];
        ggml_bridge::decode_into(20, raw, &mut reference).unwrap();
        let mut calls = 0;
        let count = visit(
            &mut Cursor::new(raw),
            0,
            20,
            iq4_nl::BLOCK_BYTES as u64,
            |_, derived| {
                calls += 1;
                assert_iq4_words_match(derived, reference);
                Ok(())
            },
        )
        .unwrap();
        assert_eq!(calls, 1);
        assert_eq!(count, (iq4_nl::BLOCK_ELEMENTS * 4) as u64);
    }
}

/// A source one byte short of the 257 blocks it declares is refused.
fn assert_truncated_iq3_source_is_refused(mut source: Vec<u8>) {
    source.pop();
    assert!(
        visit(
            &mut Cursor::new(source),
            0,
            21,
            (257 * 110 - 1) as u64,
            |_, _| Ok(())
        )
        .is_err()
    );
}

/// Asking for one block more than `available` bytes holds fails; a full chunk is delivered only if it was complete.
fn assert_truncated_iq4_is_refused(available: usize, chunk_bytes: usize) {
    let requested = if available < chunk_bytes {
        iq4_nl::BLOCK_BYTES
    } else {
        chunk_bytes + iq4_nl::BLOCK_BYTES
    };
    let mut calls = 0;
    let result = visit(
        &mut Cursor::new(vec![0u8; available]),
        0,
        20,
        requested as u64,
        |raw, derived| {
            calls += 1;
            assert_eq!(raw.len(), chunk_bytes);
            assert_eq!(
                derived.len(),
                chunk_bytes / iq4_nl::BLOCK_BYTES * iq4_nl::BLOCK_ELEMENTS * 4
            );
            Ok(())
        },
    );
    assert!(result.is_err());
    assert_eq!(calls, usize::from(available >= chunk_bytes));
}
