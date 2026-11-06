//! Q8_0 and IQ4_XS streams, and one block of every target quant type.

use super::super::*;
use std::io::Cursor;

#[test]
fn q8_and_iq4xs_streams_preserve_bounded_c_bytes_offsets_and_receipts() {
    for kind in [8, 23] {
        let (elements, bytes) = gguf::block_geometry(kind).unwrap();
        let bytes = bytes as usize;
        let per_chunk = SOURCE_CHUNK_BYTES / bytes;
        let blocks = per_chunk + 17;
        let prefix = 11;
        let mut source = vec![0xa5; prefix];
        for number in 0..blocks {
            let mut block = vec![0u8; bytes];
            let scale: u16 = [0, 0x8000, 1, 0x83ff, 0x0400, 0x3800, 0xbc00, 0x7bff][number % 8];
            block[..2].copy_from_slice(&scale.to_le_bytes());
            for (position, byte) in block[2..].iter_mut().enumerate() {
                *byte = (number * 17 + position * 29) as u8;
            }
            source.extend_from_slice(&block);
        }
        let source_bytes = blocks * bytes;
        source.extend_from_slice(&[0x5a; 19]);
        let mut cursor = Cursor::new(&source);
        let mut consumed = 0;
        let mut chunks = Vec::new();
        let receipt = visit(
            &mut cursor,
            prefix as u64,
            kind,
            source_bytes as u64,
            |raw, derived| {
                assert!(raw.len() <= SOURCE_CHUNK_BYTES);
                assert_eq!(
                    raw,
                    &source[prefix + consumed..prefix + consumed + raw.len()]
                );
                let mut oracle = vec![0.0; raw.len() / bytes * elements as usize];
                ggml_bridge::decode_into(kind, raw, &mut oracle).unwrap();
                let expected: Vec<u8> = oracle
                    .iter()
                    .flat_map(|value| value.to_le_bytes())
                    .collect();
                assert_eq!(derived, expected, "kind {kind}");
                assert!(derived.len() <= per_chunk * elements as usize * 4);
                chunks.push((raw.len(), derived.len()));
                consumed += raw.len();
                Ok(())
            },
        )
        .unwrap();
        assert_eq!(
            chunks,
            [
                (per_chunk * bytes, per_chunk * elements as usize * 4),
                (17 * bytes, 17 * elements as usize * 4)
            ]
        );
        assert_eq!(consumed, source_bytes);
        assert_eq!(receipt, blocks as u64 * elements * 4);
        assert_eq!(cursor.position(), (prefix + source_bytes) as u64);
        let mut calls = 0;
        assert!(
            visit(
                &mut Cursor::new(&source),
                prefix as u64,
                kind,
                source_bytes as u64 - 1,
                |_, _| {
                    calls += 1;
                    Ok(())
                }
            )
            .is_err()
        );
        assert_eq!(calls, 0);
        let mut truncated = Cursor::new(&source[..prefix + bytes - 1]);
        assert!(
            visit(&mut truncated, prefix as u64, kind, bytes as u64, |_, _| {
                calls += 1;
                Ok(())
            })
            .is_err()
        );
        assert_eq!(calls, 0);
        let mut cursor = Cursor::new(&source);
        let error = visit(
            &mut cursor,
            prefix as u64,
            kind,
            source_bytes as u64,
            |_, _| {
                calls += 1;
                Err("owned callback abort".into())
            },
        )
        .unwrap_err();
        assert_eq!(error, "owned callback abort");
        assert_eq!(calls, 1);
        assert_eq!(cursor.position(), (prefix + per_chunk * bytes) as u64);
    }
}

#[test]
fn q8_and_iq4xs_streams_preserve_nonfinite_classification_and_infinity_bits() {
    for kind in [8, 23] {
        let (elements, bytes) = gguf::block_geometry(kind).unwrap();
        for scale in [0x7c00u16, 0xfc00, 0x7c01, 0xfc01, 0x7e00, 0xfe00] {
            let mut block = vec![0u8; bytes as usize];
            block[..2].copy_from_slice(&scale.to_le_bytes());
            for (position, byte) in block[2..].iter_mut().enumerate() {
                *byte = (position * 29) as u8;
            }
            let mut oracle = vec![0.0; elements as usize];
            ggml_bridge::decode_into(kind, &block, &mut oracle).unwrap();
            let mut calls = 0;
            let receipt = visit(&mut Cursor::new(&block), 0, kind, bytes, |raw, derived| {
                assert_eq!(raw, block);
                for (actual, reference) in derived.as_chunks::<4>().0.iter().zip(&oracle) {
                    let actual = f32::from_le_bytes(*actual);
                    if reference.is_nan() {
                        assert!(actual.is_nan());
                    } else {
                        assert_eq!(actual.to_bits(), reference.to_bits());
                    }
                }
                calls += 1;
                Ok(())
            })
            .unwrap();
            assert_eq!(calls, 1);
            assert_eq!(receipt, elements * 4);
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
