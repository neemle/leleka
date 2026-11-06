//! Q6_K and Q2_K streams.

use super::super::*;
use std::io::Cursor;

#[test]
fn q6_q2_streams_preserve_bounded_c_bytes_offsets_receipts_and_failure_semantics() {
    let edges = [
        0x0000u16, 0x8000, 0x0001, 0x83ff, 0x0400, 0x3555, 0xbc00, 0x7bff,
    ];
    for kind in [14, 42] {
        let (elements, bytes) = gguf::block_geometry(kind).unwrap();
        let bytes = bytes as usize;
        let per_chunk = SOURCE_CHUNK_BYTES / bytes;
        let blocks = per_chunk + 17;
        let prefix = 11;
        let mut source = vec![0xa5; prefix];
        for number in 0..blocks {
            let mut block = vec![0u8; bytes];
            for (position, byte) in block.iter_mut().enumerate() {
                *byte = (number * 17 + position * 29) as u8;
            }
            let header = if kind == 14 { 208 } else { 0 };
            block[header..header + 2].copy_from_slice(&edges[number % edges.len()].to_le_bytes());
            source.extend_from_slice(&block);
        }
        let requested = blocks * bytes;
        source.extend_from_slice(&[0x5a; 19]);
        let mut cursor = Cursor::new(&source);
        let mut consumed = 0;
        let mut chunks = Vec::new();
        let receipt = visit(
            &mut cursor,
            prefix as u64,
            kind,
            requested as u64,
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
        assert_eq!(consumed, requested);
        assert_eq!(receipt, blocks as u64 * elements * 4);
        assert_eq!(cursor.position(), (prefix + requested) as u64);
        for malformed in [0, 1, bytes - 1, bytes + 1] {
            let mut cursor = Cursor::new(&source);
            cursor.set_position(7);
            let mut calls = 0;
            assert!(
                visit(
                    &mut cursor,
                    prefix as u64,
                    kind,
                    malformed as u64,
                    |_, _| {
                        calls += 1;
                        Ok(())
                    }
                )
                .is_err()
            );
            assert_eq!(calls, 0);
            assert_eq!(cursor.position(), 7);
        }
        for delivered in [0, 1] {
            let available = delivered * per_chunk * bytes + bytes - 1;
            let required = delivered * per_chunk * bytes + bytes;
            let mut calls = 0;
            assert!(
                visit(
                    &mut Cursor::new(&source[..prefix + available]),
                    prefix as u64,
                    kind,
                    required as u64,
                    |raw, derived| {
                        calls += 1;
                        assert_eq!(raw.len(), per_chunk * bytes);
                        assert_eq!(derived.len(), per_chunk * elements as usize * 4);
                        Ok(())
                    }
                )
                .is_err()
            );
            assert_eq!(calls, delivered);
        }
        for fail_on in [1, 2] {
            let mut cursor = Cursor::new(&source);
            let mut calls = 0;
            let error = visit(
                &mut cursor,
                prefix as u64,
                kind,
                requested as u64,
                |_, _| {
                    calls += 1;
                    if calls == fail_on {
                        Err("owned callback abort".into())
                    } else {
                        Ok(())
                    }
                },
            )
            .unwrap_err();
            assert_eq!(error, "owned callback abort");
            assert_eq!(calls, fail_on);
            assert_eq!(
                cursor.position(),
                (prefix
                    + if fail_on == 1 {
                        per_chunk * bytes
                    } else {
                        requested
                    }) as u64
            );
        }
    }
}

#[test]
fn q6_q2_streams_preserve_nonfinite_headers_and_zero_factors() {
    for kind in [14, 42] {
        let (elements, bytes) = gguf::block_geometry(kind).unwrap();
        for bits in [
            0x0000u16, 0x8000, 0x7c00, 0xfc00, 0x7c01, 0xfc01, 0x7e00, 0xfe00,
        ] {
            for variant in 0..3 {
                let mut block = vec![0u8; bytes as usize];
                for (position, byte) in block.iter_mut().enumerate() {
                    *byte = (position * 29 + 17) as u8;
                }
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
                let header = if kind == 14 { 208 } else { 0 };
                block[header..header + 2].copy_from_slice(&bits.to_le_bytes());
                let mut oracle = vec![0.0; elements as usize];
                ggml_bridge::decode_into(kind, &block, &mut oracle).unwrap();
                let mut calls = 0;
                let receipt = visit(&mut Cursor::new(&block), 0, kind, bytes, |raw, derived| {
                    assert_eq!(raw, block);
                    assert_eq!(derived.len(), elements as usize * 4);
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
}
