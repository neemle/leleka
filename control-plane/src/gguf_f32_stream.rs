//! Bounded GGUF tensor decoding for native preparation. The callback receives
//! source bytes and the corresponding little-endian virtual F32 bytes.

use std::io::{Read, Seek, SeekFrom};

use leleka_quant_core::{iq2_s, iq3_xxs, iq4_nl, iq4_xs, q2_0, q4_k, q5_k, q6_k, q8_0};

use crate::{ggml_bridge, gguf, iq3_s, kar_codec};

pub const SOURCE_CHUNK_BYTES: usize = 256 * iq3_s::BLOCK_BYTES;

#[repr(align(16))]
struct AlignedSource([u8; SOURCE_CHUNK_BYTES]);

pub fn visit<R, F>(
    reader: &mut R,
    absolute_offset: u64,
    source_kind: u32,
    source_bytes: u64,
    mut callback: F,
) -> Result<u64, String>
where
    R: Read + Seek,
    F: FnMut(&[u8], &[u8]) -> Result<(), String>,
{
    let (block_elements, block_bytes) = gguf::block_geometry(source_kind)
        .ok_or_else(|| format!("unsupported GGUF source kind {source_kind}"))?;
    let rust_geometry = match source_kind {
        8 => Some((q8_0::BLOCK_ELEMENTS, q8_0::BLOCK_BYTES, "Q8_0")),
        12 => Some((q4_k::BLOCK_ELEMENTS, q4_k::BLOCK_BYTES, "Q4_K")),
        13 => Some((q5_k::BLOCK_ELEMENTS, q5_k::BLOCK_BYTES, "Q5_K")),
        14 => Some((q6_k::BLOCK_ELEMENTS, q6_k::BLOCK_BYTES, "Q6_K")),
        42 => Some((q2_0::BLOCK_ELEMENTS, q2_0::BLOCK_BYTES, "Q2_0")),
        18 => Some((iq3_xxs::BLOCK_ELEMENTS, iq3_xxs::BLOCK_BYTES, "IQ3_XXS")),
        22 => Some((iq2_s::BLOCK_ELEMENTS, iq2_s::BLOCK_BYTES, "IQ2_S")),
        20 => Some((iq4_nl::BLOCK_ELEMENTS, iq4_nl::BLOCK_BYTES, "IQ4_NL")),
        23 => Some((iq4_xs::BLOCK_ELEMENTS, iq4_xs::BLOCK_BYTES, "IQ4_XS")),
        _ => None,
    };
    if let Some((elements, bytes, format)) = rust_geometry
        && (block_elements != elements as u64 || block_bytes != bytes as u64)
    {
        return Err(format!(
            "{format} decoder geometry differs from GGUF source kind {source_kind}"
        ));
    }
    let block_bytes = usize::try_from(block_bytes).map_err(|_| "GGUF block is too large")?;
    if block_bytes > SOURCE_CHUNK_BYTES {
        return Err("GGUF block exceeds bounded source chunk".into());
    }
    if source_bytes == 0 || !source_bytes.is_multiple_of(block_bytes as u64) {
        return Err("GGUF source tensor is empty or not block-aligned".into());
    }
    reader
        .seek(SeekFrom::Start(absolute_offset))
        .map_err(|error| error.to_string())?;
    let mut raw = Box::new(AlignedSource([0u8; SOURCE_CHUNK_BYTES]));
    let mut derived = Vec::with_capacity(512 * 1024);
    let mut decoded = Vec::<f32>::new();
    let mut remaining = source_bytes;
    let mut derived_bytes = 0u64;
    while remaining != 0 {
        let chunk_bytes = SOURCE_CHUNK_BYTES / block_bytes * block_bytes;
        let count = remaining.min(chunk_bytes as u64) as usize;
        reader
            .read_exact(&mut raw.0[..count])
            .map_err(|error| error.to_string())?;
        let source = &raw.0[..count];
        derived.clear();
        match source_kind {
            0 => callback(source, source)?,
            1 | 30 => {
                for pair in source.as_chunks::<2>().0 {
                    let bits = u16::from_le_bytes(*pair);
                    let value = if source_kind == 1 {
                        kar_codec::f16_bits_to_f32(bits)
                    } else {
                        f32::from_bits(u32::from(bits) << 16)
                    };
                    derived.extend_from_slice(&value.to_le_bytes());
                }
                callback(source, &derived)?;
            }
            8 => {
                for block in source.as_chunks::<{ q8_0::BLOCK_BYTES }>().0 {
                    for value in q8_0::decode_block(block)? {
                        derived.extend_from_slice(&value.to_le_bytes());
                    }
                }
                callback(source, &derived)?;
            }
            12 => {
                for block in source.as_chunks::<{ q4_k::BLOCK_BYTES }>().0 {
                    for value in q4_k::decode_block(block)? {
                        derived.extend_from_slice(&value.to_le_bytes());
                    }
                }
                callback(source, &derived)?;
            }
            13 => {
                for block in source.as_chunks::<{ q5_k::BLOCK_BYTES }>().0 {
                    for value in q5_k::decode_block(block)? {
                        derived.extend_from_slice(&value.to_le_bytes());
                    }
                }
                callback(source, &derived)?;
            }
            14 => {
                for block in source.as_chunks::<{ q6_k::BLOCK_BYTES }>().0 {
                    for value in q6_k::decode_block(block)? {
                        derived.extend_from_slice(&value.to_le_bytes());
                    }
                }
                callback(source, &derived)?;
            }
            42 => {
                for block in source.as_chunks::<{ q2_0::BLOCK_BYTES }>().0 {
                    for value in q2_0::decode_block(block)? {
                        derived.extend_from_slice(&value.to_le_bytes());
                    }
                }
                callback(source, &derived)?;
            }
            18 => {
                for block in source.as_chunks::<{ iq3_xxs::BLOCK_BYTES }>().0 {
                    for value in iq3_xxs::decode_block(block)? {
                        derived.extend_from_slice(&value.to_le_bytes());
                    }
                }
                callback(source, &derived)?;
            }
            22 => {
                for block in source.as_chunks::<{ iq2_s::BLOCK_BYTES }>().0 {
                    for value in iq2_s::decode_block(block)? {
                        derived.extend_from_slice(&value.to_le_bytes());
                    }
                }
                callback(source, &derived)?;
            }
            20 => {
                for block in source.as_chunks::<{ iq4_nl::BLOCK_BYTES }>().0 {
                    for value in iq4_nl::decode_block(block)? {
                        derived.extend_from_slice(&value.to_le_bytes());
                    }
                }
                callback(source, &derived)?;
            }
            21 => {
                for block in source.as_chunks::<{ iq3_s::BLOCK_BYTES }>().0 {
                    for value in iq3_s::decode_block(block)? {
                        derived.extend_from_slice(&value.to_le_bytes());
                    }
                }
                callback(source, &derived)?;
            }
            23 => {
                for block in source.as_chunks::<{ iq4_xs::BLOCK_BYTES }>().0 {
                    for value in iq4_xs::decode_block(block)? {
                        derived.extend_from_slice(&value.to_le_bytes());
                    }
                }
                callback(source, &derived)?;
            }
            _ => {
                let values = (count / block_bytes)
                    .checked_mul(block_elements as usize)
                    .ok_or("GGUF decoded chunk size overflow")?;
                decoded.resize(values, 0.0);
                ggml_bridge::decode_into(source_kind, source, &mut decoded[..values])?;
                for value in &decoded[..values] {
                    derived.extend_from_slice(&value.to_le_bytes());
                }
                callback(source, &derived)?;
            }
        }
        let output_count = if source_kind == 0 {
            count
        } else {
            derived.len()
        };
        derived_bytes = derived_bytes
            .checked_add(output_count as u64)
            .ok_or("GGUF derived F32 byte count overflow")?;
        remaining -= count as u64;
    }
    Ok(derived_bytes)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    #[test]
    fn iq3_stream_spans_chunks_with_bounded_buffers() {
        let mut block = [0u8; iq3_s::BLOCK_BYTES];
        block[..2].copy_from_slice(&0x3c00u16.to_le_bytes());
        let mut source = block.repeat(257);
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

    #[test]
    fn iq4_stream_spans_chunks_with_exact_c_parity_and_source_offsets() {
        let blocks_per_chunk = SOURCE_CHUNK_BYTES / iq4_nl::BLOCK_BYTES;
        let blocks = blocks_per_chunk + 257;
        let prefix = 13;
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
        let source_bytes = blocks * iq4_nl::BLOCK_BYTES;
        source.extend_from_slice(&[0x5a; 31]);
        let mut cursor = Cursor::new(&source);
        let mut consumed = 0;
        let mut chunks = Vec::new();
        let output_bytes = visit(
            &mut cursor,
            prefix as u64,
            20,
            source_bytes as u64,
            |raw, derived| {
                assert!(raw.len() <= SOURCE_CHUNK_BYTES);
                assert!(raw.len().is_multiple_of(iq4_nl::BLOCK_BYTES));
                assert!(derived.len() <= blocks_per_chunk * iq4_nl::BLOCK_ELEMENTS * 4);
                assert_eq!(
                    raw,
                    &source[prefix + consumed..prefix + consumed + raw.len()]
                );
                let mut reference =
                    vec![0.0; raw.len() / iq4_nl::BLOCK_BYTES * iq4_nl::BLOCK_ELEMENTS];
                ggml_bridge::decode_into(20, raw, &mut reference).unwrap();
                let reference_bytes: Vec<u8> = reference
                    .iter()
                    .flat_map(|value| value.to_le_bytes())
                    .collect();
                assert_eq!(derived, reference_bytes);
                consumed += raw.len();
                chunks.push((raw.len(), derived.len()));
                Ok(())
            },
        )
        .unwrap();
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
                    Ok(())
                },
            )
            .unwrap();
            assert_eq!(calls, 1);
            assert_eq!(count, (iq4_nl::BLOCK_ELEMENTS * 4) as u64);
        }
    }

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

    #[test]
    fn q4_q5_k_streams_preserve_bounded_c_bytes_offsets_receipts_and_failure_semantics() {
        let edges = [
            0x0000u16, 0x8000, 0x0001, 0x83ff, 0x0400, 0x3555, 0xbc00, 0x7bff,
        ];
        for kind in [12, 13] {
            let (elements, bytes) = gguf::block_geometry(kind).unwrap();
            let bytes = bytes as usize;
            let per_chunk = SOURCE_CHUNK_BYTES / bytes;
            let blocks = per_chunk + 17;
            let prefix = 11;
            let mut source = vec![0xa5; prefix];
            for number in 0..blocks {
                let mut block = vec![0u8; bytes];
                block[..2].copy_from_slice(&edges[number % edges.len()].to_le_bytes());
                block[2..4].copy_from_slice(&edges[(number * 7 + 3) % edges.len()].to_le_bytes());
                for (position, byte) in block[4..].iter_mut().enumerate() {
                    *byte = (number * 17 + position * 29) as u8;
                }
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
    fn q4_q5_k_streams_preserve_both_nonfinite_scale_roles_and_zero_packed_fields() {
        let scales = [
            0x0000u16, 0x8000, 0x3c00, 0xbc00, 0x7c00, 0xfc00, 0x7c01, 0xfc01, 0x7e00, 0xfe00,
        ];
        for kind in [12, 13] {
            let (elements, bytes) = gguf::block_geometry(kind).unwrap();
            for d in scales {
                for dmin in scales {
                    for zero_fields in [false, true] {
                        let mut block = vec![0u8; bytes as usize];
                        block[..2].copy_from_slice(&d.to_le_bytes());
                        block[2..4].copy_from_slice(&dmin.to_le_bytes());
                        if !zero_fields {
                            for (position, byte) in block[4..].iter_mut().enumerate() {
                                *byte = (position * 29 + 17) as u8;
                            }
                        }
                        let mut oracle = vec![0.0; elements as usize];
                        ggml_bridge::decode_into(kind, &block, &mut oracle).unwrap();
                        let mut calls = 0;
                        let receipt =
                            visit(&mut Cursor::new(&block), 0, kind, bytes, |raw, derived| {
                                assert_eq!(raw, block);
                                assert_eq!(derived.len(), elements as usize * 4);
                                for (actual, reference) in
                                    derived.as_chunks::<4>().0.iter().zip(&oracle)
                                {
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
    }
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
                block[header..header + 2]
                    .copy_from_slice(&edges[number % edges.len()].to_le_bytes());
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
                    let receipt =
                        visit(&mut Cursor::new(&block), 0, kind, bytes, |raw, derived| {
                            assert_eq!(raw, block);
                            assert_eq!(derived.len(), elements as usize * 4);
                            for (actual, reference) in
                                derived.as_chunks::<4>().0.iter().zip(&oracle)
                            {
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
    #[test]
    fn iq2s_iq3xxs_streams_preserve_bounded_c_bytes_offsets_receipts_and_failure_semantics() {
        let edges = [
            0x0000u16, 0x8000, 0x0001, 0x83ff, 0x0400, 0x3555, 0xbc00, 0x7bff,
        ];
        for kind in [22, 18] {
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
                let header = 0;
                block[header..header + 2]
                    .copy_from_slice(&edges[number % edges.len()].to_le_bytes());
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
    fn iq2s_iq3xxs_streams_preserve_nonfinite_signed_zero_and_zero_packed_fields() {
        for kind in [22, 18] {
            let (elements, bytes) = gguf::block_geometry(kind).unwrap();
            for bits in [
                0x0000u16, 0x8000, 0x7c00, 0xfc00, 0x7c01, 0xfc01, 0x7e00, 0xfe00,
            ] {
                for zero_fields in [false, true] {
                    let mut block = vec![0; bytes as usize];
                    if !zero_fields {
                        for (field, byte) in block[2..].iter_mut().enumerate() {
                            *byte = (field * 29 + 17) as u8;
                        }
                    }
                    block[..2].copy_from_slice(&bits.to_le_bytes());
                    let mut oracle = vec![0.0; elements as usize];
                    ggml_bridge::decode_into(kind, &block, &mut oracle).unwrap();
                    let mut calls = 0;
                    let receipt =
                        visit(&mut Cursor::new(&block), 0, kind, bytes, |raw, derived| {
                            assert_eq!(raw, block);
                            assert_eq!(derived.len(), elements as usize * 4);
                            for (actual, expected) in derived.as_chunks::<4>().0.iter().zip(&oracle)
                            {
                                let actual = f32::from_le_bytes(*actual);
                                if expected.is_nan() {
                                    assert!(actual.is_nan());
                                } else {
                                    assert_eq!(actual.to_bits(), expected.to_bits());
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
}
