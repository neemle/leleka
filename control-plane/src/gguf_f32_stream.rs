//! Bounded GGUF tensor decoding for native preparation. The callback receives
//! source bytes and the corresponding little-endian virtual F32 bytes.

use std::io::{Read, Seek, SeekFrom};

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
            21 => {
                for block in source.as_chunks::<{ iq3_s::BLOCK_BYTES }>().0 {
                    for value in iq3_s::decode_block(block)? {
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
}
