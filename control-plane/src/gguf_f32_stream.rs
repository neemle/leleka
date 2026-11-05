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
mod tests;
