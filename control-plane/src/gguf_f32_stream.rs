//! Bounded GGUF tensor decoding for native preparation. The callback receives
//! source bytes and the corresponding little-endian virtual F32 bytes.

use std::io::{Read, Seek, SeekFrom};

use leleka_quant_core::{iq2_s, iq3_xxs, iq4_nl, iq4_xs, q2_0, q4_k, q5_k, q6_k, q8_0};

use crate::{ggml_bridge, gguf, iq3_s, kar_codec};

pub const SOURCE_CHUNK_BYTES: usize = 256 * iq3_s::BLOCK_BYTES;

/// Where one tensor's source bytes sit in a reader, how they are quantized, and how many elements they decode to.
#[derive(Clone, Copy)]
pub struct TensorSpan {
    pub absolute_offset: u64,
    pub source_kind: u32,
    pub source_bytes: u64,
    pub elements: u64,
}

#[repr(align(16))]
struct AlignedSource([u8; SOURCE_CHUNK_BYTES]);

/// Appends the little-endian F32 bytes of one chunk of source blocks.
type DecodeFn = fn(&[u8], &mut Vec<u8>) -> Result<(), String>;

macro_rules! native_decoder {
    ($name:ident, $module:ident) => {
        fn $name(source: &[u8], derived: &mut Vec<u8>) -> Result<(), String> {
            for block in source.as_chunks::<{ $module::BLOCK_BYTES }>().0 {
                for value in $module::decode_block(block)? {
                    derived.extend_from_slice(&value.to_le_bytes());
                }
            }
            Ok(())
        }
    };
}

native_decoder!(decode_q8_0, q8_0);
native_decoder!(decode_q4_k, q4_k);
native_decoder!(decode_q5_k, q5_k);
native_decoder!(decode_q6_k, q6_k);
native_decoder!(decode_q2_0, q2_0);
native_decoder!(decode_iq3_xxs, iq3_xxs);
native_decoder!(decode_iq2_s, iq2_s);
native_decoder!(decode_iq4_nl, iq4_nl);
native_decoder!(decode_iq3_s, iq3_s);
native_decoder!(decode_iq4_xs, iq4_xs);

/// GGUF source kind -> the Rust decoder of that kind.
const NATIVE_DECODERS: [(u32, DecodeFn); 10] = [
    (8, decode_q8_0),
    (12, decode_q4_k),
    (13, decode_q5_k),
    (14, decode_q6_k),
    (42, decode_q2_0),
    (18, decode_iq3_xxs),
    (22, decode_iq2_s),
    (20, decode_iq4_nl),
    (21, decode_iq3_s),
    (23, decode_iq4_xs),
];

/// GGUF source kind -> (block elements, block bytes, name) of the Rust decoder, checked against the GGUF geometry.
const RUST_GEOMETRY: [(u32, usize, usize, &str); 9] = [
    (8, q8_0::BLOCK_ELEMENTS, q8_0::BLOCK_BYTES, "Q8_0"),
    (12, q4_k::BLOCK_ELEMENTS, q4_k::BLOCK_BYTES, "Q4_K"),
    (13, q5_k::BLOCK_ELEMENTS, q5_k::BLOCK_BYTES, "Q5_K"),
    (14, q6_k::BLOCK_ELEMENTS, q6_k::BLOCK_BYTES, "Q6_K"),
    (42, q2_0::BLOCK_ELEMENTS, q2_0::BLOCK_BYTES, "Q2_0"),
    (18, iq3_xxs::BLOCK_ELEMENTS, iq3_xxs::BLOCK_BYTES, "IQ3_XXS"),
    (22, iq2_s::BLOCK_ELEMENTS, iq2_s::BLOCK_BYTES, "IQ2_S"),
    (20, iq4_nl::BLOCK_ELEMENTS, iq4_nl::BLOCK_BYTES, "IQ4_NL"),
    (23, iq4_xs::BLOCK_ELEMENTS, iq4_xs::BLOCK_BYTES, "IQ4_XS"),
];

/// Block geometry of a source kind after the GGUF and Rust tables agree.
struct Geometry {
    elements: u64,
    bytes: usize,
}

fn checked_geometry(source_kind: u32, source_bytes: u64) -> Result<Geometry, String> {
    let (block_elements, block_bytes) = gguf::block_geometry(source_kind)
        .ok_or_else(|| format!("unsupported GGUF source kind {source_kind}"))?;
    let rust = RUST_GEOMETRY.iter().find(|entry| entry.0 == source_kind);
    if let Some(&(_, elements, bytes, format)) = rust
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
    Ok(Geometry {
        elements: block_elements,
        bytes: block_bytes,
    })
}

/// Reusable buffers of the chunk loop.
struct Scratch {
    derived: Vec<u8>,
    decoded: Vec<f32>,
}

/// Fills `scratch.derived` with the F32 bytes of a non-F32 source chunk.
fn derive_chunk(
    source_kind: u32,
    geometry: &Geometry,
    source: &[u8],
    scratch: &mut Scratch,
) -> Result<(), String> {
    match source_kind {
        1 | 30 => {
            for pair in source.as_chunks::<2>().0 {
                let bits = u16::from_le_bytes(*pair);
                let value = if source_kind == 1 {
                    kar_codec::f16_bits_to_f32(bits)
                } else {
                    f32::from_bits(u32::from(bits) << 16)
                };
                scratch.derived.extend_from_slice(&value.to_le_bytes());
            }
            Ok(())
        }
        _ => match NATIVE_DECODERS.iter().find(|entry| entry.0 == source_kind) {
            Some(&(_, decode)) => decode(source, &mut scratch.derived),
            None => derive_through_bridge(source_kind, geometry, source, scratch),
        },
    }
}

fn derive_through_bridge(
    source_kind: u32,
    geometry: &Geometry,
    source: &[u8],
    scratch: &mut Scratch,
) -> Result<(), String> {
    let values = (source.len() / geometry.bytes)
        .checked_mul(geometry.elements as usize)
        .ok_or("GGUF decoded chunk size overflow")?;
    scratch.decoded.resize(values, 0.0);
    ggml_bridge::decode_into(source_kind, source, &mut scratch.decoded[..values])?;
    for value in &scratch.decoded[..values] {
        scratch.derived.extend_from_slice(&value.to_le_bytes());
    }
    Ok(())
}

/// The kind being streamed with its checked geometry and reusable buffers.
struct Decoder {
    source_kind: u32,
    geometry: Geometry,
    scratch: Scratch,
}

impl Decoder {
    fn new(source_kind: u32, source_bytes: u64) -> Result<Self, String> {
        Ok(Self {
            source_kind,
            geometry: checked_geometry(source_kind, source_bytes)?,
            scratch: Scratch {
                derived: Vec::with_capacity(512 * 1024),
                decoded: Vec::new(),
            },
        })
    }

    /// Hands one source chunk and its F32 bytes to the callback; returns the F32 byte count it produced.
    fn emit<F>(&mut self, source: &[u8], callback: &mut F) -> Result<usize, String>
    where
        F: FnMut(&[u8], &[u8]) -> Result<(), String>,
    {
        self.scratch.derived.clear();
        if self.source_kind == 0 {
            callback(source, source)?;
            return Ok(source.len());
        }
        derive_chunk(self.source_kind, &self.geometry, source, &mut self.scratch)?;
        callback(source, &self.scratch.derived)?;
        Ok(self.scratch.derived.len())
    }
}

fn read_chunk<R: Read>(
    reader: &mut R,
    raw: &mut AlignedSource,
    count: usize,
) -> Result<(), String> {
    reader
        .read_exact(&mut raw.0[..count])
        .map_err(|error| error.to_string())
}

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
    let mut decoder = Decoder::new(source_kind, source_bytes)?;
    reader
        .seek(SeekFrom::Start(absolute_offset))
        .map_err(|error| error.to_string())?;
    let mut raw = Box::new(AlignedSource([0u8; SOURCE_CHUNK_BYTES]));
    let chunk_bytes = SOURCE_CHUNK_BYTES / decoder.geometry.bytes * decoder.geometry.bytes;
    let mut remaining = source_bytes;
    let mut derived_bytes = 0u64;
    while remaining != 0 {
        let count = remaining.min(chunk_bytes as u64) as usize;
        read_chunk(reader, &mut raw, count)?;
        let output_count = decoder.emit(&raw.0[..count], &mut callback)?;
        derived_bytes = derived_bytes
            .checked_add(output_count as u64)
            .ok_or("GGUF derived F32 byte count overflow")?;
        remaining -= count as u64;
    }
    Ok(derived_bytes)
}

#[cfg(test)]
mod tests;
