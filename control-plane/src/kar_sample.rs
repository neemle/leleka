//! Deterministic bounded calibration sampling from a GGUF tensor stream.
//! This is an offline preparation primitive; quality approval is separate.

use std::io::{Read, Seek};

use crate::{gguf_f32_stream, kar_codec};

pub const MAX_SAMPLE_VALUES: usize = 65_536;

pub fn sample_normalized<R: Read + Seek>(
    reader: &mut R,
    absolute_offset: u64,
    source_kind: u32,
    source_bytes: u64,
    elements: u64,
    source_digest: [u8; 32],
    max_samples: usize,
) -> Result<Vec<f32>, String> {
    if elements == 0 || max_samples == 0 || max_samples > MAX_SAMPLE_VALUES {
        return Err("invalid KAR sample size or tensor element count".into());
    }
    let padded = elements
        .div_ceil(32)
        .checked_mul(32)
        .ok_or("KAR sampled tensor size overflow")?;
    let targets = sample_targets(padded, max_samples, source_digest);
    sample_by_size(
        reader,
        absolute_offset,
        source_kind,
        source_bytes,
        elements,
        &targets,
    )
}

/// Large tensors are sampled sparsely, seeking to the sampled groups only.
fn sample_by_size<R: Read + Seek>(
    reader: &mut R,
    absolute_offset: u64,
    source_kind: u32,
    source_bytes: u64,
    elements: u64,
    targets: &[u64],
) -> Result<Vec<f32>, String> {
    if elements > 1_048_576 {
        sample_sparse(
            reader,
            absolute_offset,
            source_kind,
            source_bytes,
            elements,
            targets,
        )
    } else {
        sample_dense(
            reader,
            absolute_offset,
            source_kind,
            source_bytes,
            elements,
            targets,
        )
    }
}

/// One pseudo-random position per bucket of the padded tensor, seeded by the source digest.
fn sample_targets(padded: u64, max_samples: usize, source_digest: [u8; 32]) -> Vec<u64> {
    let stride = padded.div_ceil(max_samples as u64);
    let seed = u64::from_le_bytes(source_digest[..8].try_into().unwrap());
    let mut targets =
        Vec::with_capacity(max_samples.min(usize::try_from(padded).unwrap_or(max_samples)));
    let mut bucket = 0u64;
    let mut start = 0u64;
    while start < padded {
        let span = stride.min(padded - start);
        targets.push(start + mix64(seed ^ bucket) % span);
        start += span;
        bucket += 1;
    }
    targets
}

fn sample_dense<R: Read + Seek>(
    reader: &mut R,
    absolute_offset: u64,
    source_kind: u32,
    source_bytes: u64,
    elements: u64,
    targets: &[u64],
) -> Result<Vec<f32>, String> {
    let mut collector = Collector::new(targets);
    let decoded_bytes = gguf_f32_stream::visit(
        reader,
        absolute_offset,
        source_kind,
        source_bytes,
        |_, f32_bytes| collector.push_words(f32_bytes, elements),
    )?;
    if collector.seen != elements
        || decoded_bytes != elements.checked_mul(4).ok_or("F32 size overflow")?
    {
        return Err("GGUF tensor decoded element count differs from its shape".into());
    }
    if collector.filled > 0 {
        collector.collect(collector.filled)?;
    }
    let padded = elements.div_ceil(32) * 32;
    if collector.position != padded || collector.target_index != targets.len() {
        return Err("KAR calibration sample coverage mismatch".into());
    }
    Ok(collector.sampled)
}

/// Streams f32 words in groups of 32 and keeps the normalized values at the target positions.
struct Collector<'a> {
    targets: &'a [u64],
    group: [f32; 32],
    normalized: [f32; 32],
    filled: usize,
    position: u64,
    target_index: usize,
    seen: u64,
    sampled: Vec<f32>,
}

impl<'a> Collector<'a> {
    fn new(targets: &'a [u64]) -> Self {
        Self {
            targets,
            group: [0.0; 32],
            normalized: [0.0; 32],
            filled: 0,
            position: 0,
            target_index: 0,
            seen: 0,
            sampled: Vec::with_capacity(targets.len()),
        }
    }

    fn push_words(&mut self, f32_bytes: &[u8], elements: u64) -> Result<(), String> {
        for word in f32_bytes.as_chunks::<4>().0 {
            if self.seen >= elements {
                return Err("GGUF tensor decodes to more elements than its shape".into());
            }
            self.group[self.filled] = f32::from_le_bytes(*word);
            self.filled += 1;
            self.seen += 1;
            if self.filled == 32 {
                self.collect(32)?;
                self.filled = 0;
            }
        }
        Ok(())
    }

    fn collect(&mut self, count: usize) -> Result<(), String> {
        kar_codec::normalize_group_into(&self.group[..count], &mut self.normalized)?;
        for value in &self.normalized {
            if self.targets.get(self.target_index) == Some(&self.position) {
                self.sampled.push(*value);
                self.target_index += 1;
            }
            self.position += 1;
        }
        Ok(())
    }
}

fn sample_sparse<R: Read + Seek>(
    reader: &mut R,
    absolute_offset: u64,
    source_kind: u32,
    source_bytes: u64,
    elements: u64,
    targets: &[u64],
) -> Result<Vec<f32>, String> {
    let geometry = checked_geometry(source_kind, elements, source_bytes)?;
    let mut sampled = Vec::with_capacity(targets.len());
    let mut normalized = [0.0f32; 32];
    let mut previous_group = None;
    for &target in targets {
        let group_start = target / 32 * 32;
        if previous_group != Some(group_start) {
            let at = (group_start, elements);
            let group = sparse_group(reader, absolute_offset, source_kind, geometry, at)?;
            kar_codec::normalize_group_into(&group, &mut normalized)?;
            previous_group = Some(group_start);
        }
        sampled.push(normalized[(target - group_start) as usize]);
    }
    Ok(sampled)
}

fn checked_geometry(
    source_kind: u32,
    elements: u64,
    source_bytes: u64,
) -> Result<(u64, u64), String> {
    let geometry = crate::gguf::block_geometry(source_kind)
        .ok_or("unsupported GGUF source kind for KAR sampling")?;
    let (block_elements, block_bytes) = geometry;
    if !elements.is_multiple_of(block_elements)
        || elements / block_elements * block_bytes != source_bytes
    {
        return Err("KAR sampling source geometry differs from tensor shape".into());
    }
    Ok(geometry)
}

/// Decodes only the blocks that cover the 32-element group starting at `group_start`.
fn sparse_group<R: Read + Seek>(
    reader: &mut R,
    absolute_offset: u64,
    source_kind: u32,
    (block_elements, block_bytes): (u64, u64),
    (group_start, elements): (u64, u64),
) -> Result<Vec<f32>, String> {
    let count = (elements - group_start).min(32);
    let first_block = group_start / block_elements;
    let block_offset = first_block
        .checked_mul(block_bytes)
        .ok_or("KAR sample block offset overflow")?;
    let skip = group_start % block_elements;
    let blocks = (skip + count).div_ceil(block_elements);
    let bytes = blocks
        .checked_mul(block_bytes)
        .ok_or("KAR sample byte count overflow")?;
    let mut values = Vec::with_capacity((blocks * block_elements * 4) as usize);
    let offset = absolute_offset
        .checked_add(block_offset)
        .ok_or("KAR sample absolute offset overflow")?;
    gguf_f32_stream::visit(reader, offset, source_kind, bytes, |_, f32_bytes| {
        values.extend_from_slice(f32_bytes);
        Ok(())
    })?;
    words_between(&values, skip, skip + count)
}

/// The f32 words with element index in `first..end` of a little-endian f32 byte run.
fn words_between(values: &[u8], first: u64, end: u64) -> Result<Vec<f32>, String> {
    let begin = usize::try_from(first * 4).map_err(|error| error.to_string())?;
    let end = usize::try_from(end * 4).map_err(|error| error.to_string())?;
    Ok(values[begin..end]
        .as_chunks::<4>()
        .0
        .iter()
        .map(|word| f32::from_le_bytes(*word))
        .collect())
}

fn mix64(mut value: u64) -> u64 {
    value = value.wrapping_add(0x9e37_79b9_7f4a_7c15);
    value = (value ^ (value >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    value = (value ^ (value >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    value ^ (value >> 31)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::iq3_s;
    use std::io::Cursor;

    #[test]
    fn small_sample_matches_existing_full_tensor_normalization() {
        let weights = (0..33)
            .map(|number| (number as f32 - 16.0) / 8.0)
            .collect::<Vec<_>>();
        let bytes = weights
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect::<Vec<_>>();
        let sample = sample_normalized(
            &mut Cursor::new(bytes.clone()),
            0,
            0,
            bytes.len() as u64,
            weights.len() as u64,
            [7; 32],
            64,
        )
        .unwrap();
        assert_eq!(
            sample,
            kar_codec::normalize_for_calibration(&weights, 32)
                .unwrap()
                .values
        );
    }

    #[test]
    fn large_sample_is_bounded_and_deterministic() {
        let weights = (0..2048)
            .map(|number| (number as f32 - 1024.0) / 1024.0)
            .collect::<Vec<_>>();
        let bytes = weights
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect::<Vec<_>>();
        let run = || {
            sample_normalized(
                &mut Cursor::new(&bytes),
                0,
                0,
                bytes.len() as u64,
                2048,
                [3; 32],
                32,
            )
            .unwrap()
        };
        assert_eq!(run(), run());
        assert_eq!(run().len(), 32);
    }

    #[test]
    fn iq3_sampling_stays_bounded_across_source_chunks() {
        let mut block = [0u8; iq3_s::BLOCK_BYTES];
        block[..2].copy_from_slice(&0x3c00u16.to_le_bytes());
        let source = block.repeat(257);
        let sample = sample_normalized(
            &mut Cursor::new(&source),
            0,
            21,
            source.len() as u64,
            (257 * iq3_s::BLOCK_ELEMENTS) as u64,
            [9; 32],
            64,
        )
        .unwrap();
        assert_eq!(sample.len(), 64);
        assert!(sample.iter().all(|value| *value == 1.0));
    }

    fn iq3_unit_blocks(count: usize) -> Vec<u8> {
        let mut block = [0u8; iq3_s::BLOCK_BYTES];
        block[..2].copy_from_slice(&0x3c00u16.to_le_bytes());
        block.repeat(count)
    }

    fn sparse_targets(elements: u64, seed_byte: u8) -> Vec<u64> {
        let seed = u64::from_le_bytes([seed_byte; 8]);
        let padded = elements.div_ceil(32) * 32;
        let stride = padded.div_ceil(64);
        (0..padded.div_ceil(stride))
            .map(|bucket| {
                let start = bucket * stride;
                start + mix64(seed ^ bucket) % stride.min(padded - start)
            })
            .collect()
    }

    fn assert_sparse_matches_full(kind: u32, bytes: &[u8], elements: u64) {
        let targets = sparse_targets(elements, 11);
        let full = sample_normalized(
            &mut Cursor::new(bytes),
            0,
            kind,
            bytes.len() as u64,
            elements,
            [11; 32],
            64,
        )
        .unwrap();
        let sparse = sample_sparse(
            &mut Cursor::new(bytes),
            0,
            kind,
            bytes.len() as u64,
            elements,
            &targets,
        )
        .unwrap();
        assert_eq!(sparse, full);
    }

    #[test]
    fn sparse_sampling_matches_complete_stream_for_f32_and_iq3() {
        let f32_bytes = (0..2048)
            .flat_map(|number| ((number as f32 - 1024.0) / 1024.0).to_le_bytes())
            .collect::<Vec<_>>();
        for (kind, bytes, elements) in [(0, f32_bytes, 2048u64), (21, iq3_unit_blocks(17), 4352u64)]
        {
            assert_sparse_matches_full(kind, &bytes, elements);
        }
    }
}
