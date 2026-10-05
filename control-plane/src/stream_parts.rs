//! KAR-2 uses a u32 byte stride for each bit plane. Very large GGUF tensors
//! must become adjacent archive records while retaining one virtual F32 stream.

use std::{collections::HashSet, fs::File, path::Path};

use sha2::{Digest, Sha256};

use crate::{derived_mixed, gguf, gguf_f32_stream};

// A 32-billion-element part has a 4-billion-byte plane, below KAR-2's u32
// stride limit. The margin also accommodates the required 16-byte alignment.
pub const MAX_PART_ELEMENTS: u64 = 32_000_000_000;
pub const PLE_TENSOR_NAME: &str = "per_layer_token_embd.weight";

pub fn validate_ple_limit(limit: u64) -> Result<(), String> {
    if !(32..=MAX_PART_ELEMENTS).contains(&limit) {
        return Err("PLE part element limit must be 32..=32,000,000,000".into());
    }
    Ok(())
}

#[derive(Clone, Debug)]
pub struct PartIdentity {
    pub name: String,
    pub parent_name: String,
    pub parent_dimensions: Vec<u64>,
    pub dimensions: Vec<u64>,
    pub source_kind: u32,
    pub source_byte_offset: u64,
    pub source_bytes: u64,
    pub source_sha256: [u8; 32],
    pub derived_offset: u64,
    pub derived_bytes: u64,
    pub f32_sha256: [u8; 32],
}

#[derive(Debug)]
struct Layout {
    name: String,
    dimensions: Vec<u64>,
    source_byte_offset: u64,
    source_bytes: u64,
    derived_offset: u64,
    derived_bytes: u64,
}

fn layout_with_limit(
    tensor: &gguf::TensorInfo,
    derived_offset: u64,
    max_part_elements: u64,
) -> Result<Vec<Layout>, String> {
    let elements = tensor
        .dimensions
        .iter()
        .try_fold(1u64, |n, d| n.checked_mul(*d))
        .ok_or("GGUF tensor element count overflow")?;
    let (block_elements, block_bytes) = gguf::block_geometry(tensor.kind)
        .ok_or_else(|| format!("unsupported GGUF source kind {}", tensor.kind))?;
    if elements == 0 || !elements.is_multiple_of(block_elements) {
        return Err(format!("{}: invalid GGUF block geometry", tensor.name));
    }
    let source_bytes = (elements / block_elements)
        .checked_mul(block_bytes)
        .ok_or("GGUF tensor source byte count overflow")?;
    if source_bytes != tensor.bytes {
        return Err(format!(
            "{}: GGUF tensor span differs from geometry",
            tensor.name
        ));
    }
    if elements <= max_part_elements {
        return Ok(vec![Layout {
            name: tensor.name.clone(),
            dimensions: tensor.dimensions.clone(),
            source_byte_offset: 0,
            source_bytes,
            derived_offset,
            derived_bytes: elements.checked_mul(4).ok_or("F32 byte count overflow")?,
        }]);
    }
    let (&rows, inner_dimensions) = tensor
        .dimensions
        .split_last()
        .ok_or("GGUF tensor has no dimensions")?;
    let row_elements = inner_dimensions
        .iter()
        .try_fold(1u64, |n, d| n.checked_mul(*d))
        .ok_or("GGUF tensor row size overflow")?;
    let alignment = block_elements.max(32);
    let row_multiple = alignment / gcd(row_elements, alignment);
    let max_rows = max_part_elements / row_elements;
    let rows_per_part = max_rows / row_multiple * row_multiple;
    if rows_per_part == 0 {
        return Err(format!(
            "{}: one GGUF row exceeds KAR-2 part limit",
            tensor.name
        ));
    }
    let count = rows.div_ceil(rows_per_part);
    if count > 100_000 {
        return Err("KAR-2 part count exceeds tensor limit".into());
    }
    let mut result = Vec::with_capacity(count as usize);
    let mut source_cursor = 0u64;
    let mut derived_cursor = derived_offset;
    for number in 0..count {
        let row_start = number * rows_per_part;
        let part_rows = rows.saturating_sub(row_start).min(rows_per_part);
        let part_elements = row_elements
            .checked_mul(part_rows)
            .ok_or("KAR part element count overflow")?;
        if !part_elements.is_multiple_of(block_elements) {
            return Err("KAR part does not end on a GGUF block boundary".into());
        }
        let bytes = part_elements / block_elements * block_bytes;
        let derived_bytes = part_elements
            .checked_mul(4)
            .ok_or("KAR part F32 byte count overflow")?;
        let mut dimensions = tensor.dimensions.clone();
        *dimensions
            .last_mut()
            .ok_or("GGUF tensor has no dimensions")? = part_rows;
        result.push(Layout {
            name: format!(
                "{}#strata-part-{:03}-of-{:03}",
                tensor.name,
                number + 1,
                count
            ),
            dimensions,
            source_byte_offset: source_cursor,
            source_bytes: bytes,
            derived_offset: derived_cursor,
            derived_bytes,
        });
        source_cursor = source_cursor
            .checked_add(bytes)
            .ok_or("KAR part source offset overflow")?;
        derived_cursor = derived_cursor
            .checked_add(derived_bytes)
            .ok_or("KAR part derived offset overflow")?;
    }
    let expected_end = derived_offset
        .checked_add(elements.checked_mul(4).ok_or("F32 byte count overflow")?)
        .ok_or("F32 offset overflow")?;
    if source_cursor != tensor.bytes || derived_cursor != expected_end {
        return Err("KAR parts do not cover their GGUF tensor".into());
    }
    Ok(result)
}

fn gcd(mut left: u64, mut right: u64) -> u64 {
    while right != 0 {
        (left, right) = (right, left % right);
    }
    left
}

/// Plan and fingerprint all archive records, including any parts of oversized
/// tensors. Unsplit tensor hashes come from the independently verified source
/// identity; split parts are re-read and checked against their parent hashes.
pub fn plan_shards(
    identity: &derived_mixed::ShardedIdentity,
    source_dir: &Path,
) -> Result<Vec<Vec<PartIdentity>>, String> {
    plan_shards_with_limit(identity, source_dir, MAX_PART_ELEMENTS)
}

pub(crate) fn plan_shards_with_limit(
    identity: &derived_mixed::ShardedIdentity,
    source_dir: &Path,
    max_part_elements: u64,
) -> Result<Vec<Vec<PartIdentity>>, String> {
    plan_shards_with_limits(identity, source_dir, max_part_elements, None)
}

pub fn plan_shards_with_ple_limit(
    identity: &derived_mixed::ShardedIdentity,
    source_dir: &Path,
    ple_part_elements: u64,
) -> Result<Vec<Vec<PartIdentity>>, String> {
    validate_ple_limit(ple_part_elements)?;
    plan_shards_with_limits(
        identity,
        source_dir,
        MAX_PART_ELEMENTS,
        Some(ple_part_elements),
    )
}

fn plan_shards_with_limits(
    identity: &derived_mixed::ShardedIdentity,
    source_dir: &Path,
    max_part_elements: u64,
    ple_part_elements: Option<u64>,
) -> Result<Vec<Vec<PartIdentity>>, String> {
    let mut result = Vec::with_capacity(identity.tensors.len());
    let mut names = HashSet::new();
    let mut number = 0usize;
    let mut saw_ple = false;
    for shard in &identity.shards {
        let path = source_dir.join(&shard.name);
        let index = gguf::tensor_index(&path).map_err(|error| error.to_string())?;
        if index.tensors.len() != shard.tensor_count {
            return Err("GGUF shard changed during KAR part planning".into());
        }
        let mut source = File::open(&path).map_err(|error| error.to_string())?;
        for tensor in &index.tensors {
            let original = identity
                .tensors
                .get(number)
                .ok_or("GGUF tensor count differs from virtual source")?;
            if original.name != tensor.name || original.source_kind != tensor.kind {
                return Err("GGUF tensor differs from virtual source".into());
            }
            let part_limit = if tensor.name == PLE_TENSOR_NAME {
                saw_ple = true;
                ple_part_elements.unwrap_or(max_part_elements)
            } else {
                max_part_elements
            };
            let layouts = layout_with_limit(tensor, original.derived_offset, part_limit)?;
            if tensor.name == PLE_TENSOR_NAME && ple_part_elements.is_some() && layouts.len() < 2 {
                return Err("PLE part limit must split the PLE tensor".into());
            }
            let split = layouts.len() > 1;
            let mut parent_source = Sha256::new();
            let mut parent_f32 = Sha256::new();
            let mut parts = Vec::with_capacity(layouts.len());
            for part in layouts {
                if !names.insert(part.name.clone()) {
                    return Err(format!("duplicate KAR part name: {}", part.name));
                }
                let (source_sha256, f32_sha256) = if split {
                    let absolute = index
                        .summary
                        .data_start
                        .checked_add(tensor.offset)
                        .and_then(|n| n.checked_add(part.source_byte_offset))
                        .ok_or("GGUF part offset overflow")?;
                    let mut source_hash = Sha256::new();
                    let mut f32_hash = Sha256::new();
                    let count = gguf_f32_stream::visit(
                        &mut source,
                        absolute,
                        tensor.kind,
                        part.source_bytes,
                        |raw, f32_bytes| {
                            source_hash.update(raw);
                            f32_hash.update(f32_bytes);
                            parent_source.update(raw);
                            parent_f32.update(f32_bytes);
                            Ok(())
                        },
                    )?;
                    if count != part.derived_bytes {
                        return Err("GGUF part derived byte count mismatch".into());
                    }
                    (source_hash.finalize().into(), f32_hash.finalize().into())
                } else {
                    (original.source_sha256, original.f32_sha256)
                };
                parts.push(PartIdentity {
                    name: part.name,
                    parent_name: tensor.name.clone(),
                    parent_dimensions: tensor.dimensions.clone(),
                    dimensions: part.dimensions,
                    source_kind: tensor.kind,
                    source_byte_offset: part.source_byte_offset,
                    source_bytes: part.source_bytes,
                    source_sha256,
                    derived_offset: part.derived_offset,
                    derived_bytes: part.derived_bytes,
                    f32_sha256,
                });
            }
            if split
                && (parent_source.finalize().as_slice() != original.source_sha256
                    || parent_f32.finalize().as_slice() != original.f32_sha256)
            {
                return Err(format!(
                    "{}: KAR part hashes differ from source",
                    tensor.name
                ));
            }
            result.push(parts);
            number += 1;
        }
    }
    if number != identity.tensors.len() {
        return Err("GGUF tensor count differs from virtual source".into());
    }
    if ple_part_elements.is_some() && !saw_ple {
        return Err("PLE partition policy requires per_layer_token_embd.weight".into());
    }
    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn giant_per_layer_tensor_becomes_two_contiguous_kar_parts() {
        let tensor = gguf::TensorInfo {
            name: "per_layer_token_embd.weight".into(),
            dimensions: vec![160, 320_001_536],
            kind: 20,
            offset: 0,
            bytes: 28_800_138_240,
        };
        let parts = layout_with_limit(&tensor, 17, MAX_PART_ELEMENTS).unwrap();
        assert_eq!(parts.len(), 2);
        assert_eq!(parts[0].dimensions, [160, 200_000_000]);
        assert_eq!(parts[1].dimensions, [160, 120_001_536]);
        assert_eq!(parts[0].source_byte_offset, 0);
        assert_eq!(parts[0].source_bytes, 18_000_000_000);
        assert_eq!(parts[1].source_byte_offset, parts[0].source_bytes);
        assert_eq!(parts[1].source_bytes, 10_800_138_240);
        assert_eq!(parts[0].derived_offset, 17);
        assert_eq!(parts[1].derived_offset, 17 + parts[0].derived_bytes);
        assert_eq!(
            parts[1].derived_offset + parts[1].derived_bytes,
            17 + 204_800_983_040
        );
    }

    #[test]
    fn ple_budget_partition_keeps_rows_and_source_offsets_contiguous() {
        let tensor = gguf::TensorInfo {
            name: PLE_TENSOR_NAME.into(),
            dimensions: vec![160, 320_001_536],
            kind: 20,
            offset: 0,
            bytes: 28_800_138_240,
        };
        let parts = layout_with_limit(&tensor, 17, 100_000_000).unwrap();
        assert_eq!(parts.len(), 513);
        assert_eq!(parts[0].dimensions, [160, 625_000]);
        assert_eq!(parts.last().unwrap().dimensions, [160, 1_536]);
        assert!(parts.iter().all(|part| part.dimensions[0] == 160));
        for pair in parts.windows(2) {
            assert_eq!(
                pair[0].source_byte_offset + pair[0].source_bytes,
                pair[1].source_byte_offset
            );
            assert_eq!(
                pair[0].derived_offset + pair[0].derived_bytes,
                pair[1].derived_offset
            );
        }
        assert_eq!(
            parts.last().unwrap().source_byte_offset + parts.last().unwrap().source_bytes,
            tensor.bytes
        );
    }
}
