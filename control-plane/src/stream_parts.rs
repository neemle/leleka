//! KAR-2 uses a u32 byte stride for each bit plane. Very large GGUF tensors
//! must become adjacent archive records while retaining one virtual F32 stream.

use std::path::Path;

use crate::derived_mixed;

mod layout;
mod plan;

use layout::layout_with_limit;
use plan::Planner;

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
    let mut planner = Planner::new(identity, max_part_elements, ple_part_elements);
    for shard in &identity.shards {
        planner.plan_shard(source_dir, shard)?;
    }
    planner.finish()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gguf;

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
