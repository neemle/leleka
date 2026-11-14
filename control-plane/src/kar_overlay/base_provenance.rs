//! Base-archive provenance, the candidate source lookup and the cleanup of staging and pending archives.

use super::{
    BaseProvenance, BaseTensor, CandidateSource, HashMap, Location, PartitionPart, PartitionedTensor, PendingArchive,
    Staging, fs, gguf,
};

impl BaseProvenance {
    pub(super) fn supported_partition_policy(&self) -> bool {
        match (self.schema.as_str(), self.ple_part_elements) {
            ("strata-next/sharded-stream-provenance-v4", None) => true,
            ("strata-next/sharded-stream-provenance-v5", Some(limit)) => {
                (32..=crate::kar_shard_plan::MAX_PART_ELEMENTS).contains(&limit)
                    && self
                        .partitioned_tensors
                        .iter()
                        .any(|tensor| tensor.parent_name == crate::kar_shard_plan::PLE_TENSOR_NAME)
            }
            _ => false,
        }
    }
}

pub(super) fn candidate_source<'a>(
    base: &'a BaseProvenance,
    locations: &HashMap<String, Location>,
    name: &str,
) -> Result<CandidateSource<'a>, String> {
    if let Some(parent) = base
        .partitioned_tensors
        .iter()
        .find(|parent| parent.parts.iter().any(|part| part.name == name))
    {
        return partition_source(base, parent, locations, name);
    }
    if base
        .partitioned_tensors
        .iter()
        .any(|parent| parent.parent_name == name)
    {
        return Err(format!("{name}: partition parent is not a KAR record"));
    }
    whole_source(base, locations, name)
}

fn whole_source<'a>(
    base: &'a BaseProvenance,
    locations: &HashMap<String, Location>,
    name: &str,
) -> Result<CandidateSource<'a>, String> {
    let original = base
        .tensors
        .iter()
        .find(|tensor| tensor.name == name)
        .ok_or("candidate absent from base provenance")?;
    let location = locations
        .get(name)
        .ok_or("candidate absent from GGUF source")?;
    if location.kind != original.source_kind {
        return Err(format!("{name}: source kind differs from base"));
    }
    Ok(CandidateSource {
        location: location.clone(),
        source_sha256: &original.source_sha256,
        f32_sha256: &original.f32_sha256,
        derived_offset: original.derived_offset,
        derived_bytes: original.derived_bytes,
    })
}

/// One partition of a partitioned parent tensor, with the parent's records and the block geometry of its kind.
struct PartitionView<'a, 'l> {
    parent: &'a PartitionedTensor,
    part: &'a PartitionPart,
    original: &'a BaseTensor,
    location: &'l Location,
    block_elements: u64,
    block_bytes: u64,
}

/// The extents derived from a partition, computed (and overflow-checked) before the geometry comparison.
struct PartitionExtent {
    elements: u64,
    raw_end: u64,
    derived_end: u64,
    expected_offset: u64,
}

fn partition_source<'a>(
    base: &'a BaseProvenance,
    parent: &'a PartitionedTensor,
    locations: &HashMap<String, Location>,
    name: &str,
) -> Result<CandidateSource<'a>, String> {
    let view = PartitionView::lookup(base, parent, locations, name)?;
    let extent = view.extent()?;
    if view.shape_differs() || view.blocks_differ(&extent)? || view.bounds_differ(&extent)? {
        return Err(format!("{name}: partition geometry differs from base"));
    }
    view.into_source()
}

impl<'a, 'l> PartitionView<'a, 'l> {
    fn lookup(
        base: &'a BaseProvenance,
        parent: &'a PartitionedTensor,
        locations: &'l HashMap<String, Location>,
        name: &str,
    ) -> Result<Self, String> {
        let part = parent.parts.iter().find(|part| part.name == name).unwrap();
        let original = base
            .tensors
            .iter()
            .find(|tensor| tensor.name == parent.parent_name)
            .ok_or("partition parent absent from base provenance")?;
        let location = locations
            .get(&parent.parent_name)
            .ok_or("partition parent absent from GGUF source")?;
        let (block_elements, block_bytes) =
            gguf::block_geometry(parent.source_kind).ok_or("unsupported partition source kind")?;
        Ok(Self {
            parent,
            part,
            original,
            location,
            block_elements,
            block_bytes,
        })
    }

    fn extent(&self) -> Result<PartitionExtent, String> {
        let part = self.part;
        let elements = part
            .dimensions
            .iter()
            .try_fold(1u64, |n, dim| n.checked_mul(*dim))
            .ok_or("partition shape overflow")?;
        let raw_end = part
            .source_byte_offset
            .checked_add(part.source_bytes)
            .ok_or("partition source offset overflow")?;
        let derived_end = part
            .derived_offset
            .checked_add(part.derived_bytes)
            .ok_or("partition derived offset overflow")?;
        let expected_offset = self.expected_offset()?;
        Ok(PartitionExtent {
            elements,
            raw_end,
            derived_end,
            expected_offset,
        })
    }

    fn expected_offset(&self) -> Result<u64, String> {
        self.original
            .derived_offset
            .checked_add(
                self.part
                    .source_byte_offset
                    .checked_div(self.block_bytes)
                    .and_then(|blocks| blocks.checked_mul(self.block_elements))
                    .and_then(|values| values.checked_mul(4))
                    .ok_or("partition virtual offset overflow")?,
            )
            .ok_or("partition virtual offset overflow".into())
    }

    fn shape_differs(&self) -> bool {
        let (parent, part, location) = (self.parent, self.part, self.location);
        part.dimensions.is_empty()
            || parent.parent_dimensions != location.dimensions
            || parent.source_kind != location.kind
            || self.original.source_kind != location.kind
            || part.dimensions.len() != parent.parent_dimensions.len()
            || part.dimensions[..part.dimensions.len() - 1]
                != parent.parent_dimensions[..parent.parent_dimensions.len() - 1]
    }

    fn blocks_differ(&self, extent: &PartitionExtent) -> Result<bool, String> {
        let (part, elements) = (self.part, extent.elements);
        Ok(part.source_byte_offset % self.block_bytes != 0
            || elements == 0
            || elements % self.block_elements != 0
            || part.source_bytes != elements / self.block_elements * self.block_bytes
            || part.derived_bytes != elements.checked_mul(4).ok_or("F32 size overflow")?)
    }

    fn bounds_differ(&self, extent: &PartitionExtent) -> Result<bool, String> {
        Ok(extent.raw_end > self.location.source_bytes
            || self.part.derived_offset != extent.expected_offset
            || extent.derived_end
                > self
                    .original
                    .derived_offset
                    .checked_add(self.original.derived_bytes)
                    .ok_or("parent derived offset overflow")?)
    }

    fn into_source(self) -> Result<CandidateSource<'a>, String> {
        let (part, location) = (self.part, self.location);
        Ok(CandidateSource {
            location: Location {
                path: location.path.clone(),
                absolute: location
                    .absolute
                    .checked_add(part.source_byte_offset)
                    .ok_or("partition absolute offset overflow")?,
                kind: location.kind,
                source_bytes: part.source_bytes,
                dimensions: part.dimensions.clone(),
            },
            source_sha256: &part.source_sha256,
            f32_sha256: &part.f32_sha256,
            derived_offset: part.derived_offset,
            derived_bytes: part.derived_bytes,
        })
    }
}

impl Drop for Staging {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

impl Drop for PendingArchive {
    fn drop(&mut self) {
        if !self.committed {
            let _ = fs::remove_file(&self.path);
        }
    }
}
