//! Moved out of the parent module by STRA-338: impl BaseProvenance, fn candidate_source, impl Drop_for_Staging, impl Drop_for_PendingArchive.

#[allow(unused_imports)]
use super::*;

impl BaseProvenance {
    pub(super) fn supported_partition_policy(&self) -> bool {
        match (self.schema.as_str(), self.ple_part_elements) {
            ("strata-next/sharded-stream-provenance-v4", None) => true,
            ("strata-next/sharded-stream-provenance-v5", Some(limit)) => {
                (32..=crate::stream_parts::MAX_PART_ELEMENTS).contains(&limit)
                    && self
                        .partitioned_tensors
                        .iter()
                        .any(|tensor| tensor.parent_name == crate::stream_parts::PLE_TENSOR_NAME)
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
        let expected_offset = original
            .derived_offset
            .checked_add(
                part.source_byte_offset
                    .checked_div(block_bytes)
                    .and_then(|blocks| blocks.checked_mul(block_elements))
                    .and_then(|values| values.checked_mul(4))
                    .ok_or("partition virtual offset overflow")?,
            )
            .ok_or("partition virtual offset overflow")?;
        if part.dimensions.is_empty()
            || parent.parent_dimensions != location.dimensions
            || parent.source_kind != location.kind
            || original.source_kind != location.kind
            || part.dimensions.len() != parent.parent_dimensions.len()
            || part.dimensions[..part.dimensions.len() - 1]
                != parent.parent_dimensions[..parent.parent_dimensions.len() - 1]
            || part.source_byte_offset % block_bytes != 0
            || elements == 0
            || elements % block_elements != 0
            || part.source_bytes != elements / block_elements * block_bytes
            || part.derived_bytes != elements.checked_mul(4).ok_or("F32 size overflow")?
            || raw_end > location.source_bytes
            || part.derived_offset != expected_offset
            || derived_end
                > original
                    .derived_offset
                    .checked_add(original.derived_bytes)
                    .ok_or("parent derived offset overflow")?
        {
            return Err(format!("{name}: partition geometry differs from base"));
        }
        return Ok(CandidateSource {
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
        });
    }
    if base
        .partitioned_tensors
        .iter()
        .any(|parent| parent.parent_name == name)
    {
        return Err(format!("{name}: partition parent is not a KAR record"));
    }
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
