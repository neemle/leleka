//! Moved out of the parent module by STRA-338: fn validate_role_inventory, fn plan_row, fn plan_rows.

#[allow(unused_imports)]
use super::*;


pub(super) fn validate_role_inventory(
    shards: &[LogicalShardView<'_>; 2],
) -> Result<BTreeMap<TensorRole, ResolvedTensor>, BindingError> {
    let expected = expected_inventory();
    if expected.len() != 1224 {
        return Err(BindingError::Role("registry_count"));
    }
    let by_name = expected
        .iter()
        .map(|item| (item.name.as_str(), item))
        .collect::<BTreeMap<_, _>>();
    let allowed_kinds: BTreeSet<u32> = [0, 1, 8, 12, 13, 14, 18, 20, 21, 22, 23, 30, 42]
        .into_iter()
        .collect();
    let mut actual = BTreeMap::new();
    let mut roles = BTreeMap::new();
    let mut spans: [Vec<(u64, u64)>; 2] = [Vec::new(), Vec::new()];
    for (shard_number, shard) in shards.iter().enumerate() {
        for (tensor_number, tensor) in shard.index.tensors.iter().enumerate() {
            if actual
                .insert(
                    tensor.name.as_str(),
                    (shard_number as u8, tensor_number, tensor),
                )
                .is_some()
            {
                return Err(BindingError::Role("duplicate_name"));
            }
        }
    }
    for spec in &expected {
        let (shard_number, tensor_number, tensor) = actual
            .get(spec.name.as_str())
            .ok_or(BindingError::Role("missing_name"))?;
        if spec.shard != *shard_number {
            return Err(BindingError::Role("wrong_shard"));
        }
        if tensor.dimensions != spec.dimensions {
            return Err(BindingError::Geometry("dimensions"));
        }
        if !allowed_kinds.contains(&tensor.kind)
            || spec.kind.is_some_and(|kind| kind != tensor.kind)
        {
            return Err(BindingError::Geometry("kind"));
        }
        let (block_elements, block_bytes) =
            gguf::block_geometry(tensor.kind).ok_or(BindingError::Geometry("kind"))?;
        if tensor.dimensions.first().copied().unwrap_or(0) == 0
            || tensor.dimensions[0] % block_elements != 0
        {
            return Err(BindingError::Geometry("block_alignment"));
        }
        let elements = tensor
            .dimensions
            .iter()
            .try_fold(1u64, |value, dim| value.checked_mul(*dim))
            .ok_or(BindingError::Geometry("element_count"))?;
        let bytes = elements
            .checked_div(block_elements)
            .and_then(|blocks| blocks.checked_mul(block_bytes))
            .ok_or(BindingError::Geometry("byte_count"))?;
        if tensor.bytes == 0 || tensor.bytes != bytes {
            return Err(BindingError::Geometry("indexed_byte_count"));
        }
        let shard = &shards[*shard_number as usize];
        let absolute_start = shard
            .index
            .summary
            .data_start
            .checked_add(tensor.offset)
            .ok_or(BindingError::Range("absolute_start"))?;
        if absolute_start < shard.index.summary.data_start {
            return Err(BindingError::Range("data_bounds"));
        }
        let absolute_end = absolute_start
            .checked_add(tensor.bytes)
            .ok_or(BindingError::Range("absolute_end"))?;
        if absolute_end > shard.index.summary.file_size {
            return Err(BindingError::Range("file_bounds"));
        }
        spans[*shard_number as usize].push((absolute_start, absolute_end));
        let resolved = ResolvedTensor {
            shard: *shard_number,
            tensor_number: *tensor_number,
            name: tensor.name.clone(),
            kind: tensor.kind,
            dimensions: tensor.dimensions.clone(),
            absolute_start,
            byte_length: tensor.bytes,
            file_size: shard.index.summary.file_size,
        };
        if roles.insert(spec.role, resolved).is_some() {
            return Err(BindingError::Role("duplicate_role"));
        }
    }
    if actual.keys().any(|name| !by_name.contains_key(name)) || roles.len() != expected.len() {
        return Err(BindingError::Role("missing_name"));
    }
    for span_set in &mut spans {
        span_set.sort_unstable();
        if span_set.windows(2).any(|pair| pair[0].1 > pair[1].0) {
            return Err(BindingError::Range("overlapping_tensors"));
        }
    }
    Ok(roles)
}

pub(super) fn plan_row(
    tensor: &ResolvedTensor,
    row: u64,
    expert: Option<u64>,
) -> Result<(u64, u64), BindingError> {
    let dimensions = &tensor.dimensions;
    match (dimensions.len(), expert) {
        (1, None) if matches!(tensor.kind, 0 | 1 | 30) => {}
        (1, None) => return Err(BindingError::Geometry("kind")),
        (2, None) | (3, Some(_)) => {}
        (1 | 2, Some(_)) | (3, None) => return Err(BindingError::Role("rank_mismatch")),
        _ => return Err(BindingError::Role("rank")),
    }
    let (block_elements, block_bytes) =
        gguf::block_geometry(tensor.kind).ok_or(BindingError::Geometry("kind"))?;
    let dim0 = *dimensions.first().ok_or(BindingError::Geometry("rank"))?;
    if dim0 == 0 || dim0 % block_elements != 0 {
        return Err(BindingError::Geometry("block_alignment"));
    }
    let elements = dimensions
        .iter()
        .try_fold(1u64, |value, dim| value.checked_mul(*dim))
        .ok_or(BindingError::Geometry("element_count"))?;
    let indexed_bytes = elements
        .checked_div(block_elements)
        .and_then(|blocks| blocks.checked_mul(block_bytes))
        .ok_or(BindingError::Geometry("byte_count"))?;
    if tensor.byte_length == 0 || indexed_bytes != tensor.byte_length {
        return Err(BindingError::Geometry("indexed_byte_count"));
    }
    let row_bytes = (dim0 / block_elements)
        .checked_mul(block_bytes)
        .ok_or(BindingError::Range("row_bytes"))?;
    let relative = match (dimensions.len(), expert) {
        (1, None) if row == 0 => Some(0),
        (2, None) if row < dimensions[1] => row.checked_mul(row_bytes),
        (3, Some(expert)) if expert < dimensions[2] && row < dimensions[1] => expert
            .checked_mul(dimensions[1])
            .and_then(|base| base.checked_add(row))
            .and_then(|index| index.checked_mul(row_bytes)),
        (1..=3, _) => return Err(BindingError::Range("row_index")),
        _ => unreachable!("rank checked above"),
    }
    .ok_or(BindingError::Range("row_offset"))?;
    if row_bytes == 0
        || relative
            .checked_add(row_bytes)
            .is_none_or(|end| end > tensor.byte_length)
    {
        return Err(BindingError::Range("tensor_bounds"));
    }
    if tensor
        .absolute_start
        .checked_add(relative)
        .and_then(|start| start.checked_add(row_bytes))
        .is_none_or(|end| end > tensor.file_size)
    {
        return Err(BindingError::Range("file_bounds"));
    }
    Ok((relative, row_bytes))
}

/// Plan an exact finite row tile using the existing single-row geometry
/// admission at both endpoints. The same expert is supplied for both endpoints.
pub(super) fn plan_rows(
    tensor: &ResolvedTensor,
    first: u64,
    count: u64,
    expert: Option<u64>,
) -> Result<(u64, u64), BindingError> {
    if !(1..=64).contains(&count) {
        return Err(BindingError::Range("row_count"));
    }
    plan_row_span(tensor, first, count, expert)
}
