//! Matches the indexed tensors of both shards to the expected role inventory (shape, kind, byte size, file range,
//! no overlap) and plans exact single-row and row-tile byte spans inside a resolved tensor.

use super::{
    BTreeMap, BTreeSet, BindingError, ExpectedTensor, LogicalShardView, PinnedModel, ResolvedTensor, TensorRole,
    expected_inventory, gguf, plan_row_span,
};
use leleka_model_profile::TensorLayout;

/// The GGUF tensor kinds the Flash-Next files may use.
const ALLOWED_KINDS: [u32; 13] = [0, 1, 8, 12, 13, 14, 18, 20, 21, 22, 23, 30, 42];
/// The further expert kinds of the merged files (IQ2_XXS, IQ2_XS, IQ1_M).
const MERGED_KINDS: [u32; 3] = [16, 17, 29];

type IndexedTensors<'a> = BTreeMap<&'a str, (u8, usize, &'a gguf::TensorInfo)>;

pub(super) fn validate_role_inventory(
    shards: &[LogicalShardView<'_>; 2],
    model: &PinnedModel,
) -> Result<BTreeMap<TensorRole, ResolvedTensor>, BindingError> {
    let expected = expected_inventory(model);
    if expected.len() as u64 != model.tensor_total() {
        return Err(BindingError::Role("registry_count"));
    }
    let actual = index_actual(shards)?;
    let mut roles = BTreeMap::new();
    let mut spans: [Vec<(u64, u64)>; 2] = [Vec::new(), Vec::new()];
    for spec in &expected {
        let (resolved, span) = resolve_tensor(shards, &actual, spec, model.files.tensor_layout)?;
        spans[resolved.shard as usize].push(span);
        if roles.insert(spec.role, resolved).is_some() {
            return Err(BindingError::Role("duplicate_role"));
        }
    }
    let by_name = expected.iter().map(|item| item.name.as_str()).collect::<BTreeSet<_>>();
    if actual.keys().any(|name| !by_name.contains(name)) || roles.len() != expected.len() {
        return Err(BindingError::Role("missing_name"));
    }
    check_no_overlap(&mut spans)?;
    Ok(roles)
}

/// Every indexed tensor by name: (shard, tensor number, tensor); a name in two places is refused.
fn index_actual<'a>(shards: &'a [LogicalShardView<'_>; 2]) -> Result<IndexedTensors<'a>, BindingError> {
    let mut actual = BTreeMap::new();
    for (shard_number, shard) in shards.iter().enumerate() {
        for (tensor_number, tensor) in shard.index.tensors.iter().enumerate() {
            if actual.insert(tensor.name.as_str(), (shard_number as u8, tensor_number, tensor)).is_some() {
                return Err(BindingError::Role("duplicate_name"));
            }
        }
    }
    Ok(actual)
}

/// The indexed tensor of one registry entry, checked against it: shard, dimensions, kind, byte count and file range.
/// Returns it resolved, with its absolute byte span.
fn resolve_tensor(
    shards: &[LogicalShardView<'_>; 2],
    actual: &IndexedTensors<'_>,
    spec: &ExpectedTensor,
    layout: TensorLayout,
) -> Result<(ResolvedTensor, (u64, u64)), BindingError> {
    let (shard_number, tensor_number, tensor) =
        actual.get(spec.name.as_str()).ok_or(BindingError::Role("missing_name"))?;
    if spec.shard != *shard_number {
        return Err(BindingError::Role("wrong_shard"));
    }
    check_tensor_geometry(spec, tensor, layout)?;
    let shard = &shards[*shard_number as usize];
    let span = check_tensor_range(shard, tensor)?;
    let resolved = ResolvedTensor {
        shard: *shard_number,
        tensor_number: *tensor_number,
        name: tensor.name.clone(),
        kind: tensor.kind,
        dimensions: tensor.dimensions.clone(),
        absolute_start: span.0,
        byte_length: tensor.bytes,
        file_size: shard.index.summary.file_size,
    };
    Ok((resolved, span))
}

fn check_tensor_geometry(
    spec: &ExpectedTensor,
    tensor: &gguf::TensorInfo,
    layout: TensorLayout,
) -> Result<(), BindingError> {
    if tensor.dimensions != spec.dimensions {
        return Err(BindingError::Geometry("dimensions"));
    }
    let merged = layout == TensorLayout::Merged && MERGED_KINDS.contains(&tensor.kind);
    if !(merged || ALLOWED_KINDS.contains(&tensor.kind)) || spec.kind.is_some_and(|kind| kind != tensor.kind) {
        return Err(BindingError::Geometry("kind"));
    }
    let dim0 = tensor.dimensions.first().copied().unwrap_or(0);
    let (_, _, bytes) = geometry_bytes(tensor.kind, &tensor.dimensions, dim0)?;
    if tensor.bytes == 0 || tensor.bytes != bytes {
        return Err(BindingError::Geometry("indexed_byte_count"));
    }
    Ok(())
}

/// (values per block, bytes per block, bytes of the whole tensor) of a tensor whose first dimension is `dim0`.
fn geometry_bytes(kind: u32, dimensions: &[u64], dim0: u64) -> Result<(u64, u64, u64), BindingError> {
    let (block_elements, block_bytes) = gguf::block_geometry(kind).ok_or(BindingError::Geometry("kind"))?;
    if dim0 == 0 || !dim0.is_multiple_of(block_elements) {
        return Err(BindingError::Geometry("block_alignment"));
    }
    let elements = dimensions
        .iter()
        .try_fold(1u64, |value, dim| value.checked_mul(*dim))
        .ok_or(BindingError::Geometry("element_count"))?;
    let bytes = elements
        .checked_div(block_elements)
        .and_then(|blocks| blocks.checked_mul(block_bytes))
        .ok_or(BindingError::Geometry("byte_count"))?;
    Ok((block_elements, block_bytes, bytes))
}

/// The absolute byte span of a tensor, inside the data section and the file.
fn check_tensor_range(shard: &LogicalShardView<'_>, tensor: &gguf::TensorInfo) -> Result<(u64, u64), BindingError> {
    let absolute_start =
        shard.index.summary.data_start.checked_add(tensor.offset).ok_or(BindingError::Range("absolute_start"))?;
    if absolute_start < shard.index.summary.data_start {
        return Err(BindingError::Range("data_bounds"));
    }
    let absolute_end = absolute_start.checked_add(tensor.bytes).ok_or(BindingError::Range("absolute_end"))?;
    if absolute_end > shard.index.summary.file_size {
        return Err(BindingError::Range("file_bounds"));
    }
    Ok((absolute_start, absolute_end))
}

fn check_no_overlap(spans: &mut [Vec<(u64, u64)>; 2]) -> Result<(), BindingError> {
    for span_set in spans {
        span_set.sort_unstable();
        if span_set.windows(2).any(|pair| pair[0].1 > pair[1].0) {
            return Err(BindingError::Range("overlapping_tensors"));
        }
    }
    Ok(())
}

pub(super) fn plan_row(tensor: &ResolvedTensor, row: u64, expert: Option<u64>) -> Result<(u64, u64), BindingError> {
    check_rank(tensor, expert)?;
    let dimensions = &tensor.dimensions;
    let dim0 = *dimensions.first().ok_or(BindingError::Geometry("rank"))?;
    let (block_elements, block_bytes, indexed_bytes) = geometry_bytes(tensor.kind, dimensions, dim0)?;
    if tensor.byte_length == 0 || indexed_bytes != tensor.byte_length {
        return Err(BindingError::Geometry("indexed_byte_count"));
    }
    let row_bytes = (dim0 / block_elements).checked_mul(block_bytes).ok_or(BindingError::Range("row_bytes"))?;
    let relative = relative_offset(dimensions, row, expert, row_bytes)?;
    check_row_bounds(tensor, relative, row_bytes)?;
    Ok((relative, row_bytes))
}

/// The row lies inside the tensor and inside the file.
fn check_row_bounds(tensor: &ResolvedTensor, relative: u64, row_bytes: u64) -> Result<(), BindingError> {
    if row_bytes == 0 || relative.checked_add(row_bytes).is_none_or(|end| end > tensor.byte_length) {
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
    Ok(())
}

/// The rank of the tensor suits the row addressing: vectors of a plain kind, matrices, or expert stacks with an expert.
fn check_rank(tensor: &ResolvedTensor, expert: Option<u64>) -> Result<(), BindingError> {
    match (tensor.dimensions.len(), expert) {
        (1, None) if matches!(tensor.kind, 0 | 1 | 30) => Ok(()),
        (1, None) => Err(BindingError::Geometry("kind")),
        (2, None) | (3, Some(_)) => Ok(()),
        (1 | 2, Some(_)) | (3, None) => Err(BindingError::Role("rank_mismatch")),
        _ => Err(BindingError::Role("rank")),
    }
}

/// Byte offset of a row (of an expert) inside the tensor.
fn relative_offset(dimensions: &[u64], row: u64, expert: Option<u64>, row_bytes: u64) -> Result<u64, BindingError> {
    match (dimensions.len(), expert) {
        (1, None) if row == 0 => Some(0),
        (2, None) if row < dimensions[1] => row.checked_mul(row_bytes),
        (3, Some(expert)) if expert < dimensions[2] && row < dimensions[1] => expert
            .checked_mul(dimensions[1])
            .and_then(|base| base.checked_add(row))
            .and_then(|index| index.checked_mul(row_bytes)),
        (1..=3, _) => return Err(BindingError::Range("row_index")),
        _ => unreachable!("rank checked above"),
    }
    .ok_or(BindingError::Range("row_offset"))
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
