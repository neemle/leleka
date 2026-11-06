//! The archive records one GGUF tensor becomes: itself, or contiguous row ranges when it exceeds the part limit.

use super::{Layout, gcd};
use crate::gguf;

/// What the GGUF block geometry says about a tensor.
struct Geometry {
    elements: u64,
    block_elements: u64,
    block_bytes: u64,
}

/// How a tensor is cut: `count` parts of `rows_per_part` rows (the last may be shorter).
struct SplitPlan {
    rows: u64,
    row_elements: u64,
    rows_per_part: u64,
    count: u64,
}

pub(super) fn layout_with_limit(
    tensor: &gguf::TensorInfo,
    derived_offset: u64,
    max_part_elements: u64,
) -> Result<Vec<Layout>, String> {
    let geometry = tensor_geometry(tensor)?;
    if geometry.elements <= max_part_elements {
        return whole_layout(tensor, derived_offset, geometry.elements);
    }
    split_layouts(tensor, derived_offset, max_part_elements, &geometry)
}

/// The element count and block geometry, checked against the span the GGUF directory gives the tensor.
fn tensor_geometry(tensor: &gguf::TensorInfo) -> Result<Geometry, String> {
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
    Ok(Geometry {
        elements,
        block_elements,
        block_bytes,
    })
}

/// A tensor that fits the part limit is one record.
fn whole_layout(
    tensor: &gguf::TensorInfo,
    derived_offset: u64,
    elements: u64,
) -> Result<Vec<Layout>, String> {
    Ok(vec![Layout {
        name: tensor.name.clone(),
        dimensions: tensor.dimensions.clone(),
        source_byte_offset: 0,
        source_bytes: tensor.bytes,
        derived_offset,
        derived_bytes: elements.checked_mul(4).ok_or("F32 byte count overflow")?,
    }])
}

/// Rows per part: a multiple that keeps every part on a block boundary and under the element limit.
fn split_plan(
    tensor: &gguf::TensorInfo,
    max_part_elements: u64,
    geometry: &Geometry,
) -> Result<SplitPlan, String> {
    let (&rows, inner_dimensions) = tensor
        .dimensions
        .split_last()
        .ok_or("GGUF tensor has no dimensions")?;
    let row_elements = inner_dimensions
        .iter()
        .try_fold(1u64, |n, d| n.checked_mul(*d))
        .ok_or("GGUF tensor row size overflow")?;
    let rows_per_part = rows_per_part(tensor, row_elements, max_part_elements, geometry)?;
    let count = rows.div_ceil(rows_per_part);
    if count > 100_000 {
        return Err("KAR-2 part count exceeds tensor limit".into());
    }
    Ok(SplitPlan {
        rows,
        row_elements,
        rows_per_part,
        count,
    })
}

/// Whole rows per part: a multiple of the block alignment, under the element limit.
fn rows_per_part(
    tensor: &gguf::TensorInfo,
    row_elements: u64,
    max_part_elements: u64,
    geometry: &Geometry,
) -> Result<u64, String> {
    let alignment = geometry.block_elements.max(32);
    let row_multiple = alignment / gcd(row_elements, alignment);
    let max_rows = max_part_elements / row_elements;
    let rows_per_part = max_rows / row_multiple * row_multiple;
    if rows_per_part == 0 {
        return Err(format!(
            "{}: one GGUF row exceeds KAR-2 part limit",
            tensor.name
        ));
    }
    Ok(rows_per_part)
}

/// The derived offset at which the last part must end.
fn expected_derived_end(derived_offset: u64, geometry: &Geometry) -> Result<u64, String> {
    let bytes = geometry
        .elements
        .checked_mul(4)
        .ok_or("F32 byte count overflow")?;
    derived_offset
        .checked_add(bytes)
        .ok_or_else(|| "F32 offset overflow".into())
}

fn split_layouts(
    tensor: &gguf::TensorInfo,
    derived_offset: u64,
    max_part_elements: u64,
    geometry: &Geometry,
) -> Result<Vec<Layout>, String> {
    let plan = split_plan(tensor, max_part_elements, geometry)?;
    let mut result = Vec::with_capacity(plan.count as usize);
    let mut source_cursor = 0u64;
    let mut derived_cursor = derived_offset;
    for number in 0..plan.count {
        let cursors = (source_cursor, derived_cursor);
        let part = part_layout(tensor, geometry, &plan, number, cursors)?;
        source_cursor = source_cursor
            .checked_add(part.source_bytes)
            .ok_or("KAR part source offset overflow")?;
        derived_cursor = derived_cursor
            .checked_add(part.derived_bytes)
            .ok_or("KAR part derived offset overflow")?;
        result.push(part);
    }
    let expected_end = expected_derived_end(derived_offset, geometry)?;
    if source_cursor != tensor.bytes || derived_cursor != expected_end {
        return Err("KAR parts do not cover their GGUF tensor".into());
    }
    Ok(result)
}

/// Part `number` of the plan; `cursors` are the source and derived offsets it starts at.
fn part_layout(
    tensor: &gguf::TensorInfo,
    geometry: &Geometry,
    plan: &SplitPlan,
    number: u64,
    cursors: (u64, u64),
) -> Result<Layout, String> {
    let row_start = number * plan.rows_per_part;
    let part_rows = plan.rows.saturating_sub(row_start).min(plan.rows_per_part);
    let part_elements = plan
        .row_elements
        .checked_mul(part_rows)
        .ok_or("KAR part element count overflow")?;
    if !part_elements.is_multiple_of(geometry.block_elements) {
        return Err("KAR part does not end on a GGUF block boundary".into());
    }
    let derived_bytes = part_elements
        .checked_mul(4)
        .ok_or("KAR part F32 byte count overflow")?;
    let dimensions = part_dimensions(tensor, part_rows)?;
    Ok(Layout {
        name: part_name(tensor, number, plan.count),
        dimensions,
        source_byte_offset: cursors.0,
        source_bytes: part_elements / geometry.block_elements * geometry.block_bytes,
        derived_offset: cursors.1,
        derived_bytes,
    })
}

fn part_name(tensor: &gguf::TensorInfo, number: u64, count: u64) -> String {
    format!(
        "{}#strata-part-{:03}-of-{:03}",
        tensor.name,
        number + 1,
        count
    )
}

/// The tensor's dimensions with the outermost one replaced by the part's row count.
fn part_dimensions(tensor: &gguf::TensorInfo, part_rows: u64) -> Result<Vec<u64>, String> {
    let mut dimensions = tensor.dimensions.clone();
    *dimensions
        .last_mut()
        .ok_or("GGUF tensor has no dimensions")? = part_rows;
    Ok(dimensions)
}
