//! Shape admission for Q6_K projections, the f32 matvec and the vector add: checked byte sizes, ABI extents and launch
//! grids, plus the allocation checks that keep the matvec output from aliasing its inputs.

use super::{Error, MatvecShape, Q6KShape, Result, ffi, valid_size};

pub(super) fn q6_k_shape(rows: usize, columns: usize) -> Result<Q6KShape> {
    let (rows_abi, columns_abi) = q6_abi_extents(rows, columns)?;
    let weight_blocks = rows.checked_mul(columns / 256).ok_or(Error::InvalidQ6KProjectionShape)?;
    let weight_bytes = q6_checked_bytes(weight_blocks, 210)?;
    let activation_bytes = q6_checked_bytes(columns, 4)?;
    let output_bytes = q6_checked_bytes(rows, 4)?;
    let scratch_bytes = q6_checked_bytes(columns / 32, 36)?;
    let (quant_grid, projection_grid) = q6_grids(rows, columns)?;
    Ok(Q6KShape {
        weight_bytes,
        activation_bytes,
        output_bytes,
        scratch_bytes,
        rows: rows_abi,
        columns: columns_abi,
        quant_grid,
        projection_grid,
    })
}
/// The `u32` kernel extents of a Q6_K projection: non-empty, whole 256-value blocks, within `i32`.
fn q6_abi_extents(rows: usize, columns: usize) -> Result<(u32, u32)> {
    if rows == 0 || columns == 0 || !columns.is_multiple_of(256) {
        return Err(Error::InvalidQ6KProjectionShape);
    }
    let rows_abi = u32::try_from(rows).map_err(|_| Error::InvalidQ6KProjectionShape)?;
    let columns_abi = u32::try_from(columns).map_err(|_| Error::InvalidQ6KProjectionShape)?;
    if rows_abi > i32::MAX as u32 || columns_abi > i32::MAX as u32 {
        return Err(Error::InvalidQ6KProjectionShape);
    }
    Ok((rows_abi, columns_abi))
}
/// `elements * width` bytes, within the context's size limit.
fn q6_checked_bytes(elements: usize, width: usize) -> Result<usize> {
    let bytes = elements.checked_mul(width).ok_or(Error::InvalidQ6KProjectionShape)?;
    valid_size(bytes).map_err(|_| Error::InvalidQ6KProjectionShape)?;
    Ok(bytes)
}
/// The quantize grid and the projection CTA count (four rows per CTA below four K blocks).
fn q6_grids(rows: usize, columns: usize) -> Result<(u32, u32)> {
    let quant_grid = columns / 256;
    if quant_grid == 0 || quant_grid > i32::MAX as usize {
        return Err(Error::InvalidQ6KProjectionShape);
    }
    let small_k = columns / 256 < 4;
    let projection_ctas = if small_k { rows.div_ceil(4) } else { rows };
    if projection_ctas == 0 || projection_ctas > i32::MAX as usize {
        return Err(Error::InvalidQ6KProjectionShape);
    }
    Ok((
        u32::try_from(quant_grid).map_err(|_| Error::InvalidQ6KProjectionShape)?,
        u32::try_from(projection_ctas).map_err(|_| Error::InvalidQ6KProjectionShape)?,
    ))
}
pub(super) fn matvec_shape(rows: usize, columns: usize) -> Result<MatvecShape> {
    let rows_abi = u32::try_from(rows).map_err(|_| Error::InvalidMatvecShape)?;
    let columns_abi = u32::try_from(columns).map_err(|_| Error::InvalidMatvecShape)?;
    let matrix_bytes = matvec_bytes(rows.checked_mul(columns))?;
    let vector_bytes = matvec_bytes(Some(columns))?;
    let output_bytes = matvec_bytes(Some(rows))?;
    let grid = u64::from(rows_abi).div_ceil(128);
    if grid == 0 || grid > i32::MAX as u64 {
        return Err(Error::InvalidMatvecShape);
    }
    Ok(MatvecShape {
        matrix_bytes,
        vector_bytes,
        output_bytes,
        rows: rows_abi,
        columns: columns_abi,
        grid: u32::try_from(grid).map_err(|_| Error::InvalidMatvecShape)?,
    })
}

/// `elements * 4` bytes, within the context's size limit.
fn matvec_bytes(elements: Option<usize>) -> Result<usize> {
    let bytes = elements.and_then(|v| v.checked_mul(4)).ok_or(Error::InvalidMatvecShape)?;
    valid_size(bytes).map_err(|_| Error::InvalidMatvecShape)?;
    Ok(bytes)
}

pub(super) fn matvec_allocations(
    matrix: Option<ffi::BufferHandle>,
    vector: Option<ffi::BufferHandle>,
    output: Option<ffi::BufferHandle>,
    shape: &MatvecShape,
) -> Result<(ffi::BufferHandle, ffi::BufferHandle, ffi::BufferHandle)> {
    let matrix = matrix.ok_or(Error::ContextPoisoned)?;
    let vector = vector.ok_or(Error::ContextPoisoned)?;
    let output = output.ok_or(Error::ContextPoisoned)?;
    if matrix == output || vector == output {
        return Err(Error::OutputAliasesInput);
    }
    matrix.validate_extent(shape.matrix_bytes)?;
    vector.validate_extent(shape.vector_bytes)?;
    output.validate_extent(shape.output_bytes)?;
    Ok((matrix, vector, output))
}

// Wider integer arithmetic also covers the final partial block at u32::MAX.
pub(super) fn vector_shape(bytes: usize) -> Result<(u32, u32)> {
    if valid_size(bytes).is_err() || !bytes.is_multiple_of(4) {
        return Err(Error::InvalidVectorShape);
    }
    let count = u32::try_from(bytes / 4).map_err(|_| Error::InvalidVectorShape)?;
    let grid = u64::from(count).checked_add(127).ok_or(Error::InvalidVectorShape)? / 128;
    if grid == 0 || grid > i32::MAX as u64 {
        return Err(Error::InvalidVectorShape);
    }
    Ok((count, u32::try_from(grid).map_err(|_| Error::InvalidVectorShape)?))
}
