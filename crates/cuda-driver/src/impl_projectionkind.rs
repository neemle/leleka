//! Moved out of the parent module by STRA-338: impl ProjectionKind, fn q4_k_native_indices_fit, fn projection_shape, fn projection_ranges, fn q5_k_shape.

#[allow(unused_imports)]
use super::*;

impl ProjectionKind {
    pub(super) fn layout(self) -> (usize, usize, usize, Option<usize>) {
        use DenseFormat as D;
        use RoutedFormat as R;
        match self {
            Self::Dense(D::Q8_0) => (0, 32, 34, Some(1024)),
            Self::Dense(D::Q4_K) => (1, 256, 144, Some(2048)),
            Self::Routed(R::IQ3_XXS) => (2, 256, 98, None),
            Self::Routed(R::IQ3_S) => (3, 256, 110, None),
            Self::Routed(R::IQ2_S) => (4, 256, 82, None),
            Self::Dense(D::IQ4_NL) => (5, 32, 18, Some(2048)),
            Self::Routed(R::IQ4_NL) => (5, 32, 18, None),
            Self::Dense(D::IQ4_XS) => (6, 256, 136, Some(4096)),
            Self::Routed(R::IQ4_XS) => (6, 256, 136, None),
            Self::Routed(R::Q2_0) => (7, 64, 18, None),
        }
    }
    pub(super) fn weight_alignment(self) -> u64 {
        // Native Q4_K half2/u32 fields and IQ4_XS qs at offset8 require
        // aligned 32-bit loads. The remaining packed blocks use halfwords.
        match self {
            Self::Dense(DenseFormat::Q4_K | DenseFormat::IQ4_XS)
            | Self::Routed(RoutedFormat::IQ4_XS) => 4,
            _ => 2,
        }
    }
    pub(super) fn required_modes(self) -> (Option<Self>, Option<Self>) {
        match self {
            Self::Dense(DenseFormat::IQ4_NL) | Self::Routed(RoutedFormat::IQ4_NL) => (
                Some(Self::Dense(DenseFormat::IQ4_NL)),
                Some(Self::Routed(RoutedFormat::IQ4_NL)),
            ),
            Self::Dense(DenseFormat::IQ4_XS) | Self::Routed(RoutedFormat::IQ4_XS) => (
                Some(Self::Dense(DenseFormat::IQ4_XS)),
                Some(Self::Routed(RoutedFormat::IQ4_XS)),
            ),
            Self::Dense(_) => (Some(self), None),
            Self::Routed(_) => (None, Some(self)),
        }
    }
}

// The Q4_K PTX forms signed 32-bit packed-byte offsets, including the
// three-row arms of its four-row CTA when N < 2048. Those offsets are
// calculated before per-row guards, so admission must cover the padded
// launch rows, not only the final caller-visible row.
pub(super) fn q4_k_native_indices_fit(rows: usize, columns: usize) -> bool {
    const Q4_K_BLOCK: usize = 256;
    const Q4_K_BLOCK_BYTES: usize = 144;
    const Q4_K_ROWS_PER_CTA_SMALL: usize = 4;

    if rows == 0 || columns == 0 || !columns.is_multiple_of(Q4_K_BLOCK) {
        return false;
    }

    let rows_per_cta = if columns < 2048 {
        Q4_K_ROWS_PER_CTA_SMALL
    } else {
        1
    };
    let last_cta_base_row = match rows
        .div_ceil(rows_per_cta)
        .checked_sub(1)
        .and_then(|index| index.checked_mul(rows_per_cta))
    {
        Some(value) => value,
        None => return false,
    };
    // PTX materializes row, row+1, row+2, and row+3 offsets even for the
    // one-row large-N launch; the invalid output arms are only guarded later.
    let last_computed_row = match last_cta_base_row.checked_add(3) {
        Some(value) if value <= i32::MAX as usize => value,
        _ => return false,
    };
    let blocks_per_row = columns / Q4_K_BLOCK;
    // Each lane group starts at r362=0..7 and advances by eight until its
    // index is >= B. The largest final, subsequently unconsumed index is
    // B+7; this also covers the single small-N path's common increment.
    let loop_advance_blocks = match blocks_per_row.checked_add(7) {
        Some(value) => value,
        None => return false,
    };
    let last_executed_block_offset = match last_computed_row
        .checked_mul(blocks_per_row)
        .and_then(|row_base| row_base.checked_add(loop_advance_blocks))
    {
        Some(value) => value,
        None => return false,
    };
    let last_signed_byte_offset = match last_executed_block_offset.checked_mul(Q4_K_BLOCK_BYTES) {
        Some(value) => value,
        None => return false,
    };
    last_signed_byte_offset <= i32::MAX as usize
}

pub(super) fn projection_shape(spec: ProjectionSpec) -> Result<ProjectionShape> {
    let invalid = Error::InvalidProjectionShape;
    let (_, block, bytes, small) = spec.kind.layout();
    let (m, n) = (spec.rows, spec.columns);
    if m == 0
        || n == 0
        || m > i32::MAX as usize
        || n > i32::MAX as usize
        || !n.is_multiple_of(block)
        || !n.is_multiple_of(32)
    {
        return Err(invalid);
    }
    let bounded = |value: Option<usize>| -> Result<usize> {
        let value = value.ok_or(Error::InvalidProjectionShape)?;
        valid_size(value).map_err(|_| Error::InvalidProjectionShape)?;
        Ok(value)
    };
    let weight_bytes = bounded(m.checked_mul(n / block).and_then(|v| v.checked_mul(bytes)))?;
    if spec.kind == ProjectionKind::Dense(DenseFormat::Q4_K) && !q4_k_native_indices_fit(m, n) {
        return Err(invalid);
    }
    let activation_bytes = bounded(n.checked_mul(4))?;
    let output_bytes = bounded(m.checked_mul(4))?;
    let scratch_bytes = bounded((n / 32).checked_mul(36))?;
    let temporary_bytes = bounded(scratch_bytes.checked_add(4))?;
    let quant_grid = u32::try_from(n.div_ceil(256)).map_err(|_| Error::InvalidProjectionShape)?;
    let grid = if small.is_none_or(|limit| n < limit) {
        m.div_ceil(4)
    } else {
        m
    };
    let projection_grid = u32::try_from(grid).map_err(|_| Error::InvalidProjectionShape)?;
    Ok(ProjectionShape {
        weight_bytes,
        activation_bytes,
        output_bytes,
        scratch_bytes,
        temporary_bytes,
        rows: m as u32,
        columns: n as u32,
        quant_grid,
        projection_grid,
    })
}

// Pure structural admission shared by production and the private mock caller.
// No availability bypass, Driver call, cache publication or budget mutation.
pub(super) fn projection_ranges(
    kind: ProjectionKind,
    shape: &ProjectionShape,
    handles: [ffi::BufferHandle; 3],
) -> Result<()> {
    for (handle, bytes, alignment) in [
        (handles[0], shape.weight_bytes, kind.weight_alignment()),
        (handles[1], shape.activation_bytes, 4),
        (handles[2], shape.output_bytes, 4),
    ] {
        handle.validate_projection_extent(bytes, alignment)?;
    }
    if handles[2].overlaps(shape.output_bytes, handles[0], shape.weight_bytes)
        || handles[2].overlaps(shape.output_bytes, handles[1], shape.activation_bytes)
    {
        return Err(Error::OutputAliasesInput);
    }
    Ok(())
}

pub(super) fn q5_k_shape(rows: usize, columns: usize) -> Result<Q5KShape> {
    if rows == 0 || columns == 0 || !columns.is_multiple_of(256) {
        return Err(Error::InvalidQ5KProjectionShape);
    }
    let rows_abi = u32::try_from(rows).map_err(|_| Error::InvalidQ5KProjectionShape)?;
    let columns_abi = u32::try_from(columns).map_err(|_| Error::InvalidQ5KProjectionShape)?;
    if rows_abi > i32::MAX as u32 || columns_abi > i32::MAX as u32 {
        return Err(Error::InvalidQ5KProjectionShape);
    }
    let checked_bytes = |elements: usize, width: usize| -> Result<usize> {
        let bytes = elements
            .checked_mul(width)
            .ok_or(Error::InvalidQ5KProjectionShape)?;
        valid_size(bytes).map_err(|_| Error::InvalidQ5KProjectionShape)?;
        Ok(bytes)
    };
    let weight_blocks = rows
        .checked_mul(columns / 256)
        .ok_or(Error::InvalidQ5KProjectionShape)?;
    let weight_bytes = checked_bytes(weight_blocks, 176)?;
    let activation_bytes = checked_bytes(columns, 4)?;
    let output_bytes = checked_bytes(rows, 4)?;
    let scratch_bytes = checked_bytes(columns / 32, 36)?;
    let quant_grid = columns / 256;
    if quant_grid == 0 || quant_grid > i32::MAX as usize {
        return Err(Error::InvalidQ5KProjectionShape);
    }
    let small_k = columns / 256 < 8;
    let projection_ctas = if small_k { rows.div_ceil(4) } else { rows };
    if projection_ctas == 0 || projection_ctas > i32::MAX as usize {
        return Err(Error::InvalidQ5KProjectionShape);
    }
    Ok(Q5KShape {
        weight_bytes,
        activation_bytes,
        output_bytes,
        scratch_bytes,
        rows: rows_abi,
        columns: columns_abi,
        quant_grid: u32::try_from(quant_grid).map_err(|_| Error::InvalidQ5KProjectionShape)?,
        projection_grid: u32::try_from(projection_ctas)
            .map_err(|_| Error::InvalidQ5KProjectionShape)?,
    })
}
