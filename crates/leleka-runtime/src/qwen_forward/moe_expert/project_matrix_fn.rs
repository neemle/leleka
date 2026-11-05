//! Moved out of the parent module by STRA-338: fn project_matrix, fn collect_rows, fn dual_format_kind, fn dual_routed_format, fn launch_cached_projection, fn launch_cached_prepared ....

#[allow(unused_imports)]
use super::*;

#[allow(clippy::too_many_arguments)]
pub(super) fn project_matrix(
    context: &Context<'_>,
    binding: &ModelBinding,
    weights: &MoeExpertWeights,
    selection: MoeExpertSelection,
    role: MoeMatrixRole,
    activation: &DeviceBuffer<'_>,
    cache: Option<&mut MoeWeightCache<'_>>,
    prepared: Option<&RoutedGateUpQ8<'_>>,
) -> Result<Box<[f32]>> {
    let (columns, rows) = weights.shape(selection, role).map_err(binding_error)?;
    let expected_kind = weights.kind(selection, role).map_err(binding_error)?;
    if ![FF, N].contains(&rows) {
        return Err(Error::InvalidDimension);
    }
    let owned;
    let matrix = match cache {
        Some(cache) => {
            owned = None;
            cache.validate(binding, context)?;
            cache.matrix(binding, weights, selection, role)?
        }
        None => {
            let block: MoeExpertBlock = binding
                .moe_expert_block(weights, selection, role, 0, rows)
                .map_err(binding_error)?;
            if block.kind() != expected_kind || block.columns() != columns || block.rows() != rows {
                return Err(Error::InvalidDimension);
            }
            owned = Some(upload_bytes(context, block.bytes())?);
            CachedMoeMatrix::Raw(owned.as_ref().ok_or(Error::IdentityMismatch)?)
        }
    };
    let output_bytes = rows.checked_mul(4).ok_or(Error::Overflow)?;
    let mut output = context.allocate(output_bytes).map_err(driver_error)?;
    let result = (|| {
        if let Some(prepared) = prepared {
            if !matches!(selection, MoeExpertSelection::Routed { .. })
                || !matches!(role, MoeMatrixRole::Gate | MoeMatrixRole::Up)
                || rows != FF
                || columns != N
            {
                return Err(Error::InvalidDimension);
            }
            let format = match expected_kind {
                MoeMatrixKind::Iq3Xxs => RoutedFormat::IQ3_XXS,
                MoeMatrixKind::Iq3S => RoutedFormat::IQ3_S,
                MoeMatrixKind::Iq2S => RoutedFormat::IQ2_S,
                MoeMatrixKind::RoutedIq4Xs => RoutedFormat::IQ4_XS,
                _ => return Err(Error::Unsupported(Stage::MoeExpert)),
            };
            launch_cached_prepared(context, matrix, prepared, &mut output, format)?;
        } else {
            launch_cached_projection(
                context,
                expected_kind,
                matrix,
                activation,
                &mut output,
                rows,
                columns,
            )?;
        }
        download_f32(&output, rows)
    })();
    let output_close = output.release().map_err(driver_error);
    let matrix_close = match owned {
        Some(matrix) => matrix.release().map_err(driver_error),
        None => Ok(()),
    };
    let values = result?;
    output_close?;
    matrix_close?;
    Ok(values)
}
// Retained legacy 64-row transport reference for its original refusal tests.
// Production projects the complete matrix above, without host projection/math.
#[cfg(test)]
pub(super) fn collect_rows(
    rows: usize,
    mut read: impl FnMut(usize, usize) -> Result<Box<[f32]>>,
) -> Result<Box<[f32]>> {
    if ![FF, N].contains(&rows) {
        return Err(Error::InvalidDimension);
    }
    let mut candidate = Vec::new();
    candidate
        .try_reserve_exact(rows)
        .map_err(|_| Error::InputAllocation)?;
    for first in (0..rows).step_by(TILE) {
        let count = TILE.min(rows - first);
        let values = read(first, count)?;
        validate_values(&values, count)?;
        candidate.extend_from_slice(&values);
    }
    Ok(candidate.into_boxed_slice())
}
pub(super) fn dual_format_kind(format: leleka_cuda_driver::MmqFormat) -> (MoeMatrixKind, usize, usize) {
    use leleka_cuda_driver::MmqFormat as F;
    match format {
        F::Iq3XxsGateUp => (MoeMatrixKind::Iq3Xxs, FF, N),
        F::Iq2SGateUp => (MoeMatrixKind::Iq2S, FF, N),
        F::Iq3SGateUp => (MoeMatrixKind::Iq3S, FF, N),
        F::Iq4XsGateUp => (MoeMatrixKind::RoutedIq4Xs, FF, N),
        F::Iq4NlGateUp => (MoeMatrixKind::RoutedIq4Nl, FF, N),
        F::Iq4NlDown => (MoeMatrixKind::RoutedIq4Nl, N, FF),
        F::Q2Down => (MoeMatrixKind::Q2_0, N, FF),
    }
}
pub(super) fn dual_routed_format(format: leleka_cuda_driver::MmqFormat) -> RoutedFormat {
    use leleka_cuda_driver::MmqFormat as F;
    match format {
        F::Iq3XxsGateUp => RoutedFormat::IQ3_XXS,
        F::Iq2SGateUp => RoutedFormat::IQ2_S,
        F::Iq3SGateUp => RoutedFormat::IQ3_S,
        F::Iq4XsGateUp => RoutedFormat::IQ4_XS,
        F::Iq4NlGateUp => RoutedFormat::IQ4_NL,
        F::Iq4NlDown => RoutedFormat::IQ4_NL,
        F::Q2Down => RoutedFormat::Q2_0,
    }
}
#[allow(clippy::too_many_arguments)]
pub(super) fn launch_cached_projection(
    context: &Context<'_>,
    kind: MoeMatrixKind,
    matrix: CachedMoeMatrix<'_, '_>,
    activation: &DeviceBuffer<'_>,
    output: &mut DeviceBuffer<'_>,
    rows: usize,
    columns: usize,
) -> Result<()> {
    match matrix {
        CachedMoeMatrix::Raw(raw) => {
            launch_projection(context, kind, raw, activation, output, rows, columns)
        }
        CachedMoeMatrix::Dual(format, owner) => {
            if dual_format_kind(format) != (kind, rows, columns) {
                return Err(Error::IdentityMismatch);
            }
            owner.native_q8_1(activation, output).map_err(driver_error)
        }
    }
}
pub(super) fn launch_cached_prepared(
    context: &Context<'_>,
    matrix: CachedMoeMatrix<'_, '_>,
    prepared: &RoutedGateUpQ8<'_>,
    output: &mut DeviceBuffer<'_>,
    format: RoutedFormat,
) -> Result<()> {
    match matrix {
        CachedMoeMatrix::Raw(raw) => context
            .project_routed_gate_up_prepared(raw, prepared, output, format)
            .map_err(driver_error),
        CachedMoeMatrix::Dual(actual, owner) => {
            if dual_routed_format(actual) != format
                || !matches!(
                    actual,
                    leleka_cuda_driver::MmqFormat::Iq3XxsGateUp
                        | leleka_cuda_driver::MmqFormat::Iq2SGateUp
                        | leleka_cuda_driver::MmqFormat::Iq3SGateUp
                        | leleka_cuda_driver::MmqFormat::Iq4XsGateUp
                        | leleka_cuda_driver::MmqFormat::Iq4NlGateUp
                )
            {
                return Err(Error::IdentityMismatch);
            }
            owner
                .native_gate_up_prepared(prepared, output)
                .map_err(driver_error)
        }
    }
}
pub(super) fn launch_projection(
    context: &Context<'_>,
    kind: MoeMatrixKind,
    matrix: &DeviceBuffer<'_>,
    activation: &DeviceBuffer<'_>,
    output: &mut DeviceBuffer<'_>,
    rows: usize,
    columns: usize,
) -> Result<()> {
    use MoeMatrixKind as K;
    let projection = match kind {
        K::Q5K => {
            return context
                .q5_k_q8_1(
                    matrix,
                    activation,
                    output,
                    Q5KProjectionShape { rows, columns },
                )
                .map_err(driver_error);
        }
        K::Q6K => {
            return context
                .q6_k_q8_1(
                    matrix,
                    activation,
                    output,
                    Q6KProjectionShape { rows, columns },
                )
                .map_err(driver_error);
        }
        K::Q4K => ProjectionKind::Dense(DenseFormat::Q4_K),
        K::DenseIq4Xs => ProjectionKind::Dense(DenseFormat::IQ4_XS),
        K::Q8_0 => ProjectionKind::Dense(DenseFormat::Q8_0),
        K::DenseIq4Nl => ProjectionKind::Dense(DenseFormat::IQ4_NL),
        K::Iq3Xxs => ProjectionKind::Routed(RoutedFormat::IQ3_XXS),
        K::Iq3S => ProjectionKind::Routed(RoutedFormat::IQ3_S),
        K::Iq2S => ProjectionKind::Routed(RoutedFormat::IQ2_S),
        K::RoutedIq4Xs => ProjectionKind::Routed(RoutedFormat::IQ4_XS),
        K::RoutedIq4Nl => ProjectionKind::Routed(RoutedFormat::IQ4_NL),
        K::Q2_0 => ProjectionKind::Routed(RoutedFormat::Q2_0),
    };
    context
        .project_q8_1(
            matrix,
            activation,
            output,
            ProjectionSpec {
                kind: projection,
                rows,
                columns,
            },
        )
        .map_err(driver_error)
}
pub(super) fn admit_budget(allocated: usize, budget: usize) -> Result<()> {
    if allocated.checked_add(DEVICE_PEAK).ok_or(Error::Overflow)? > budget {
        return Err(Error::InputAllocation);
    }
    Ok(())
}
