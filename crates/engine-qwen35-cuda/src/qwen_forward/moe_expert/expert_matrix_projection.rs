//! Projection of one expert matrix (Gate, Up or Down): shape and format admission, launch plan per matrix kind,
//! readback. The declared dimensions come from the binding; each matrix kind maps to exactly one launch (dense,
//! routed prepared Q8 or cached MMQ), and a kind without a plan is refused. The uncached diagnostic path uploads the
//! raw matrix here.

#[cfg(test)]
use super::TILE;
#[cfg(test)]
use super::validate_values;
use super::{
    BoundExpert, CachedMoeMatrix, Context, DEVICE_PEAK, DenseFormat, DeviceBuffer, Error, FF, ModelBinding,
    MoeExpertBlock, MoeExpertSelection, MoeExpertWeights, MoeMatrixKind, MoeMatrixRole, MoeWeightCache, N,
    ProjectionKind, ProjectionSpec, Q5KProjectionShape, Q6KProjectionShape, Result, RoutedFormat, RoutedGateUpQ8,
    Stage, binding_error, download_f32, driver_error, upload_bytes,
};

/// Shape and format of one expert matrix as the binding declares it.
#[derive(Clone, Copy)]
pub(super) struct MatrixDims {
    pub(super) columns: usize,
    pub(super) rows: usize,
    pub(super) kind: MoeMatrixKind,
}

/// A Gate, Up or Down matrix of a bound expert.
#[derive(Clone, Copy)]
pub(super) struct ExpertMatrix<'a> {
    pub(super) expert: BoundExpert<'a>,
    pub(super) role: MoeMatrixRole,
}

/// The activation a projection reads and, for a routed Gate/Up, its prepared Q8 form.
#[derive(Clone, Copy)]
pub(super) struct ExpertActivation<'a, 'ctx> {
    pub(super) buffer: &'a DeviceBuffer<'ctx>,
    pub(super) prepared: Option<&'a RoutedGateUpQ8<'ctx>>,
}

/// An expert matrix (which expert, which role) together with the shape the binding declares for it.
#[derive(Clone, Copy)]
pub(super) struct DeclaredMatrix {
    pub(super) selection: MoeExpertSelection,
    pub(super) role: MoeMatrixRole,
    pub(super) dims: MatrixDims,
}

fn matrix_dims(weights: &MoeExpertWeights, selection: MoeExpertSelection, role: MoeMatrixRole) -> Result<MatrixDims> {
    let (columns, rows) = weights.shape(selection, role).map_err(binding_error)?;
    let kind = weights.kind(selection, role).map_err(binding_error)?;
    Ok(MatrixDims { columns, rows, kind })
}

pub(super) fn gate_up_dims(
    weights: &MoeExpertWeights,
    selection: MoeExpertSelection,
    role: MoeMatrixRole,
) -> Result<MatrixDims> {
    let dims = matrix_dims(weights, selection, role)?;
    if !matches!(role, MoeMatrixRole::Gate | MoeMatrixRole::Up) || dims.rows != FF || dims.columns != N {
        return Err(Error::InvalidDimension);
    }
    Ok(dims)
}

/// The routed prepared-Q8 format of a Gate/Up matrix kind; any other kind has no prepared path.
fn prepared_routed_format(kind: MoeMatrixKind) -> Result<RoutedFormat> {
    Ok(match kind {
        MoeMatrixKind::Iq3Xxs => RoutedFormat::IQ3_XXS,
        MoeMatrixKind::Iq3S => RoutedFormat::IQ3_S,
        MoeMatrixKind::Iq2S => RoutedFormat::IQ2_S,
        MoeMatrixKind::RoutedIq4Xs => RoutedFormat::IQ4_XS,
        _ => return Err(Error::Unsupported(Stage::MoeExpert)),
    })
}

pub(super) fn gate_up_prepared_format(selection: MoeExpertSelection, kind: MoeMatrixKind) -> Result<RoutedFormat> {
    if !matches!(selection, MoeExpertSelection::Routed { .. }) {
        return Err(Error::InvalidDimension);
    }
    prepared_routed_format(kind)
}

/// Uploads the raw matrix bytes of the uncached diagnostic path after the block matches the declared shape.
fn upload_raw_matrix<'ctx>(
    context: &'ctx Context<'_>,
    binding: &ModelBinding,
    weights: &MoeExpertWeights,
    (selection, role): (MoeExpertSelection, MoeMatrixRole),
    dims: MatrixDims,
) -> Result<DeviceBuffer<'ctx>> {
    let block: MoeExpertBlock = binding
        .moe_expert_block(
            weights,
            selection,
            role,
            crate::model_binding::weight_binding::MoeRows { first: 0, count: dims.rows },
        )
        .map_err(binding_error)?;
    if block.kind() != dims.kind || block.columns() != dims.columns || block.rows() != dims.rows {
        return Err(Error::InvalidDimension);
    }
    upload_bytes(context, block.bytes())
}

fn project_into(
    context: &Context<'_>,
    matrix: CachedMoeMatrix<'_, '_>,
    declared: DeclaredMatrix,
    activation: ExpertActivation<'_, '_>,
    output: &mut DeviceBuffer<'_>,
) -> Result<Box<[f32]>> {
    let DeclaredMatrix { selection, role, dims } = declared;
    match activation.prepared {
        Some(prepared) => {
            if !matches!(selection, MoeExpertSelection::Routed { .. })
                || !matches!(role, MoeMatrixRole::Gate | MoeMatrixRole::Up)
                || dims.rows != FF
                || dims.columns != N
            {
                return Err(Error::InvalidDimension);
            }
            let format = prepared_routed_format(dims.kind)?;
            launch_cached_prepared(context, matrix, prepared, output, format)?;
        }
        None => {
            launch_cached_projection(context, dims, matrix, activation.buffer, output)?;
        }
    }
    download_f32(output, dims.rows)
}

/// Releases the projection output and the optional owned matrix; the primary result wins over cleanup failures.
fn close_projection(
    result: Result<Box<[f32]>>,
    output: DeviceBuffer<'_>,
    owned: Option<DeviceBuffer<'_>>,
) -> Result<Box<[f32]>> {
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

fn allocate_output<'ctx>(context: &'ctx Context<'_>, rows: usize) -> Result<DeviceBuffer<'ctx>> {
    let output_bytes = rows.checked_mul(4).ok_or(Error::Overflow)?;
    context.allocate(output_bytes).map_err(driver_error)
}

pub(super) fn project_matrix(
    context: &Context<'_>,
    requested: ExpertMatrix<'_>,
    activation: ExpertActivation<'_, '_>,
    cache: Option<&mut MoeWeightCache<'_>>,
) -> Result<Box<[f32]>> {
    let ExpertMatrix { expert: BoundExpert { binding, weights, selection }, role } = requested;
    let dims = matrix_dims(weights, selection, role)?;
    if ![FF, N].contains(&dims.rows) {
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
            owned = Some(upload_raw_matrix(context, binding, weights, (selection, role), dims)?);
            CachedMoeMatrix::Raw(owned.as_ref().ok_or(Error::IdentityMismatch)?)
        }
    };
    let mut output = allocate_output(context, dims.rows)?;
    let declared = DeclaredMatrix { selection, role, dims };
    let result = project_into(context, matrix, declared, activation, &mut output);
    close_projection(result, output, owned)
} // Retained legacy 64-row transport reference for its original refusal tests.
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
    candidate.try_reserve_exact(rows).map_err(|_| Error::InputAllocation)?;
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
        other => qwen4_dual_format_kind(other),
    }
}
/// The matrix kind and shape of a format of the Qwen4-35B files, laid out in its geometry.
fn qwen4_dual_format_kind(format: leleka_cuda_driver::MmqFormat) -> (MoeMatrixKind, usize, usize) {
    use leleka_cuda_driver::MmqFormat as F;
    match format {
        F::Iq2XxsGateUp => (MoeMatrixKind::Iq2Xxs, QWEN4.ff, QWEN4.n),
        F::Iq2XsGateUp => (MoeMatrixKind::Iq2Xs, QWEN4.ff, QWEN4.n),
        F::Iq3XxsDown => (MoeMatrixKind::Iq3Xxs, QWEN4.n, QWEN4.ff),
        F::Iq3SDown => (MoeMatrixKind::Iq3S, QWEN4.n, QWEN4.ff),
        F::Iq2SDown => (MoeMatrixKind::Iq2S, QWEN4.n, QWEN4.ff),
        F::Iq1MGateUp => (MoeMatrixKind::Iq1M, QWEN4.ff, QWEN4.n),
        F::Q8GateUp | F::Q8Down | F::TrellisGateUp | F::TrellisDown => weight_file_format_kind(format),
        _ => unreachable!("a Flash-Next format is the arm of `dual_format_kind`"),
    }
}
/// `qwen4_dual_format_kind` of a format of expert weight files.
fn weight_file_format_kind(format: leleka_cuda_driver::MmqFormat) -> (MoeMatrixKind, usize, usize) {
    use leleka_cuda_driver::MmqFormat as F;
    let q8 = matches!(format, F::Q8GateUp | F::Q8Down);
    let kind = if q8 { MoeMatrixKind::Q8_0 } else { MoeMatrixKind::TrellisRows };
    let down = matches!(format, F::Q8Down | F::TrellisDown);
    if down { (kind, QWEN4.n, QWEN4.ff) } else { (kind, QWEN4.ff, QWEN4.n) }
}
/// The native routed format of a dual owner; `None` for a format with no native (non-grouped) kernel.
pub(super) fn dual_routed_format(format: leleka_cuda_driver::MmqFormat) -> Option<RoutedFormat> {
    use leleka_cuda_driver::MmqFormat as F;
    Some(match format {
        F::Iq3XxsGateUp | F::Iq3XxsDown => RoutedFormat::IQ3_XXS,
        F::Iq2SGateUp | F::Iq2SDown => RoutedFormat::IQ2_S,
        F::Iq3SGateUp | F::Iq3SDown => RoutedFormat::IQ3_S,
        F::Iq4XsGateUp => RoutedFormat::IQ4_XS,
        F::Iq4NlGateUp | F::Iq4NlDown => RoutedFormat::IQ4_NL,
        F::Q2Down => RoutedFormat::Q2_0,
        F::Iq2XxsGateUp | F::Iq2XsGateUp | F::Iq1MGateUp | F::Q8GateUp | F::Q8Down => return None,
        F::TrellisGateUp | F::TrellisDown => return None,
    })
}
/// The dimensions of the Qwen4-35B kernel set.
const QWEN4: leleka_cuda_driver::Dims = leleka_cuda_driver::QWEN4_35B.geometry.dims();
pub(super) fn launch_cached_projection(
    context: &Context<'_>,
    dims: MatrixDims,
    matrix: CachedMoeMatrix<'_, '_>,
    activation: &DeviceBuffer<'_>,
    output: &mut DeviceBuffer<'_>,
) -> Result<()> {
    match matrix {
        CachedMoeMatrix::Raw(raw) => launch_projection(context, dims, raw, activation, output),
        CachedMoeMatrix::Dual(format, owner) => {
            if dual_format_kind(format) != (dims.kind, dims.rows, dims.columns) {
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
        CachedMoeMatrix::Raw(raw) => {
            context.project_routed_gate_up_prepared(raw, prepared, output, format).map_err(driver_error)
        }
        CachedMoeMatrix::Dual(actual, owner) => {
            if dual_routed_format(actual) != Some(format)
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
            owner.native_gate_up_prepared(prepared, output).map_err(driver_error)
        }
    }
}
enum Launch {
    Q5K,
    Q6K,
    Plain(ProjectionKind),
}

fn dense_format(kind: MoeMatrixKind) -> Option<DenseFormat> {
    use MoeMatrixKind as K;
    match kind {
        K::Q4K => Some(DenseFormat::Q4_K),
        K::DenseIq4Xs => Some(DenseFormat::IQ4_XS),
        K::Q8_0 => Some(DenseFormat::Q8_0),
        K::DenseIq4Nl => Some(DenseFormat::IQ4_NL),
        _ => None,
    }
}

fn routed_projection_format(kind: MoeMatrixKind) -> Option<RoutedFormat> {
    use MoeMatrixKind as K;
    match kind {
        K::Iq3Xxs => Some(RoutedFormat::IQ3_XXS),
        K::Iq3S => Some(RoutedFormat::IQ3_S),
        K::Iq2S => Some(RoutedFormat::IQ2_S),
        K::RoutedIq4Xs => Some(RoutedFormat::IQ4_XS),
        K::RoutedIq4Nl => Some(RoutedFormat::IQ4_NL),
        K::Q2_0 => Some(RoutedFormat::Q2_0),
        _ => None,
    }
}

/// How a matrix kind is launched; every kind of the binding has exactly one plan.
fn launch_plan(kind: MoeMatrixKind) -> Option<Launch> {
    match kind {
        MoeMatrixKind::Q5K => Some(Launch::Q5K),
        MoeMatrixKind::Q6K => Some(Launch::Q6K),
        _ => dense_format(kind)
            .map(|format| Launch::Plain(ProjectionKind::Dense(format)))
            .or_else(|| routed_projection_format(kind).map(|format| Launch::Plain(ProjectionKind::Routed(format)))),
    }
}
pub(super) fn launch_projection(
    context: &Context<'_>,
    dims: MatrixDims,
    matrix: &DeviceBuffer<'_>,
    activation: &DeviceBuffer<'_>,
    output: &mut DeviceBuffer<'_>,
) -> Result<()> {
    let MatrixDims { columns, rows, kind } = dims;
    let Some(plan) = launch_plan(kind) else {
        return Err(Error::Unsupported(Stage::MoeExpert));
    };
    match plan {
        Launch::Q5K => {
            context.q5_k_q8_1(matrix, activation, output, Q5KProjectionShape { rows, columns }).map_err(driver_error)
        }
        Launch::Q6K => {
            context.q6_k_q8_1(matrix, activation, output, Q6KProjectionShape { rows, columns }).map_err(driver_error)
        }
        Launch::Plain(projection) => context
            .project_q8_1(matrix, activation, output, ProjectionSpec { kind: projection, rows, columns })
            .map_err(driver_error),
    }
}
pub(super) fn admit_budget(allocated: usize, budget: usize) -> Result<()> {
    if allocated.checked_add(DEVICE_PEAK).ok_or(Error::Overflow)? > budget {
        return Err(Error::InputAllocation);
    }
    Ok(())
}
