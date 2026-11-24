//! Device projections of the QSA index path: dispatch by matrix layout, project an input column through the lease,
//! the resident cache or an uploaded matrix, and the Out projection. A device failure marks the transport failed.

use super::{
    Bf16ProjectionShape, Cell, Context, DenseFormat, DenseWeightCache, DeviceBuffer, DriverError, Error, ModelBinding,
    ProjectionKind, ProjectionSpec, Q5KProjectionShape, Q6KProjectionShape, QsaGated, QsaInputLease, QsaMatrixKind,
    QsaMatrixRole, QsaWeights, Result, allocate, device_peak, download, driver_error, project, validate_values,
};
use crate::qwen_forward::gdn::LeaseClaim;

/// The device shape of one QSA projection: the quantization kind of its matrix, the columns it reads and the rows it
/// produces.
#[derive(Clone, Copy)]
pub(super) struct QsaMatrixLayout {
    pub(super) kind: QsaMatrixKind,
    pub(super) columns: usize,
    pub(super) rows: usize,
}

/// The device context, the model binding and the layer weights a QSA projection runs with.
#[derive(Clone, Copy)]
pub(in super::super) struct QsaLayerProjection<'a, 'd> {
    pub(in super::super) context: &'a Context<'d>,
    pub(in super::super) binding: &'a ModelBinding,
    pub(in super::super) weights: &'a QsaWeights,
}

/// Where a QSA projection may read its operands from: the resident weight cache and the reused input lease; either
/// may be absent.
#[derive(Clone, Copy)]
pub(super) struct ProjectionSources<'a, 'x, 'slot, 'source, 'ctx> {
    pub(super) cache: Option<&'a DenseWeightCache<'x>>,
    pub(super) lease: Option<&'a QsaInputLease<'slot, 'source, 'ctx>>,
}

pub(super) fn dispatch_projection(
    context: &Context<'_>,
    matrix: &DeviceBuffer<'_>,
    a: &DeviceBuffer<'_>,
    y: &mut DeviceBuffer<'_>,
    layout: QsaMatrixLayout,
) -> std::result::Result<(), DriverError> {
    let QsaMatrixLayout { kind, columns, rows } = layout;
    match kind {
        QsaMatrixKind::Bf16 => context.bf16_f32(matrix, a, y, Bf16ProjectionShape { rows, columns }),
        QsaMatrixKind::Q5K => context.q5_k_q8_1(matrix, a, y, Q5KProjectionShape { rows, columns }),
        QsaMatrixKind::Q6K => context.q6_k_q8_1(matrix, a, y, Q6KProjectionShape { rows, columns }),
        kind => context.project_q8_1(
            matrix,
            a,
            y,
            ProjectionSpec {
                rows,
                columns,
                kind: ProjectionKind::Dense(match kind {
                    QsaMatrixKind::Q4K => DenseFormat::Q4_K,
                    QsaMatrixKind::Iq4Xs => DenseFormat::IQ4_XS,
                    _ => return Err(DriverError::InvalidProjectionShape),
                }),
            },
        ),
    }
}

/// The projection of one column: through the matrix the lease or the cache holds, or by the plain uploaded path.
pub(super) fn project_input(
    layer: QsaLayerProjection<'_, '_>,
    role: QsaMatrixRole,
    x: &[f32],
    sources: ProjectionSources<'_, '_, '_, '_, '_>,
) -> Result<Box<[f32]>> {
    let QsaLayerProjection { context, binding, weights } = layer;
    let ProjectionSources { cache, lease } = sources;
    let Some(source) = lease else {
        return project(layer, role, x, cache);
    };
    let (columns, rows) = weights.shape(role);
    validate_values(x, columns)?;
    source.buffer(&LeaseClaim { binding: &binding.identity(), context, layer: weights.layer(), source: x }, role)?;
    let cache = cache.ok_or(Error::IdentityMismatch)?;
    let entry = cache.qsa(binding, weights.layer())?;
    if !weights.matches(&binding.identity(), weights.layer()) || !std::ptr::eq(entry.weights.as_ref(), weights) {
        return Err(Error::IdentityMismatch);
    }
    let (matrix, kind) = cache.qsa_matrix(entry, role)?;
    project_input_numeric(context, matrix, QsaMatrixLayout { kind, columns, rows }, source)
}

pub(super) fn project_input_numeric(
    context: &Context<'_>,
    matrix: &DeviceBuffer<'_>,
    layout: QsaMatrixLayout,
    source: &QsaInputLease<'_, '_, '_>,
) -> Result<Box<[f32]>> {
    let activation = source.activation(context, layout.columns)?;
    project_device(context, matrix, activation, layout, source.failure_flag())
}

pub(in super::super) fn project_cached_out(
    context: &Context<'_>,
    binding: &ModelBinding,
    weights: &QsaWeights,
    gated: &QsaGated<'_>,
    cache: &DenseWeightCache<'_>,
) -> Result<Box<[f32]>> {
    let failed = cache.transport_failure_flag(binding, context)?;
    let entry = cache.qsa(binding, weights.layer())?;
    if !weights.matches(&binding.identity(), weights.layer())
        || !std::ptr::eq(entry.weights.as_ref(), weights)
        || weights.shape(QsaMatrixRole::Out) != (6144, 2560)
    {
        return Err(Error::IdentityMismatch);
    }
    let (matrix, kind) = cache.qsa_matrix(entry, QsaMatrixRole::Out)?;
    project_out_numeric(context, matrix, kind, gated, &failed)
}

pub(in super::super) fn project_out_numeric(
    context: &Context<'_>,
    matrix: &DeviceBuffer<'_>,
    kind: QsaMatrixKind,
    gated: &QsaGated<'_>,
    failed: &Cell<bool>,
) -> Result<Box<[f32]>> {
    // The producer owns this buffer and its full finite readback together.
    validate_values(gated.values(), 6144)?;
    let activation = gated.buffer(context)?;
    project_device(context, matrix, activation, QsaMatrixLayout { kind, columns: 6144, rows: 2560 }, failed)
}

pub(super) fn project_device(
    context: &Context<'_>,
    matrix: &DeviceBuffer<'_>,
    activation: &DeviceBuffer<'_>,
    layout: QsaMatrixLayout,
    failed: &Cell<bool>,
) -> Result<Box<[f32]>> {
    let rows = layout.rows;
    if failed.get() {
        return Err(Error::CudaExecution);
    }
    let mut output = allocate(context, rows).inspect_err(|error| note_failure(error, failed))?;
    let operation = (|| {
        dispatch_projection(context, matrix, activation, &mut output, layout).map_err(driver_error)?;
        download(&output, rows)
    })();
    let cleanup = output.release().map_err(driver_error);
    if matches!(operation, Err(Error::CudaExecution)) || cleanup.is_err() {
        failed.set(true);
    }
    let values = operation?;
    cleanup?;
    Ok(values)
}

/// A device failure marks the projection transport failed.
fn note_failure(error: &Error, failed: &Cell<bool>) {
    if *error == Error::CudaExecution {
        failed.set(true);
    }
}

pub(in super::super) fn admit_budget(context: &Context<'_>) -> Result<()> {
    if context
        .allocated_bytes()
        .checked_add(device_peak(context.serving_geometry().cells()))
        .is_none_or(|n| n > context.budget_bytes())
    {
        return Err(Error::InputAllocation);
    }
    Ok(())
}
