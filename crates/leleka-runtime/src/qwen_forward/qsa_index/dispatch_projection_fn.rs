//! Moved out of the parent module by STRA-338: fn dispatch_projection, fn project_input_columns, fn project_input, fn project_input_numeric, fn project_cached_out, fn project_out_numeric ....

#[allow(unused_imports)]
use super::*;


pub(super) fn dispatch_projection(
    context: &Context<'_>,
    matrix: &DeviceBuffer<'_>,
    a: &DeviceBuffer<'_>,
    y: &mut DeviceBuffer<'_>,
    kind: QsaMatrixKind,
    c: usize,
    r: usize,
) -> std::result::Result<(), DriverError> {
    match kind {
        QsaMatrixKind::Bf16 => context.bf16_f32(
            matrix,
            a,
            y,
            Bf16ProjectionShape {
                rows: r,
                columns: c,
            },
        ),
        QsaMatrixKind::Q5K => context.q5_k_q8_1(
            matrix,
            a,
            y,
            Q5KProjectionShape {
                rows: r,
                columns: c,
            },
        ),
        QsaMatrixKind::Q6K => context.q6_k_q8_1(
            matrix,
            a,
            y,
            Q6KProjectionShape {
                rows: r,
                columns: c,
            },
        ),
        kind => context.project_q8_1(
            matrix,
            a,
            y,
            ProjectionSpec {
                rows: r,
                columns: c,
                kind: ProjectionKind::Dense(match kind {
                    QsaMatrixKind::Q4K => DenseFormat::Q4_K,
                    QsaMatrixKind::Iq4Xs => DenseFormat::IQ4_XS,
                    _ => return Err(DriverError::InvalidProjectionShape),
                }),
            },
        ),
    }
}

#[allow(clippy::too_many_arguments)] // Existing immutable cache and certified source row.
pub(super) fn project_input_columns(
    context: &Context<'_>,
    binding: &ModelBinding,
    weights: &QsaWeights,
    role: QsaMatrixRole,
    input: &ResidualReady,
    txn: &QwenStepTxn<'_, '_>,
    cache: Option<&DenseWeightCache<'_>>,
    source: Option<&QsaInputLease<'_, '_, '_>>,
    columns: Option<&mut [super::super::q6_attention_columns::ProjectionRow<'_, '_>]>,
) -> Result<Box<[f32]>> {
    use super::super::q6_attention_columns::Role;
    let expected = match role {
        QsaMatrixRole::Q => Role::QsaQ,
        QsaMatrixRole::K => Role::QsaK,
        QsaMatrixRole::V => Role::QsaV,
        _ => return Err(Error::IdentityMismatch),
    };
    if let Some(row) = columns.and_then(|rows| rows.iter_mut().find(|row| row.role() == expected)) {
        let cache = cache.ok_or(Error::IdentityMismatch)?;
        let entry = cache.qsa(binding, weights.layer())?;
        if !std::ptr::eq(entry.weights.as_ref(), weights) {
            return Err(Error::IdentityMismatch);
        }
        return row.take(
            binding,
            cache,
            txn,
            input.identity().layer(),
            input,
            expected,
        );
    }
    project_input(
        context,
        binding,
        weights,
        role,
        input.mixed(),
        cache,
        source,
    )
}

pub(super) fn project_input(
    context: &Context<'_>,
    binding: &ModelBinding,
    weights: &QsaWeights,
    role: QsaMatrixRole,
    x: &[f32],
    cache: Option<&DenseWeightCache<'_>>,
    source: Option<&QsaInputLease<'_, '_, '_>>,
) -> Result<Box<[f32]>> {
    let Some(source) = source else {
        return project(context, binding, weights, role, x, cache);
    };
    let (columns, rows) = weights.shape(role);
    validate_values(x, columns)?;
    source.buffer(&binding.identity(), context, weights.layer(), role, x)?;
    let cache = cache.ok_or(Error::IdentityMismatch)?;
    let entry = cache.qsa(binding, weights.layer())?;
    if !weights.matches(&binding.identity(), weights.layer())
        || !std::ptr::eq(entry.weights.as_ref(), weights)
    {
        return Err(Error::IdentityMismatch);
    }
    let (matrix, kind) = cache.qsa_matrix(entry, role)?;
    project_input_numeric(context, matrix, kind, columns, rows, source)
}

pub(super) fn project_input_numeric(
    context: &Context<'_>,
    matrix: &DeviceBuffer<'_>,
    kind: QsaMatrixKind,
    columns: usize,
    rows: usize,
    source: &QsaInputLease<'_, '_, '_>,
) -> Result<Box<[f32]>> {
    let activation = source.activation(context, columns)?;
    project_device(
        context,
        matrix,
        activation,
        kind,
        columns,
        rows,
        source.failure_flag(),
    )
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
    project_device(context, matrix, activation, kind, 6144, 2560, failed)
}

pub(super) fn project_device(
    context: &Context<'_>,
    matrix: &DeviceBuffer<'_>,
    activation: &DeviceBuffer<'_>,
    kind: QsaMatrixKind,
    columns: usize,
    rows: usize,
    failed: &Cell<bool>,
) -> Result<Box<[f32]>> {
    if failed.get() {
        return Err(Error::CudaExecution);
    }
    let mut output = match allocate(context, rows) {
        Ok(buffer) => buffer,
        Err(error) => {
            if error == Error::CudaExecution {
                failed.set(true);
            }
            return Err(error);
        }
    };
    let operation = (|| {
        dispatch_projection(
            context,
            matrix,
            activation,
            &mut output,
            kind,
            columns,
            rows,
        )
        .map_err(driver_error)?;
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

pub(in super::super) fn admit_budget(context: &Context<'_>) -> Result<()> {
    if context
        .allocated_bytes()
        .checked_add(device_peak())
        .is_none_or(|n| n > context.budget_bytes())
    {
        return Err(Error::InputAllocation);
    }
    Ok(())
}
