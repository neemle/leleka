//! The phases of `GrStage::inject_batch`: gather the consecutive rows, run the queued T1/T2/T3 workspace path or the
//! generic device path, and publish one `InjectedResidual` per row. The exclusive scratch lease ends before any host
//! finite validation or publication of a row capability.

use super::{
    Cell, Context, DenseWeightCache, DeviceBuffer, Error, GrBatchRow, GrBatchScope, GrRole, InjectedResidual, LayerId,
    ModelBinding, Result, admit_budget, download_f32, driver_error, upload_f32, validate_streams, validate_values,
};

/// The packed streams, attention blocks and inject scalars of the validated consecutive rows.
pub(super) struct BatchOperands {
    pub(super) streams: Vec<f32>,
    pub(super) blocks: Vec<f32>,
    pub(super) injects: Vec<f32>,
}
impl BatchOperands {
    /// The number of rows gathered: every row contributes four inject scalars.
    pub(super) fn rows(&self) -> usize {
        self.injects.len() / 4
    }
}

/// Genuine rows only: one origin and layer, strictly consecutive positions, finite values.
pub(super) fn gather_batch(binding: &ModelBinding, rows: &[GrBatchRow]) -> Result<BatchOperands> {
    let role = rows[0].ready.role;
    let layer = rows[0].ready.identity.layer();
    let first = rows[0].ready.identity.position().get();
    let mut streams = Vec::new();
    let mut blocks = Vec::new();
    let mut injects = Vec::new();
    streams.try_reserve_exact(rows.len() * 10240).map_err(|_| Error::InputAllocation)?;
    blocks.try_reserve_exact(rows.len() * 2560).map_err(|_| Error::InputAllocation)?;
    injects.try_reserve_exact(rows.len() * 4).map_err(|_| Error::InputAllocation)?;
    for (i, row) in rows.iter().enumerate() {
        check_batch_row(binding, role, layer, first + i as u64, row)?;
        streams.extend_from_slice(&row.ready.streams);
        blocks.extend_from_slice(&row.block);
        injects.extend_from_slice(&row.ready.inject);
    }
    Ok(BatchOperands { streams, blocks, injects })
}

fn check_batch_row(
    binding: &ModelBinding,
    role: GrRole,
    layer: LayerId,
    position: u64,
    row: &GrBatchRow,
) -> Result<()> {
    row.ready.validate_origin(&binding.identity(), role)?;
    if row.ready.identity.layer() != layer || row.ready.identity.position().get() != position {
        return Err(Error::IdentityMismatch);
    }
    validate_streams(&row.ready.streams)?;
    validate_values(&row.block, 2560)?;
    validate_values(&row.ready.inject, 4)
}

/// One injected residual per row from the device columns.
pub(super) fn complete_rows(rows: Vec<GrBatchRow>, values: &[f32]) -> Result<Vec<InjectedResidual>> {
    let mut completed = Vec::new();
    completed.try_reserve_exact(rows.len()).map_err(|_| Error::InputAllocation)?;
    for (row, column) in rows.into_iter().zip(values.as_chunks::<10240>().0) {
        let mut copied = Vec::new();
        copied.try_reserve_exact(10240).map_err(|_| Error::InputAllocation)?;
        copied.extend_from_slice(column);
        completed.push(InjectedResidual::from_candidates(
            row.ready.identity,
            row.ready.binding,
            row.ready.role,
            copied.into_boxed_slice(),
        )?);
    }
    Ok(completed)
}

/// The queued T1/T2/T3 workspace path; `None` when no shape or workspace applies. The exclusive scratch lease ends
/// before the caller does any host finite validation or publication of an original row capability.
#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
pub(super) fn queued_inject(
    binding: &ModelBinding,
    context: &Context<'_>,
    cache: &DenseWeightCache<'_>,
    failed: &Cell<bool>,
    operands: &BatchOperands,
) -> Result<Option<Box<[f32]>>> {
    let shape = match operands.rows() {
        1 => leleka_cuda_driver::GrBatchInjectShape::T1,
        2 => leleka_cuda_driver::GrBatchInjectShape::T2,
        3 => leleka_cuda_driver::GrBatchInjectShape::T3,
        _ => return Ok(None),
    };
    let Some(mut workspace) = cache.gr_batch_workspace(binding, context)? else {
        return Ok(None);
    };
    let BatchOperands { streams, blocks, injects } = operands;
    let result = workspace
        .inject(context, shape, leleka_cuda_driver::GrInjectInputs { streams, blocks, injects })
        .map_err(|error| match error {
            leleka_cuda_driver::Error::InvalidDriverValue("GR batch injection finite input") => Error::NonFinite,
            other => driver_error(other),
        });
    if workspace.is_failed() || context.is_poisoned() {
        failed.set(true);
    }
    result.map(Some)
}

/// Validate the queued columns and publish the original row capabilities.
#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
pub(super) fn finish_queued(
    binding: &ModelBinding,
    context: &Context<'_>,
    cache: &DenseWeightCache<'_>,
    rows: Vec<GrBatchRow>,
    values: Box<[f32]>,
) -> Result<Vec<InjectedResidual>> {
    if values.len() != rows.len() * 10240 {
        return Err(Error::InvalidDimension);
    }
    validate_values(&values, rows.len() * 10240)?;
    let completed = complete_rows(rows, &values)?;
    cache.retained_context(binding, context)?;
    #[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    cache.test_record_gr_batch_completed(binding, context)?;
    Ok(completed)
}

/// The generic device path: upload, inject, download and release every owner whatever the outcome.
pub(super) fn device_inject<'c>(
    scope: GrBatchScope<'_, 'c>,
    failed: &Cell<bool>,
    rows: Vec<GrBatchRow>,
    operands: &BatchOperands,
) -> Result<Vec<InjectedResidual>> {
    admit_budget(scope.context, rows.len() * (2 * 40960 + 10240 + 16))?;
    let (mut residual, mut output, mut injection, mut candidate) = (None, None, None, None);
    let mut owners = [&mut residual, &mut output, &mut injection, &mut candidate];
    let result = inject_on_device(scope, rows, operands, &mut owners);
    // Attempt every owned release even after a CUDA or finite refusal.
    let mut cleanup = Ok(());
    for buffer in [candidate, injection, output, residual].into_iter().flatten() {
        let released = buffer.release().map_err(driver_error);
        if cleanup.is_ok() {
            cleanup = released;
        }
    }
    if cleanup.is_err() || matches!(result, Err(Error::CudaExecution)) {
        failed.set(true);
    }
    result.and_then(|value| cleanup.map(|()| value))
}

type Owners<'a, 'c> = [&'a mut Option<DeviceBuffer<'c>>; 4];

fn inject_on_device<'c>(
    scope: GrBatchScope<'_, 'c>,
    rows: Vec<GrBatchRow>,
    operands: &BatchOperands,
    owners: &mut Owners<'_, 'c>,
) -> Result<Vec<InjectedResidual>> {
    let GrBatchScope { binding, cache, context } = scope;
    let [residual, output, injection, candidate] = owners;
    **residual = Some(upload_f32(context, &operands.streams)?);
    **output = Some(upload_f32(context, &operands.blocks)?);
    **injection = Some(upload_f32(context, &operands.injects)?);
    **candidate = Some(context.allocate(rows.len() * 40960).map_err(driver_error)?);
    launch_gr_inject(binding, context, cache, rows.len(), owners)?;
    let candidate = owners[3].as_ref().ok_or(Error::CudaExecution)?;
    let values = download_f32(candidate, rows.len() * 10240)?;
    complete_rows(rows, &values)
}

#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
fn launch_gr_inject<'c>(
    binding: &ModelBinding,
    context: &'c Context<'c>,
    cache: &DenseWeightCache<'_>,
    tokens: usize,
    owners: &mut Owners<'_, 'c>,
) -> Result<()> {
    let [residual, output, injection, candidate] = owners;
    cache
        .chunk_modules(binding, context)?
        .gr(context)?
        .inject(
            tokens,
            leleka_cuda_driver::GrInjectBuffers {
                residual: residual.as_ref().ok_or(Error::CudaExecution)?,
                output: output.as_ref().ok_or(Error::CudaExecution)?,
                inject: injection.as_ref().ok_or(Error::CudaExecution)?,
                candidate: candidate.as_mut().ok_or(Error::CudaExecution)?,
            },
        )
        .map_err(driver_error)
}

#[cfg(not(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64")))]
fn launch_gr_inject<'c>(
    _binding: &ModelBinding,
    context: &'c Context<'c>,
    _cache: &DenseWeightCache<'_>,
    tokens: usize,
    owners: &mut Owners<'_, 'c>,
) -> Result<()> {
    let [residual, output, injection, candidate] = owners;
    context
        .gr_batch_inject_residual_f32(
            tokens,
            leleka_cuda_driver::GrInjectBuffers {
                residual: residual.as_ref().ok_or(Error::CudaExecution)?,
                output: output.as_ref().ok_or(Error::CudaExecution)?,
                inject: injection.as_ref().ok_or(Error::CudaExecution)?,
                candidate: candidate.as_mut().ok_or(Error::CudaExecution)?,
            },
        )
        .map_err(driver_error)
}
