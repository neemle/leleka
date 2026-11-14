//! The cached GR read and inject on the actor-owned scratch: queued read kernels, the finite mask naming the first
//! failing stage, and the upload/copy/budget helpers. No result is cached: every active byte is rewritten per call.

use super::{
    Cell, Context, DeviceBuffer, Error, GR_OUTPUT_BYTES, GrPhase, GrScratch, ReadCandidate, RefCell, Result, diagnose,
    download_f32, driver_error, validate_values,
};

pub(super) fn read_cached_cuda(
    context: &Context<'_>,
    epsilon: f32,
    inject_present: bool,
    scratch: &GrScratch<'_>,
    resident: [Option<&DeviceBuffer<'_>>; 4],
) -> Result<ReadCandidate> {
    #[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    let _owner_wall_scope =
        crate::qwen_forward::owner_wall_profile::Scope::begin(crate::qwen_forward::owner_wall_profile::Stage::Gr);
    let gamma = resident[0].ok_or(Error::IdentityMismatch)?;
    let down_weights = resident[1].ok_or(Error::IdentityMismatch)?;
    let up_weights = resident[2].ok_or(Error::IdentityMismatch)?;
    scratch.buffer(context)?;
    let mut outputs = borrow_read_outputs(scratch)?;
    let mut output = borrow_read_inject(scratch)?;
    let result = cached_read_body(
        context,
        scratch,
        (epsilon, inject_present),
        ([gamma, down_weights, up_weights], resident[3]),
        (&mut outputs, &mut output),
    );
    if result.as_ref().is_err_and(|error| *error == Error::CudaExecution) {
        scratch.failed.set(true);
    }
    result
}

fn borrow_read_outputs<'s, 'ctx>(
    scratch: &'s GrScratch<'ctx>,
) -> Result<std::cell::RefMut<'s, [DeviceBuffer<'ctx>; 6]>> {
    let outputs =
        scratch.outputs.as_ref().ok_or(Error::CudaExecution)?.try_borrow_mut().map_err(|_| Error::IdentityMismatch)?;
    for (buffer, bytes) in outputs.iter().zip(GR_OUTPUT_BYTES) {
        if buffer.len() != bytes {
            return Err(Error::InvalidDimension);
        }
    }
    Ok(outputs)
}

fn borrow_read_inject<'s, 'ctx>(scratch: &'s GrScratch<'ctx>) -> Result<std::cell::RefMut<'s, DeviceBuffer<'ctx>>> {
    let output = scratch
        .read_inject
        .as_ref()
        .ok_or(Error::CudaExecution)?
        .try_borrow_mut()
        .map_err(|_| Error::IdentityMismatch)?;
    if output.len() != 16 {
        return Err(Error::InvalidDimension);
    }
    Ok(output)
}

fn cached_read_body(
    context: &Context<'_>,
    scratch: &GrScratch<'_>,
    (epsilon, inject_present): (f32, bool),
    (weights, inject_matrix): ([&DeviceBuffer<'_>; 3], Option<&DeviceBuffer<'_>>),
    (outputs, output): (&mut [DeviceBuffer<'_>; 6], &mut DeviceBuffer<'_>),
) -> Result<ReadCandidate> {
    let mask = run_queued_read(context, scratch, epsilon, weights, outputs)?;
    if mask != 0 {
        return diagnose(refused_phase(mask)?, Err(Error::NonFinite));
    }
    let mixed_values = diagnose(GrPhase::GateMixed, download_f32(&outputs[5], 2560))?;
    let inject_values =
        if inject_present { Some(cached_inject_values(context, inject_matrix, &outputs[0], output)?) } else { None };
    Ok(ReadCandidate { mixed: mixed_values, inject: inject_values })
}

fn run_queued_read(
    context: &Context<'_>,
    scratch: &GrScratch<'_>,
    epsilon: f32,
    [gamma, down_weights, up_weights]: [&DeviceBuffer<'_>; 3],
    outputs: &mut [DeviceBuffer<'_>; 6],
) -> Result<u32> {
    let [xn, down, activated, gates, products, mixed] = outputs;
    diagnose(
        GrPhase::QueuedRead,
        context
            .gr_read_chain_queued(
                leleka_cuda_driver::GrReadInputs {
                    residual: scratch.buffer(context)?,
                    gamma,
                    down_weights,
                    up_weights,
                },
                epsilon,
                leleka_cuda_driver::GrReadOutputs { normalized: xn, down, activated, gates, products, mixed },
            )
            .map_err(driver_error),
    )
}

// The first failing stage named by the queued read's finite mask.
fn refused_phase(mask: u32) -> Result<GrPhase> {
    Ok(match mask.trailing_zeros() {
        0 => GrPhase::Norm,
        1 => GrPhase::Down,
        2 => GrPhase::Silu,
        3 => GrPhase::Up,
        4 => GrPhase::GateProducts,
        _ => return Err(Error::IdentityMismatch),
    })
}

fn cached_inject_values(
    context: &Context<'_>,
    matrix: Option<&DeviceBuffer<'_>>,
    xn: &DeviceBuffer<'_>,
    output: &mut DeviceBuffer<'_>,
) -> Result<[f32; 4]> {
    let matrix = matrix.ok_or(Error::IdentityMismatch)?;
    diagnose(
        GrPhase::InjectProjection,
        context.gr_inject_projection_bf16_f32(matrix, xn, output).map_err(driver_error),
    )?;
    let values = diagnose(GrPhase::InjectProjection, download_f32(output, 4))?;
    Ok(values.as_ref().try_into().map_err(|_| Error::InvalidDimension)?)
}

pub(super) fn inject_cached_cuda(
    context: &Context<'_>,
    scratch: &GrScratch<'_>,
    block_out: &[f32],
    inject_values: &[f32; 4],
) -> Result<Box<[f32]>> {
    #[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    let _owner_wall_scope =
        crate::qwen_forward::owner_wall_profile::Scope::begin(crate::qwen_forward::owner_wall_profile::Stage::Gr);
    admit_inject(context, scratch, (block_out, inject_values))?;
    let mut owned = borrow_injection(&scratch.injection)?;
    let [block, inject, candidate] = &mut *owned;
    let result: Result<Box<[f32]>> = (|| {
        // Same current host arrays are uploaded each call; this is allocation
        // reuse only, not a host/device numeric certificate or cache hit.
        copy_cached_f32(block, block_out, &scratch.failed)?;
        copy_cached_f32(inject, inject_values, &scratch.failed)?;
        context.gr_inject_residual_f32(scratch.buffer(context)?, block, inject, candidate).map_err(driver_error)?;
        download_f32(candidate, 10240)
    })();
    if matches!(result, Err(Error::CudaExecution)) {
        scratch.failed.set(true);
    }
    result
}

// The budget, the eager scratch and the finite block and injection coefficients of one cached injection.
fn admit_inject(
    context: &Context<'_>,
    scratch: &GrScratch<'_>,
    (block_out, inject_values): (&[f32], &[f32; 4]),
) -> Result<()> {
    // Preserve the original admission reserve; the actual buffers are eager.
    admit_budget(context, 40960 + 10240 + 16)?;
    scratch.buffer(context)?;
    validate_values(block_out, 2560)?;
    validate_values(inject_values, 4)
}

pub(super) fn borrow_injection<'s, 'ctx>(
    injection: &'s Option<RefCell<[DeviceBuffer<'ctx>; 3]>>,
) -> Result<std::cell::RefMut<'s, [DeviceBuffer<'ctx>; 3]>> {
    let owned =
        injection.as_ref().ok_or(Error::CudaExecution)?.try_borrow_mut().map_err(|_| Error::IdentityMismatch)?;
    for (buffer, bytes) in owned.iter().zip([10240, 16, 40960]) {
        if buffer.len() != bytes {
            return Err(Error::InvalidDimension);
        }
    }
    Ok(owned)
}

pub(super) fn copy_cached_f32(buffer: &mut DeviceBuffer<'_>, values: &[f32], failed: &Cell<bool>) -> Result<()> {
    let byte_count = values.len().checked_mul(4).ok_or(Error::Overflow)?;
    if byte_count != buffer.len() {
        return Err(Error::InvalidDimension);
    }
    let mut bytes = Vec::new();
    bytes.try_reserve_exact(byte_count).map_err(|_| Error::InputAllocation)?;
    for value in values {
        bytes.extend_from_slice(&value.to_le_bytes());
    }
    let result = buffer.copy_from(&bytes).map_err(driver_error);
    if result.is_err() {
        failed.set(true);
    }
    result
}

pub(super) fn upload_cached_f32<'ctx>(
    context: &'ctx Context<'_>,
    values: &[f32],
    failed: &Cell<bool>,
) -> Result<DeviceBuffer<'ctx>> {
    let mut bytes = Vec::new();
    bytes.try_reserve_exact(values.len().checked_mul(4).ok_or(Error::Overflow)?).map_err(|_| Error::InputAllocation)?;
    for value in values {
        bytes.extend_from_slice(&value.to_le_bytes());
    }
    let mut buffer = context.allocate(bytes.len()).map_err(driver_error)?;
    let copy = buffer.copy_from(&bytes).map_err(driver_error);
    if let Err(primary) = copy {
        failed.set(true);
        let _ = buffer.release();
        return Err(primary);
    }
    Ok(buffer)
}

pub(super) fn release_all<const N: usize>(buffers: [Option<DeviceBuffer<'_>>; N]) -> Result<()> {
    let mut first = Ok(());
    for buffer in buffers.into_iter().flatten() {
        let result = buffer.release().map_err(driver_error);
        if first.is_ok() {
            first = result;
        }
    }
    first
}

pub(super) fn admit_budget(context: &Context<'_>, required: usize) -> Result<()> {
    if context.allocated_bytes().checked_add(required).is_none_or(|total| total > context.budget_bytes()) {
        return Err(Error::InputAllocation);
    }
    Ok(())
}
pub(super) fn upload_f32<'ctx>(context: &'ctx Context<'_>, values: &[f32]) -> Result<DeviceBuffer<'ctx>> {
    let mut bytes = Vec::new();
    bytes.try_reserve_exact(values.len().checked_mul(4).ok_or(Error::Overflow)?).map_err(|_| Error::InputAllocation)?;
    for value in values {
        bytes.extend_from_slice(&value.to_le_bytes());
    }
    let mut buffer = context.allocate(bytes.len()).map_err(driver_error)?;
    buffer.copy_from(&bytes).map_err(driver_error)?;
    Ok(buffer)
}
pub(super) fn upload_bf16<'ctx>(context: &'ctx Context<'_>, values: &[u16]) -> Result<DeviceBuffer<'ctx>> {
    let mut bytes = Vec::new();
    bytes.try_reserve_exact(values.len().checked_mul(2).ok_or(Error::Overflow)?).map_err(|_| Error::InputAllocation)?;
    for value in values {
        bytes.extend_from_slice(&value.to_le_bytes());
    }
    let mut buffer = context.allocate(bytes.len()).map_err(driver_error)?;
    buffer.copy_from(&bytes).map_err(driver_error)?;
    Ok(buffer)
}
