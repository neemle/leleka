//! Functions: `fresh_read`, `release_reverse`, `fresh_read_launch`, `queue_fresh_read` and 5 more.
//! Split out of `output_workspace_gpu` to keep its files under the line limit.

use super::{Context, DeviceBuffer, Error, GR_OUTPUT_BYTES, GrScratch, Result, download_f32, driver_error, upload_f32};
// used only with some cargo features of this crate
#[allow(unused_imports)]
use super::{
    AttentionBlockOutput, BindingIdentity, Cell, DenseWeightCache, DetachedGrRead, Dimension, Driver, DriverError,
    GrBatchRow, GrMicroAttention, GrMicroAttentionBank, GrMicroAttentionBlock, GrMicroBlock, GrMicroInput, GrRole,
    GrWeights, InputBindingError, LayerId, MicroBlockRequest, ModelBinding, PleReady, QwenStepTxn, Rc, RefCell, RefMut,
    Stage, TokenLayer,
};

pub(super) fn fresh_read(
    context: &Context<'_>,
    residual: &DeviceBuffer<'_>,
    weights: &[DeviceBuffer<'_>; 4],
) -> Result<Vec<Vec<u8>>> {
    // Exact compiled289 per-read allocation boundary FIRST, same queued
    // kernels and fixed finite guard, never candidate-derived arithmetic.
    let mut owned = Vec::new();
    let operation = fresh_read_launch(context, residual, weights, &mut owned);
    let cleanup = release_reverse(owned);
    let value = operation?;
    cleanup?;
    Ok(value)
}

// Release in reverse order of creation, keeping the first failure.
fn release_reverse(buffers: Vec<DeviceBuffer<'_>>) -> Result<()> {
    let mut cleanup = Ok(());
    for buffer in buffers.into_iter().rev() {
        let result = buffer.release().map_err(driver_error);
        if cleanup.is_ok() {
            cleanup = result;
        }
    }
    cleanup
}

fn fresh_read_launch<'c>(
    context: &'c Context<'_>,
    residual: &DeviceBuffer<'_>,
    weights: &[DeviceBuffer<'_>; 4],
    owned: &mut Vec<DeviceBuffer<'c>>,
) -> Result<Vec<Vec<u8>>> {
    for bytes in GR_OUTPUT_BYTES.into_iter().chain([16]) {
        owned.push(context.allocate(bytes).map_err(driver_error)?);
    }
    let [xn, down, activated, gates, products, mixed, injection] = owned.as_mut_slice() else {
        return Err(Error::InvalidDimension);
    };
    let mask = queue_fresh_read(context, residual, weights, [xn, down, activated, gates, products, mixed])?;
    if mask != 0 {
        return Err(Error::NonFinite);
    }
    context.gr_inject_projection_bf16_f32(&weights[3], xn, injection).map_err(driver_error)?;
    owned
        .iter()
        .map(|buffer| {
            let mut bytes = vec![0; buffer.len()];
            buffer.copy_to(&mut bytes).map_err(driver_error)?;
            Ok(bytes)
        })
        .collect::<Result<Vec<_>>>()
}

fn queue_fresh_read(
    context: &Context<'_>,
    residual: &DeviceBuffer<'_>,
    weights: &[DeviceBuffer<'_>; 4],
    [xn, down, activated, gates, products, mixed]: [&mut DeviceBuffer<'_>; 6],
) -> Result<u32> {
    context
        .gr_read_chain_queued(
            leleka_cuda_driver::GrReadInputs {
                residual,
                gamma: &weights[0],
                down_weights: &weights[1],
                up_weights: &weights[2],
            },
            1e-6,
            leleka_cuda_driver::GrReadOutputs { normalized: xn, down, activated, gates, products, mixed },
        )
        .map_err(driver_error)
}

// Every retained byte of the actor scratch is set to NaN, so a later overwrite is provable.
pub(super) fn poison_all(scratch: &GrScratch<'_>) -> Result<()> {
    for buffer in scratch.outputs.as_ref().ok_or(Error::CudaExecution)?.borrow_mut().iter_mut() {
        buffer.copy_from(&f32::NAN.to_le_bytes().repeat(buffer.len() / 4)).map_err(driver_error)?;
    }
    scratch
        .read_inject
        .as_ref()
        .ok_or(Error::CudaExecution)?
        .borrow_mut()
        .copy_from(&f32::NAN.to_le_bytes().repeat(4))
        .map_err(driver_error)?;
    for buffer in scratch.injection.as_ref().ok_or(Error::CudaExecution)?.borrow_mut().iter_mut() {
        buffer.copy_from(&f32::NAN.to_le_bytes().repeat(buffer.len() / 4)).map_err(driver_error)?;
    }
    Ok(())
}

pub(super) fn fresh_inject(
    context: &Context<'_>,
    residual: &DeviceBuffer<'_>,
    block: &[f32],
    coefficients: &[f32; 4],
) -> Result<Box<[f32]>> {
    // Original cached injection allocation/upload/kernel/readback FIRST.
    let mut owned = Vec::new();
    let operation: Result<Box<[f32]>> = (|| {
        owned.push(upload_f32(context, block)?);
        owned.push(upload_f32(context, coefficients)?);
        owned.push(context.allocate(40960).map_err(driver_error)?);
        let [block, coefficients, candidate] = owned.as_mut_slice() else {
            return Err(Error::InvalidDimension);
        };
        context.gr_inject_residual_f32(residual, block, coefficients, candidate).map_err(driver_error)?;
        download_f32(candidate, 10240)
    })();
    let cleanup = release_reverse(owned);
    let value = operation?;
    cleanup?;
    Ok(value)
}

pub(super) fn block(pattern: usize) -> Vec<f32> {
    (0..2560)
        .map(|i| {
            if pattern == 0 { if i % 2 == 0 { -0.0 } else { 0.0 } } else { ((i % (13 + pattern)) as f32 - 6.0) / 128.0 }
        })
        .collect()
}

pub(super) fn coefficients(expected: &[Vec<u8>]) -> Result<[f32; 4]> {
    let bytes = expected.get(6).ok_or(Error::InvalidDimension)?;
    if bytes.len() != 16 {
        return Err(Error::InvalidDimension);
    }
    Ok(std::array::from_fn(|i| f32::from_le_bytes(bytes[i * 4..i * 4 + 4].try_into().expect("fixed four bytes"))))
}

pub(super) fn streams(pattern: usize) -> Vec<f32> {
    (0..10240)
        .map(|i| {
            if pattern == 0 { if i % 2 == 0 { -0.0 } else { 0.0 } } else { ((i % (19 + pattern)) as f32 - 9.0) / 64.0 }
        })
        .collect()
}
