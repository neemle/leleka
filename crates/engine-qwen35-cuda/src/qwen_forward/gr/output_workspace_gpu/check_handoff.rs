//! Functions: `check_handoff`, `handoff_reference`, `residual_differences`, `ffn_differences`.
//! Split out of `output_workspace_gpu` to keep its files under the line limit.

use super::{
    BindingIdentity, Context, DeviceBuffer, Error, GR_OUTPUT_DEVICE_BYTES, GrScratch, ReadCandidate, Result, block,
    download_f32, driver_error, fresh_inject, fresh_read, poison_all, read_cached_cuda, retained_handoff, streams,
};
// used only with some cargo features of this crate
#[allow(unused_imports)]
use super::{
    AttentionBlockOutput, Cell, DenseWeightCache, DetachedGrRead, Dimension, Driver, DriverError, GrBatchRow,
    GrMicroAttention, GrMicroAttentionBank, GrMicroAttentionBlock, GrMicroBlock, GrMicroInput, GrRole, GrWeights,
    InputBindingError, LayerId, MicroBlockRequest, ModelBinding, PleReady, QwenStepTxn, Rc, RefCell, RefMut, Stage,
    TokenLayer, coefficients,
};

pub(super) fn check_handoff<'ctx>(
    scratch: &mut GrScratch<'ctx>,
    context: &'ctx Context<'ctx>,
    binding: &BindingIdentity,
    weights: &[DeviceBuffer<'_>; 4],
    pattern: usize,
) -> Result<(usize, usize)> {
    let input = streams(pattern);
    let block = block(pattern);
    let coefficients = [0.5, -0.25, 0.0, 1.0];
    let (reference, reference_ffn) =
        handoff_reference(scratch, context, binding, (&input, &block, &coefficients), weights)?;
    poison_all(scratch)?;
    let actual = retained_handoff::inject_replace_residual(scratch, context, &input, &block, &coefficients)?;
    let mut differences = residual_differences(scratch, context, (&actual, &reference, &input))?;
    // No host residual upload: the actual swapped producer feeds FFN.
    let ffn = read_cached_cuda(
        context,
        1e-6,
        true,
        scratch,
        [Some(&weights[0]), Some(&weights[1]), Some(&weights[2]), Some(&weights[3])],
    )?;
    differences += ffn_differences(scratch, ffn, &reference_ffn)?;
    Ok((3 * 10240 + GR_OUTPUT_DEVICE_BYTES / 4 + 4, differences))
}

// Original fresh allocation/kernel/readback plus canonical host H2D FIRST. The following fresh FFN trace cannot
// come from the candidate. Returns the reference residual and the reference FFN trace.
fn handoff_reference<'ctx>(
    scratch: &mut GrScratch<'ctx>,
    context: &'ctx Context<'ctx>,
    binding: &BindingIdentity,
    (input, block, coefficients): (&[f32], &[f32], &[f32; 4]),
    weights: &[DeviceBuffer<'_>; 4],
) -> Result<(Box<[f32]>, Vec<Vec<u8>>)> {
    scratch.write(binding, context, input)?;
    let reference = fresh_inject(context, scratch.buffer(context)?, block, coefficients)?;
    scratch.write(binding, context, &reference)?;
    let reference_ffn = fresh_read(context, scratch.buffer(context)?, weights)?;
    Ok((reference, reference_ffn))
}

// The swapped residual, the resident residual and the previous input against their references.
fn residual_differences(
    scratch: &GrScratch<'_>,
    context: &Context<'_>,
    (actual, reference, input): (&[f32], &[f32], &[f32]),
) -> Result<usize> {
    let resident = download_f32(scratch.buffer(context)?, 10240)?;
    let previous = download_f32(&scratch.injection.as_ref().ok_or(Error::CudaExecution)?.borrow()[2], 10240)?;
    let mut differences = 0;
    for (left, right) in [(actual, reference), (&resident[..], reference), (&previous[..], input)] {
        differences += left.iter().zip(right).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
    }
    Ok(differences)
}

fn ffn_differences(scratch: &GrScratch<'_>, ffn: ReadCandidate, reference_ffn: &[Vec<u8>]) -> Result<usize> {
    let mut differences = 0;
    let outputs = scratch.outputs.as_ref().ok_or(Error::CudaExecution)?.borrow();
    for (buffer, expected) in outputs.iter().zip(reference_ffn) {
        let mut bytes = vec![0; buffer.len()];
        buffer.copy_to(&mut bytes).map_err(driver_error)?;
        differences += bytes.chunks_exact(4).zip(expected.chunks_exact(4)).filter(|(a, b)| a != b).count();
    }
    let injected: Vec<u8> = ffn.inject.ok_or(Error::InvalidDimension)?.into_iter().flat_map(f32::to_le_bytes).collect();
    differences += injected.chunks_exact(4).zip(reference_ffn[6].chunks_exact(4)).filter(|(a, b)| a != b).count();
    if ffn.mixed.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>() != reference_ffn[5] {
        differences += 1;
    }
    Ok(differences)
}
