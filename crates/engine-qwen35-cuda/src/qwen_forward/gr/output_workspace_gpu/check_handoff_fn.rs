//! Moved out of the parent module by STRA-338: fn check_handoff.

#[allow(unused_imports)]
use super::*;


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
    scratch.write(binding, context, &input)?;
    // Original fresh allocation/kernel/readback plus canonical host H2D
    // FIRST. The following fresh FFN trace cannot come from the candidate.
    let reference = fresh_inject(context, scratch.buffer(context)?, &block, &coefficients)?;
    scratch.write(binding, context, &reference)?;
    let reference_ffn = fresh_read(context, scratch.buffer(context)?, weights)?;
    for buffer in scratch
        .outputs
        .as_ref()
        .ok_or(Error::CudaExecution)?
        .borrow_mut()
        .iter_mut()
    {
        buffer
            .copy_from(&f32::NAN.to_le_bytes().repeat(buffer.len() / 4))
            .map_err(driver_error)?;
    }
    scratch
        .read_inject
        .as_ref()
        .ok_or(Error::CudaExecution)?
        .borrow_mut()
        .copy_from(&f32::NAN.to_le_bytes().repeat(4))
        .map_err(driver_error)?;
    for buffer in scratch
        .injection
        .as_ref()
        .ok_or(Error::CudaExecution)?
        .borrow_mut()
        .iter_mut()
    {
        buffer
            .copy_from(&f32::NAN.to_le_bytes().repeat(buffer.len() / 4))
            .map_err(driver_error)?;
    }
    let actual = retained_handoff::inject_replace_residual(
        scratch,
        context,
        &input,
        &block,
        &coefficients,
    )?;
    let resident = download_f32(scratch.buffer(context)?, 10240)?;
    let previous = download_f32(
        &scratch
            .injection
            .as_ref()
            .ok_or(Error::CudaExecution)?
            .borrow()[2],
        10240,
    )?;
    let mut differences = 0;
    for (left, right) in [
        (&actual[..], &reference[..]),
        (&resident[..], &reference[..]),
        (&previous[..], &input[..]),
    ] {
        differences += left
            .iter()
            .zip(right)
            .filter(|(a, b)| a.to_bits() != b.to_bits())
            .count();
    }
    // No host residual upload: the actual swapped producer feeds FFN.
    let ffn = read_cached_cuda(
        context,
        1e-6,
        true,
        scratch,
        [
            Some(&weights[0]),
            Some(&weights[1]),
            Some(&weights[2]),
            Some(&weights[3]),
        ],
    )?;
    let outputs = scratch
        .outputs
        .as_ref()
        .ok_or(Error::CudaExecution)?
        .borrow();
    for (buffer, expected) in outputs.iter().zip(&reference_ffn) {
        let mut bytes = vec![0; buffer.len()];
        buffer.copy_to(&mut bytes).map_err(driver_error)?;
        differences += bytes
            .chunks_exact(4)
            .zip(expected.chunks_exact(4))
            .filter(|(a, b)| a != b)
            .count();
    }
    let injected: Vec<u8> = ffn
        .inject
        .ok_or(Error::InvalidDimension)?
        .into_iter()
        .flat_map(f32::to_le_bytes)
        .collect();
    differences += injected
        .chunks_exact(4)
        .zip(reference_ffn[6].chunks_exact(4))
        .filter(|(a, b)| a != b)
        .count();
    if ffn
        .mixed
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect::<Vec<_>>()
        != reference_ffn[5]
    {
        differences += 1;
    }
    Ok((3 * 10240 + GR_OUTPUT_DEVICE_BYTES / 4 + 4, differences))
}
