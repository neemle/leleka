//! GPU-only ignored test: runs the original GR read chain and the queued single-completion chain on the same inputs.
//! It requires identical output words, the injected-guard refusals and a clean status reset, with all buffers freed.

use super::*;
use crate::{Driver, GrReadInputs, GrReadOutputs};
const OUTPUT_BYTES: [usize; 6] = [40960, 1280, 1280, 40960, 40960, 10240];
fn execute_read(
    context: &Context<'_>,
    inputs: &[DeviceBuffer<'_>; 4],
    outputs: &mut [DeviceBuffer<'_>; 6],
    queued: bool,
    epsilon: f32,
) -> Result<u32> {
    let [residual, gamma, dw, uw] = inputs;
    let [xn, down, activated, gates, products, mixed] = outputs;
    if queued {
        let read = GrReadInputs { residual, gamma, down_weights: dw, up_weights: uw };
        let written = GrReadOutputs { normalized: xn, down, activated, gates, products, mixed };
        context.gr_read_chain_queued(read, epsilon, written)
    } else {
        context.gr_norm_f32(residual, gamma, epsilon, xn)?;
        context.gr_down_projection_bf16_f32(dw, xn, down)?;
        context.gr_down_silu_hc_f32(down, activated)?;
        context.gr_up_projection_bf16_f32(uw, activated, gates)?;
        context.gr_gate_mean_layer_fused_f32(xn, gates, products, mixed)?;
        context.gr_read_finite_mask([xn, down, activated, gates, products])
    }
}
fn read_outputs(outputs: &[DeviceBuffer<'_>; 6]) -> Result<Vec<Vec<u8>>> {
    outputs
        .iter()
        .map(|buffer| {
            let mut bytes = vec![0; buffer.bytes];
            buffer.copy_to(&mut bytes)?;
            Ok(bytes)
        })
        .collect()
}
fn residual_bytes(pattern: usize) -> Vec<u8> {
    (0..10240usize)
        .flat_map(|i| {
            let x =
                if pattern == 0 { if i % 2 == 0 { 0.0f32 } else { -0.0f32 } } else { ((i % 37) as f32 - 18.0) / 32.0 };
            x.to_le_bytes()
        })
        .collect()
}
/// Allocate one buffer per size, in order; a failure drops the ones allocated so far.
fn allocate_all<'a, const N: usize>(context: &'a Context<'_>, sizes: [usize; N]) -> Result<[DeviceBuffer<'a>; N]> {
    let mut buffers = Vec::with_capacity(N);
    for size in sizes {
        buffers.push(context.allocate(size)?);
    }
    buffers.try_into().map_err(|_| Error::InvalidQwenShape)
}
/// Compare the bytes of two output sets word by word.
fn word_mismatches(expected: &[Vec<u8>], actual: &[Vec<u8>]) -> u64 {
    expected
        .iter()
        .zip(actual)
        .map(|(x, y)| {
            x.as_chunks::<4>().0.iter().zip(y.as_chunks::<4>().0.iter()).filter(|(a, b)| a != b).count() as u64
        })
        .sum()
}
/// The norm weights and the two BF16 projection weights.
fn fill_inputs(inputs: &mut [DeviceBuffer<'_>; 4]) -> Result<()> {
    let gamma: Vec<u8> = (0..10240usize).flat_map(|i| (1.0f32 + (i % 7) as f32 / 16.0).to_le_bytes()).collect();
    inputs[1].copy_from(&gamma)?;
    // Sanitized exact BF16 powers and sign bits, independent of
    // candidate outputs. Original admitted kernels are the oracle.
    for (role, weight) in inputs[2..].iter_mut().enumerate() {
        let bytes: Vec<_> = (0..3276800usize)
            .flat_map(|i| {
                let bits = if (i + role) % 3 == 0 { 0x3b00u16 } else { 0xbb00u16 };
                bits.to_le_bytes()
            })
            .collect();
        weight.copy_from(&bytes)?;
    }
    Ok(())
}
/// The original chain against the queued one on two residual patterns; the mismatches, and the outputs of the last
/// pattern.
fn compare_patterns(
    context: &Context<'_>,
    inputs: &mut [DeviceBuffer<'_>; 4],
    outputs: &mut [DeviceBuffer<'_>; 6],
) -> Result<(u64, Vec<Vec<u8>>)> {
    let mut mismatches = 0u64;
    let mut reset_expected = Vec::new();
    for pattern in 0..2 {
        let (count, expected) = compare_pattern(context, inputs, outputs, pattern)?;
        mismatches += count;
        reset_expected = expected;
    }
    Ok((mismatches, reset_expected))
}
/// One residual pattern: the original chain against the queued one; the mismatches and the original outputs.
fn compare_pattern(
    context: &Context<'_>,
    inputs: &mut [DeviceBuffer<'_>; 4],
    outputs: &mut [DeviceBuffer<'_>; 6],
    pattern: usize,
) -> Result<(u64, Vec<Vec<u8>>)> {
    inputs[0].copy_from(&residual_bytes(pattern))?;
    let original_mask = execute_read(context, inputs, outputs, false, 1e-6)?;
    let expected = read_outputs(outputs)?;
    let candidate_mask = execute_read(context, inputs, outputs, true, 1e-6)?;
    let actual = read_outputs(outputs)?;
    let mask_mismatch = original_mask != 0 || candidate_mask != original_mask;
    Ok((u64::from(mask_mismatch) + word_mismatches(&expected, &actual), expected))
}
/// A negative epsilon is refused and leaves every output as it was.
fn check_bad_epsilon(
    context: &Context<'_>,
    inputs: &[DeviceBuffer<'_>; 4],
    outputs: &mut [DeviceBuffer<'_>; 6],
) -> Result<u64> {
    let before = read_outputs(outputs)?;
    let mut mismatches = 0;
    if execute_read(context, inputs, outputs, true, -1.0) != Err(Error::InvalidQwenShape) {
        mismatches += 1;
    }
    if read_outputs(outputs)? != before {
        mismatches += 1;
    }
    Ok(mismatches)
}
/// Full-state late NaN: compare actual original finite mask.
fn check_late_nan(
    context: &Context<'_>,
    inputs: &mut [DeviceBuffer<'_>; 4],
    outputs: &mut [DeviceBuffer<'_>; 6],
) -> Result<u64> {
    let mut invalid = residual_bytes(1);
    invalid[40956..].copy_from_slice(&f32::NAN.to_le_bytes());
    inputs[0].copy_from(&invalid)?;
    let old = execute_read(context, inputs, outputs, false, 1e-6)?;
    let queued = execute_read(context, inputs, outputs, true, 1e-6)?;
    Ok(u64::from(old == 0 || old != queued))
}
/// Prove the dedicated status reset by a valid recovery.
fn check_recovery(
    context: &Context<'_>,
    inputs: &mut [DeviceBuffer<'_>; 4],
    outputs: &mut [DeviceBuffer<'_>; 6],
    reset_expected: Vec<Vec<u8>>,
) -> Result<u64> {
    inputs[0].copy_from(&residual_bytes(1))?;
    let bad = execute_read(context, inputs, outputs, true, 1e-6)? != 0 || read_outputs(outputs)? != reset_expected;
    Ok(u64::from(bad))
}
/// Every check of the queued chain; the mismatches and the number of guards exercised.
fn run_checks(
    context: &Context<'_>,
    inputs: &mut [DeviceBuffer<'_>; 4],
    outputs: &mut [DeviceBuffer<'_>; 6],
) -> Result<(u64, u32)> {
    fill_inputs(inputs)?;
    let (mut mismatches, reset_expected) = compare_patterns(context, inputs, outputs)?;
    mismatches += check_bad_epsilon(context, inputs, outputs)?;
    mismatches += check_late_nan(context, inputs, outputs)?;
    mismatches += check_recovery(context, inputs, outputs, reset_expected)?;
    mismatches += u64::from(outputs.iter().map(|b| b.bytes).ne(OUTPUT_BYTES));
    Ok((mismatches, 3))
}
/// Allocate the operands, run every check and attempt every owned release even after any primary refusal.
fn with_operands(context: &Context<'_>) -> Result<(u64, u32)> {
    let mut inputs = allocate_all(context, [40960, 40960, 6553600, 6553600])?;
    let mut outputs = allocate_all(context, [40960, 1280, 1280, 40960, 40960, 10240])?;
    let operation = run_checks(context, &mut inputs, &mut outputs);
    let mut cleanup = Ok(());
    for buffer in outputs.into_iter().chain(inputs) {
        cleanup = combine(cleanup, buffer.release());
    }
    combine(operation, cleanup)
}
#[test]
#[ignore = "Root-only new same-kernel queued GR completion boundary"]
fn original_first_queued_gr_read_exact_and_status_reset() {
    assert_eq!(std::env::var("LELEKA_STRA169_RUN_QUEUED_GR").as_deref(), Ok("yes"));
    let driver = Driver::load().expect("installed driver");
    let device = driver.device(0).expect("device");
    let context = device.create_context(32 * 1024 * 1024).expect("bounded context");
    let result = with_operands(&context);
    let allocated = context.allocated_bytes();
    let result = combine(result, context.close());
    let (mismatches, guards) = result.expect("completed new boundary with exhaustive cleanup");
    assert_eq!(allocated, 0);
    assert_eq!(mismatches, 0);
    assert_eq!(guards, 3);
    eprintln!(
        "QUEUED_GR PASS exact_words=67840 old_first=true all6_outputs=true status_reset=true guards={guards} \
         allocated0=true"
    );
}
