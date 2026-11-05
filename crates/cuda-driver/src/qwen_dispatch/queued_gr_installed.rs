//! Moved out of the parent file by STRA-338 (same module path as before).

use super::*;
use crate::Driver;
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
        context.gr_read_chain_queued(
            residual, gamma, dw, uw, epsilon, xn, down, activated, gates, products, mixed,
        )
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
            let x = if pattern == 0 {
                if i % 2 == 0 { 0.0f32 } else { -0.0f32 }
            } else {
                ((i % 37) as f32 - 18.0) / 32.0
            };
            x.to_le_bytes()
        })
        .collect()
}
#[test]
#[ignore = "Root-only new same-kernel queued GR completion boundary"]
fn original_first_queued_gr_read_exact_and_status_reset() {
    assert_eq!(
        std::env::var("LELEKA_STRA169_RUN_QUEUED_GR").as_deref(),
        Ok("yes")
    );
    let driver = Driver::load().expect("installed driver");
    let device = driver.device(0).expect("device");
    let context = device
        .create_context(32 * 1024 * 1024)
        .expect("bounded context");
    let result: Result<(u64, u32)> = (|| {
        let mut inputs = [
            context.allocate(40960)?,
            context.allocate(40960)?,
            context.allocate(6553600)?,
            context.allocate(6553600)?,
        ];
        let mut outputs = [
            context.allocate(40960)?,
            context.allocate(1280)?,
            context.allocate(1280)?,
            context.allocate(40960)?,
            context.allocate(40960)?,
            context.allocate(10240)?,
        ];
        let operation: Result<(u64, u32)> = (|| {
            inputs[1].copy_from(
                &(0..10240usize)
                    .flat_map(|i| (1.0f32 + (i % 7) as f32 / 16.0).to_le_bytes())
                    .collect::<Vec<_>>(),
            )?;
            // Sanitized exact BF16 powers and sign bits, independent of
            // candidate outputs. Original admitted kernels are the oracle.
            for (role, weight) in inputs[2..].iter_mut().enumerate() {
                let bytes: Vec<_> = (0..3276800usize)
                    .flat_map(|i| {
                        let bits = if (i + role) % 3 == 0 {
                            0x3b00u16
                        } else {
                            0xbb00u16
                        };
                        bits.to_le_bytes()
                    })
                    .collect();
                weight.copy_from(&bytes)?;
            }
            let mut mismatches = 0u64;
            let mut guards = 0u32;
            let mut reset_expected = None;
            for pattern in 0..2 {
                inputs[0].copy_from(&residual_bytes(pattern))?;
                let original_mask = execute_read(&context, &inputs, &mut outputs, false, 1e-6)?;
                let expected = read_outputs(&outputs)?;
                let candidate_mask = execute_read(&context, &inputs, &mut outputs, true, 1e-6)?;
                let actual = read_outputs(&outputs)?;
                if original_mask != 0 || candidate_mask != original_mask {
                    mismatches += 1;
                }
                for (x, y) in expected.iter().zip(&actual) {
                    mismatches += x
                        .chunks_exact(4)
                        .zip(y.chunks_exact(4))
                        .filter(|(a, b)| a != b)
                        .count() as u64;
                }
                if pattern == 1 {
                    reset_expected = Some(expected);
                }
            }
            let before = read_outputs(&outputs)?;
            if execute_read(&context, &inputs, &mut outputs, true, -1.0)
                != Err(Error::InvalidQwenShape)
            {
                mismatches += 1;
            }
            if read_outputs(&outputs)? != before {
                mismatches += 1;
            }
            guards += 1;
            // Full-state late NaN: compare actual original finite mask,
            // then prove dedicated status reset by a valid recovery.
            let mut invalid = residual_bytes(1);
            invalid[40956..].copy_from_slice(&f32::NAN.to_le_bytes());
            inputs[0].copy_from(&invalid)?;
            let old = execute_read(&context, &inputs, &mut outputs, false, 1e-6)?;
            let queued = execute_read(&context, &inputs, &mut outputs, true, 1e-6)?;
            if old == 0 || old != queued {
                mismatches += 1;
            }
            guards += 1;
            inputs[0].copy_from(&residual_bytes(1))?;
            if execute_read(&context, &inputs, &mut outputs, true, 1e-6)? != 0
                || read_outputs(&outputs)? != reset_expected.ok_or(Error::InvalidQwenShape)?
            {
                mismatches += 1;
            }
            guards += 1;
            if outputs.iter().map(|b| b.bytes).ne(OUTPUT_BYTES) {
                mismatches += 1;
            }
            Ok((mismatches, guards))
        })();
        // Attempt every owned release even after any primary refusal.
        let mut cleanup = Ok(());
        for buffer in outputs.into_iter().chain(inputs) {
            cleanup = combine(cleanup, buffer.release());
        }
        combine(operation, cleanup)
    })();
    let allocated = context.allocated_bytes();
    let result = combine(result, context.close());
    let (mismatches, guards) = result.expect("completed new boundary with exhaustive cleanup");
    assert_eq!(allocated, 0);
    assert_eq!(mismatches, 0);
    assert_eq!(guards, 3);
    eprintln!(
        "QUEUED_GR PASS exact_words=67840 old_first=true all6_outputs=true status_reset=true guards={guards} allocated0=true"
    );
}
