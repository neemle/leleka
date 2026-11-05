//! Moved out of the parent file by STRA-338 (same module path as before).

use super::*;
use crate::Driver;
fn encode(values: impl Iterator<Item = f32>) -> Vec<u8> {
    values.flat_map(f32::to_le_bytes).collect()
}
fn read_pair(next: &DeviceBuffer<'_>, output: &DeviceBuffer<'_>) -> Result<[Vec<u8>; 2]> {
    let mut state = vec![0; 3145728];
    let mut readout = vec![0; 24576];
    next.copy_to(&mut state)?;
    output.copy_to(&mut readout)?;
    Ok([state, readout])
}
fn count_difference(expected: &[Vec<u8>; 2], actual: &[Vec<u8>; 2]) -> u64 {
    expected
        .iter()
        .zip(actual)
        .map(|(x, y)| {
            x.chunks_exact(4)
                .zip(y.chunks_exact(4))
                .filter(|(a, b)| a != b)
                .count() as u64
        })
        .sum()
}
#[test]
#[ignore = "Root-only new GDN whole-product transport boundary"]
fn original_first_gdn_full_products_exact_and_whole_owner_guards() {
    assert_eq!(
        std::env::var("LELEKA_STRA169_RUN_GDN_PRODUCTS").as_deref(),
        Ok("yes")
    );
    let driver = Driver::load().expect("installed driver");
    let device = driver.device(0).expect("device");
    let context = device
        .create_context(24 * 1024 * 1024)
        .expect("bounded context");
    let result: Result<(u64, u32)> = (|| {
        let mut inputs = [
            context.allocate(3145728)?,
            context.allocate(40960)?,
            context.allocate(40960)?,
            context.allocate(192)?,
            context.allocate(192)?,
        ];
        let mut uploaded = [
            context.allocate(8192)?,
            context.allocate(8192)?,
            context.allocate(24576)?,
            context.allocate(192)?,
            context.allocate(192)?,
        ];
        let mut outputs = [
            context.allocate(3145728)?,
            context.allocate(24576)?,
            context.allocate(3145728)?,
            context.allocate(24576)?,
        ];
        let operation: Result<(u64, u32)> = (|| {
            let mut mismatches = 0u64;
            let mut guards = 0u32;
            let mut last_expected = None;
            let mut last_qk = Vec::new();
            let mut last_h = Vec::new();
            for pattern in 0..2usize {
                let state = encode((0..786432usize).map(|i| {
                    if pattern == 0 {
                        if i % 2 == 0 { 0.0f32 } else { -0.0f32 }
                    } else {
                        ((i % 13) as f32 - 6.0) / 1024.0
                    }
                }));
                let qk = encode((0..10240usize).map(|i| {
                    if i >= 4096 {
                        17.0f32 + (i % 7) as f32
                    } else if pattern == 0 {
                        if i % 2 == 0 { 0.0f32 } else { -0.0f32 }
                    } else {
                        ((i % 11) as f32 - 5.0) / 64.0
                    }
                }));
                let h = encode((0..10240usize).map(|i| {
                    if i < 4096 {
                        -23.0f32 - (i % 9) as f32
                    } else if pattern == 0 {
                        if i % 2 == 0 { 0.0f32 } else { -0.0f32 }
                    } else {
                        ((i % 29) as f32 - 14.0) / 32.0
                    }
                }));
                let gate = encode((0..48usize).map(|i| -0.0625f32 * (1 + (i % 5)) as f32));
                let beta = encode((0..48usize).map(|i| 0.125f32 + (i % 7) as f32 / 16.0));
                inputs[0].copy_from(&state)?;
                // Independent OLD marshaling FIRST from canonical host
                // slices, not candidate handles or fitted expected math.
                uploaded[0].copy_from(&qk[..8192])?;
                uploaded[1].copy_from(&qk[8192..16384])?;
                uploaded[2].copy_from(&h[16384..])?;
                uploaded[3].copy_from(&gate)?;
                uploaded[4].copy_from(&beta)?;
                {
                    let [next, output, _, _] = &mut outputs;
                    context.gdn_step_f32(
                        &inputs[0],
                        &uploaded[0],
                        &uploaded[1],
                        &uploaded[2],
                        &uploaded[3],
                        &uploaded[4],
                        next,
                        output,
                    )?;
                }
                let expected = read_pair(&outputs[0], &outputs[1])?;
                if expected.iter().any(|bytes| {
                    bytes.chunks_exact(4).any(|b| {
                        !f32::from_le_bytes(b.try_into().expect("four bytes")).is_finite()
                    })
                }) {
                    mismatches += 1;
                }
                inputs[1].copy_from(&qk)?;
                inputs[2].copy_from(&h)?;
                inputs[3].copy_from(&gate)?;
                inputs[4].copy_from(&beta)?;
                {
                    let [_, _, next, output] = &mut outputs;
                    context.gdn_step_from_products_f32(
                        &inputs[0], &inputs[1], &inputs[2], &inputs[3], &inputs[4], next,
                        output,
                    )?;
                }
                mismatches +=
                    count_difference(&expected, &read_pair(&outputs[2], &outputs[3])?);
                last_expected = Some(expected);
                last_qk = qk;
                last_h = h;
            }
            // Only unused portions are poisoned. The same original old
            // expected output proves exact fixed subrange association.
            for bytes in last_qk[16384..].chunks_exact_mut(4) {
                bytes.copy_from_slice(&f32::NAN.to_le_bytes());
            }
            for bytes in last_h[..16384].chunks_exact_mut(4) {
                bytes.copy_from_slice(&f32::INFINITY.to_le_bytes());
            }
            inputs[1].copy_from(&last_qk)?;
            inputs[2].copy_from(&last_h)?;
            {
                let [_, _, next, output] = &mut outputs;
                context.gdn_step_from_products_f32(
                    &inputs[0], &inputs[1], &inputs[2], &inputs[3], &inputs[4], next, output,
                )?;
            }
            mismatches += count_difference(
                &last_expected.ok_or(Error::InvalidQwenShape)?,
                &read_pair(&outputs[2], &outputs[3])?,
            );
            let before = read_pair(&outputs[2], &outputs[3])?;
            // New whole-owner admission must reject both full shape gaps
            // before writing either next-state or readout candidate.
            let bad = context.allocate(40956)?;
            let shape_operation: Result<()> = (|| {
                let [_, _, next, output] = &mut outputs;
                if context.gdn_step_from_products_f32(
                    &inputs[0], &bad, &inputs[2], &inputs[3], &inputs[4], next, output,
                ) != Err(Error::InvalidQwenShape)
                {
                    mismatches += 1;
                }
                if context.gdn_step_from_products_f32(
                    &inputs[0], &inputs[1], &bad, &inputs[3], &inputs[4], next, output,
                ) != Err(Error::InvalidQwenShape)
                {
                    mismatches += 1;
                }
                Ok(())
            })();
            combine(shape_operation, bad.release())?;
            guards += 2;
            let foreign_context = device.create_context(1024 * 1024)?;
            let foreign = foreign_context.allocate(40960)?;
            let context_operation: Result<()> = (|| {
                let [_, _, next, output] = &mut outputs;
                if context.gdn_step_from_products_f32(
                    &inputs[0], &foreign, &inputs[2], &inputs[3], &inputs[4], next, output,
                ) != Err(Error::ContextMismatch)
                {
                    mismatches += 1;
                }
                Ok(())
            })();
            let context_operation = combine(context_operation, foreign.release());
            combine(context_operation, foreign_context.close())?;
            guards += 1;
            // Safe public mutable references cannot express state==next.
            // Test the SAME private whole-owner admission with duplicated
            // actual immutable owner refs; no forged buffer or launch.
            let mut whole = Operation::GdnStep.layout();
            whole.bytes = [3145728, 40960, 40960, 192, 192, 3145728, 24576, 0, 0];
            whole.align = [4; 9];
            whole.count = 7;
            whole.outputs = 0b1100000;
            let alias = admission(
                &context,
                &[
                    &inputs[0],
                    &inputs[1],
                    &inputs[2],
                    &inputs[3],
                    &inputs[4],
                    &inputs[0],
                    &outputs[3],
                ],
                Admission {
                    operation: Operation::GdnStep,
                    layout: Ok(whole),
                    asset: qwen_ffi::asset(Operation::GdnStep),
                    epsilon: 0.0,
                    in_place: false,
                },
            );
            if !matches!(alias, Err(Error::OutputAliasesInput)) {
                mismatches += 1;
            }
            guards += 1;
            if read_pair(&outputs[2], &outputs[3])? != before {
                mismatches += 1;
            }
            Ok((mismatches, guards))
        })();
        let mut cleanup = Ok(());
        for buffer in outputs.into_iter().chain(uploaded).chain(inputs) {
            cleanup = combine(cleanup, buffer.release());
        }
        combine(operation, cleanup)
    })();
    let allocated = context.allocated_bytes();
    let result = combine(result, context.close());
    let (mismatches, guards) = result.expect("completed changed GDN boundary and cleanup");
    assert_eq!(allocated, 0);
    assert_eq!(mismatches, 0);
    assert_eq!(guards, 4);
    eprintln!(
        "GDN_PRODUCTS PASS finite_words=1585152 unused_tail_words=792576 exact_words=2377728 old_first=true next_state_and_readout=true guards={guards} allocated0=true"
    );
}
