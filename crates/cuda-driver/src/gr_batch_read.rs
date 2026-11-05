//! Closed T-bank adapter for the original GR arithmetic. No host scalar read
//! loop: all actual row offsets are admitted before one queued completion.
//! This preserves MMVF F32 operands/reduction; it does not claim Strata GEMM
//! rounding equivalence or expose a model/row/finite capability.
use super::*;

const SIZES: [usize; 11] = [
    40960, 40960, 1280, 1280, 40960, 40960, 10240, 16, 10240, 40960, 32,
];
const OPS: [Operation; 6] = [
    Operation::Norm,
    Operation::Down,
    Operation::DownSilu,
    Operation::Up,
    Operation::LayerGate,
    Operation::InjectProjection,
];
const RESERVE: usize = 128 * 1024 * 1024;

/// Complete host outputs from the actual corresponding whole T banks.
pub struct GrMicroValues {
    pub mixed: Box<[f32]>,
    pub inject: Box<[f32]>,
}

/// One actual current microbatch, exclusively owned through attention write
/// and the immediate FFN read. Whole candidate/residual owners are swapped
/// only after completed full finite readback; no arbitrary subview is public.
pub struct GrMicrobatchRead<'ctx> {
    context: &'ctx Context<'ctx>,
    tokens: usize,
    buffers: [Option<DeviceBuffer<'ctx>>; 11],
    finite_module: Option<ffi::ModuleHandle>,
    finite: Option<ffi::FunctionHandle>,
    phase: u8,
    failed: bool,
}
const STAGES: [&str; 7] = [
    "GR norm",
    "GR down",
    "GR silu",
    "GR up",
    "GR products",
    "GR mixed",
    "GR inject",
];

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn closed_micro_offsets_cover_disjoint_whole_banks_without_tail_views() {
        for tokens in [1, 2, 3, 63, 64] {
            for bytes in SIZES {
                let mut end = 0;
                for row in 0..tokens {
                    let (whole, offset) = checked_row(tokens, row, bytes).unwrap();
                    assert_eq!(offset, end);
                    end = offset + bytes;
                    assert!(end <= whole);
                }
                assert_eq!(end, tokens * bytes);
                assert_eq!(
                    checked_row(tokens, tokens, bytes),
                    Err(Error::InvalidQwenShape)
                );
            }
        }
        for invalid in [0, 65, usize::MAX] {
            assert_eq!(checked_row(invalid, 0, 40960), Err(Error::InvalidQwenShape));
        }
    }
}

#[cfg(all(
    test,
    any(target_os = "linux", target_os = "windows"),
    target_arch = "x86_64",
    feature = "cuda-driver"
))]
mod installed {
    use super::*;
    use crate::Driver;

    fn upload<'a>(context: &'a Context<'a>, bytes: &[u8]) -> Result<DeviceBuffer<'a>> {
        let mut buffer = context.allocate(bytes.len())?;
        buffer.copy_from(bytes)?;
        Ok(buffer)
    }
    type OriginalValues = (Box<[f32]>, Box<[f32]>, Box<[f32]>);
    fn original(
        context: &Context<'_>,
        weights: [&DeviceBuffer<'_>; 4],
        streams: &[f32],
        block: &[f32],
    ) -> Result<OriginalValues> {
        let mut buffers = Vec::new();
        buffers
            .try_reserve_exact(10)
            .map_err(|_| Error::HostAllocation)?;
        for bytes in SIZES.iter().take(10) {
            buffers.push(context.allocate(*bytes)?);
        }
        let result = (|| {
            buffers[0].copy_from_owned(encode(streams)?)?;
            let [
                residual,
                xn,
                down,
                activated,
                gates,
                products,
                mixed,
                inject,
                output,
                candidate,
            ] = buffers.as_mut_slice()
            else {
                return Err(Error::InvalidQwenShape);
            };
            // Original independently completed calls and complete readback
            // are evaluated FIRST, including every intermediate finite check.
            context.gr_norm_f32(residual, weights[0], 1e-6, xn)?;
            decode(xn)?;
            context.gr_down_projection_bf16_f32(weights[1], xn, down)?;
            decode(down)?;
            context.gr_down_silu_hc_f32(down, activated)?;
            decode(activated)?;
            context.gr_up_projection_bf16_f32(weights[2], activated, gates)?;
            decode(gates)?;
            context.gr_gate_mean_layer_fused_f32(xn, gates, products, mixed)?;
            decode(products)?;
            let mixed_values = decode(mixed)?;
            context.gr_inject_projection_bf16_f32(weights[3], xn, inject)?;
            let injection_values = decode(inject)?;
            output.copy_from_owned(encode(block)?)?;
            context.gr_inject_residual_f32(residual, output, inject, candidate)?;
            Ok((mixed_values, injection_values, decode(candidate)?))
        })();
        let cleanup = buffers
            .into_iter()
            .rev()
            .fold(Ok(()), |old, buffer| combine(old, buffer.release()));
        combine(result, cleanup)
    }
    #[test]
    #[ignore = "Root-only changed genuine T-bank transport arithmetic gate"]
    fn original_first_microbank_read_inject_ffn_all_rows_bits_and_cleanup() {
        assert_eq!(
            std::env::var("LELEKA_STRA169_RUN_GR_MICROBATCH").as_deref(),
            Ok("yes")
        );
        let driver = Driver::load().unwrap();
        let device = driver.device(0).unwrap();
        let context = device.create_context(192 * 1024 * 1024).unwrap();
        let mut weights = Vec::new();
        for (count, bf16) in [
            (10240, false),
            (320 * 10240, true),
            (10240 * 320, true),
            (4 * 10240, true),
        ] {
            let mut bytes = Vec::new();
            for i in 0..count {
                let value = if bf16 {
                    if i % 13 == 0 { 0.015625f32 } else { 0.0 }
                } else {
                    1.0f32
                };
                if bf16 {
                    bytes.extend_from_slice(&((value.to_bits() >> 16) as u16).to_le_bytes());
                } else {
                    bytes.extend_from_slice(&value.to_le_bytes());
                }
            }
            weights.push(upload(&context, &bytes).unwrap());
        }
        let result = (|| -> Result<usize> {
            let refs: [&DeviceBuffer<'_>; 4] = weights
                .iter()
                .collect::<Vec<_>>()
                .try_into()
                .map_err(|_| Error::InvalidQwenShape)?;
            let mut words = 0usize;
            for tokens in [1usize, 3, 64] {
                let streams: Vec<f32> = (0..tokens * 10240)
                    .map(|i| {
                        if i % 29 == 0 {
                            -0.0
                        } else {
                            ((i % 97) as f32 - 48.) * 0.00390625
                        }
                    })
                    .collect();
                let blocks: Vec<f32> = (0..tokens * 2560)
                    .map(|i| ((i % 19) as f32 - 9.) * 0.015625)
                    .collect();
                let mut expected_mixed = Vec::new();
                let mut expected_inject = Vec::new();
                let mut expected_streams = Vec::new();
                for row in 0..tokens {
                    let (mixed, inject, next) = original(
                        &context,
                        refs,
                        &streams[row * 10240..(row + 1) * 10240],
                        &blocks[row * 2560..(row + 1) * 2560],
                    )?;
                    expected_mixed.extend_from_slice(&mixed);
                    expected_inject.extend_from_slice(&inject);
                    expected_streams.extend_from_slice(&next);
                }
                let mut expected_ffn_mixed = Vec::new();
                let mut expected_ffn_inject = Vec::new();
                for row in 0..tokens {
                    let (mixed, inject, _) = original(
                        &context,
                        refs,
                        &expected_streams[row * 10240..(row + 1) * 10240],
                        &blocks[row * 2560..(row + 1) * 2560],
                    )?;
                    expected_ffn_mixed.extend_from_slice(&mixed);
                    expected_ffn_inject.extend_from_slice(&inject);
                }
                let mut bank = context.gr_microbatch_read(tokens, &streams)?;
                let attempted = (|| {
                    let first = bank.read(refs, 1e-6)?;
                    let injected = bank.inject(&blocks)?;
                    let ffn = bank.read(refs, 1e-6)?;
                    let actual = first
                        .mixed
                        .iter()
                        .chain(first.inject.iter())
                        .chain(injected.iter())
                        .chain(ffn.mixed.iter())
                        .chain(ffn.inject.iter());
                    let expected = expected_mixed
                        .iter()
                        .chain(expected_inject.iter())
                        .chain(expected_streams.iter())
                        .chain(expected_ffn_mixed.iter())
                        .chain(expected_ffn_inject.iter());
                    let mut same = true;
                    for (a, b) in actual.zip(expected) {
                        same &= a.to_bits() == b.to_bits();
                        words += 1;
                    }
                    Ok(same)
                })();
                // Release all real T banks before turning a numerical mismatch
                // into a gate failure. No fake model/current-row authority.
                let same = combine(attempted, bank.close())?;
                if !same {
                    return Err(Error::InvalidDriverValue("GR micro old-first bit mismatch"));
                }
            }
            // Same ONE changed-bank entry: a late gamma NaN/Inf is
            // observed by the old full read FIRST, then ordered bank status;
            // valid weights reuse the completed numerical-refusal owner.
            let streams: Vec<f32> = (0..3 * 10240)
                .map(|i| ((i % 31) as f32 + 1.) / 32.)
                .collect();
            let blocks = vec![0.125f32; 3 * 2560];
            let expected = original(&context, refs, &streams[..10240], &blocks[..2560])?.0;
            let mut bank = context.gr_microbatch_read(3, &streams)?;
            let faults = (|| {
                let mut observations = 0;
                for invalid in [f32::NAN, f32::INFINITY] {
                    let mut gamma = vec![1f32; 10240];
                    gamma[10239] = invalid;
                    let bad = upload(&context, &encode(&gamma)?)?;
                    let bad_refs = [&bad, refs[1], refs[2], refs[3]];
                    let old = original(&context, bad_refs, &streams[..10240], &blocks[..2560]);
                    let changed = bank.read(bad_refs, 1e-6);
                    let refused = matches!(old, Err(Error::NonFiniteMmqOutput(_)))
                        && matches!(changed, Err(Error::NonFiniteMmqOutput("GR norm")))
                        && !bank.is_failed();
                    bad.release()?;
                    if !refused {
                        return Err(Error::InvalidDriverValue(
                            "GR micro full finite arbitration",
                        ));
                    }
                    let valid = bank.read(refs, 1e-6)?;
                    if !valid.mixed[..2560]
                        .iter()
                        .zip(expected.iter())
                        .all(|(a, b)| a.to_bits() == b.to_bits())
                    {
                        return Err(Error::InvalidDriverValue("GR micro status reset"));
                    }
                    let mut invalid_block = blocks.clone();
                    let last = invalid_block.len() - 1;
                    invalid_block[last] = invalid;
                    let before = bank.phase;
                    if !matches!(
                        bank.inject(&invalid_block),
                        Err(Error::InvalidDriverValue("GR micro block finite"))
                    ) || bank.phase != before
                        || bank.is_failed()
                    {
                        return Err(Error::InvalidDriverValue("GR micro prewrite refusal"));
                    }
                    bank.inject(&blocks)?;
                    observations += 3;
                    // Healthy bank reuse is already bit-tested above. Restore
                    // the same FIRST-reference input for the next fault pair.
                    let replacement = context.gr_microbatch_read(3, &streams)?;
                    let old_bank = std::mem::replace(&mut bank, replacement);
                    old_bank.close()?;
                }
                Ok(observations)
            })();
            let observations = combine(faults, bank.close())?;
            if observations != 6 {
                return Err(Error::InvalidDriverValue("GR micro guard count"));
            }
            Ok(words)
        })();
        let cleanup = weights
            .into_iter()
            .rev()
            .fold(Ok(()), |old, buffer| combine(old, buffer.release()));
        let allocated = context.allocated_bytes();
        let closed = context.close();
        let words = combine(combine(result, cleanup), closed).unwrap();
        assert_eq!(allocated, 0);
        eprintln!(
            "GR microbank original-FIRST words={words} bit_exact=true allocated0=true context_closed=true"
        );
    }
}

#[path = "gr_batch_read/impl_context.rs"]
mod impl_context;
#[allow(unused_imports)]
use impl_context::checked_row;
#[allow(unused_imports)]
use impl_context::encode;
#[path = "gr_batch_read/impl_grmicrobatchread.rs"]
mod impl_grmicrobatchread;
#[path = "gr_batch_read/impl_drop_for_grmicrobatchread.rs"]
mod impl_drop_for_grmicrobatchread;
#[allow(unused_imports)]
use impl_drop_for_grmicrobatchread::decode;
