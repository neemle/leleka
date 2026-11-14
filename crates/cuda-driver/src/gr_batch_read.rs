//! Closed T-bank adapter for the original GR arithmetic. No host scalar read
//! loop: all actual row offsets are admitted before one queued completion.
//! This preserves MMVF F32 operands/reduction; it does not claim Strata GEMM
//! rounding equivalence or expose a model/row/finite capability.
use super::{
    Arguments, Context, DeviceBuffer, Error, FixedKernel, Operation, Result, combine, ffi, qwen_ffi, ranges_layout,
    registered,
};

const SIZES: [usize; 11] = [40960, 40960, 1280, 1280, 40960, 40960, 10240, 16, 10240, 40960, 32];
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
const STAGES: [&str; 7] = ["GR norm", "GR down", "GR silu", "GR up", "GR products", "GR mixed", "GR inject"];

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
                assert_eq!(checked_row(tokens, tokens, bytes), Err(Error::InvalidQwenShape));
            }
        }
        for invalid in [0, 65, usize::MAX] {
            assert_eq!(checked_row(invalid, 0, 40960), Err(Error::InvalidQwenShape));
        }
    }
}

#[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64", feature = "cuda-driver"))]
mod installed {
    use super::*;
    use crate::Driver;

    fn upload<'a>(context: &'a Context<'a>, bytes: &[u8]) -> Result<DeviceBuffer<'a>> {
        let mut buffer = context.allocate(bytes.len())?;
        buffer.copy_from(bytes)?;
        Ok(buffer)
    }
    type OriginalValues = (Box<[f32]>, Box<[f32]>, Box<[f32]>);
    /// The ten buffers of one independent pass, named by role.
    struct Pass<'a, 'c> {
        residual: &'a mut DeviceBuffer<'c>,
        xn: &'a mut DeviceBuffer<'c>,
        down: &'a mut DeviceBuffer<'c>,
        activated: &'a mut DeviceBuffer<'c>,
        gates: &'a mut DeviceBuffer<'c>,
        products: &'a mut DeviceBuffer<'c>,
        mixed: &'a mut DeviceBuffer<'c>,
        inject: &'a mut DeviceBuffer<'c>,
        output: &'a mut DeviceBuffer<'c>,
        candidate: &'a mut DeviceBuffer<'c>,
    }
    impl Pass<'_, '_> {
        /// Norm, down, silu, up: every intermediate is read back and finite-checked.
        fn front(&mut self, context: &Context<'_>, weights: [&DeviceBuffer<'_>; 4]) -> Result<()> {
            context.gr_norm_f32(self.residual, weights[0], 1e-6, self.xn)?;
            decode(self.xn)?;
            context.gr_down_projection_bf16_f32(weights[1], self.xn, self.down)?;
            decode(self.down)?;
            context.gr_down_silu_hc_f32(self.down, self.activated)?;
            decode(self.activated)?;
            context.gr_up_projection_bf16_f32(weights[2], self.activated, self.gates)?;
            decode(self.gates)?;
            Ok(())
        }
        /// Gate mean, injection and the residual update.
        fn back(
            &mut self,
            context: &Context<'_>,
            weights: [&DeviceBuffer<'_>; 4],
            block: &[f32],
        ) -> Result<OriginalValues> {
            context.gr_gate_mean_layer_fused_f32(self.xn, self.gates, self.products, self.mixed)?;
            decode(self.products)?;
            let mixed_values = decode(self.mixed)?;
            context.gr_inject_projection_bf16_f32(weights[3], self.xn, self.inject)?;
            let injection_values = decode(self.inject)?;
            self.output.copy_from_owned(encode(block)?)?;
            context.gr_inject_residual_f32(self.residual, self.output, self.inject, self.candidate)?;
            Ok((mixed_values, injection_values, decode(self.candidate)?))
        }
    }
    /// One pass over the ten buffers: upload the streams, then the front and the back.
    fn original_pass(
        context: &Context<'_>,
        weights: [&DeviceBuffer<'_>; 4],
        (streams, block): (&[f32], &[f32]),
        buffers: &mut [DeviceBuffer<'_>],
    ) -> Result<OriginalValues> {
        buffers[0].copy_from_owned(encode(streams)?)?;
        let [residual, xn, down, activated, gates, products, mixed, inject, output, candidate] = buffers else {
            return Err(Error::InvalidQwenShape);
        };
        let mut pass = Pass { residual, xn, down, activated, gates, products, mixed, inject, output, candidate };
        // Original independently completed calls and complete readback
        // are evaluated FIRST, including every intermediate finite check.
        pass.front(context, weights)?;
        pass.back(context, weights, block)
    }
    fn original(
        context: &Context<'_>,
        weights: [&DeviceBuffer<'_>; 4],
        streams: &[f32],
        block: &[f32],
    ) -> Result<OriginalValues> {
        let mut buffers = Vec::new();
        buffers.try_reserve_exact(10).map_err(|_| Error::HostAllocation)?;
        for bytes in SIZES.iter().take(10) {
            buffers.push(context.allocate(*bytes)?);
        }
        let result = original_pass(context, weights, (streams, block), &mut buffers);
        let cleanup = buffers.into_iter().rev().fold(Ok(()), |old, buffer| combine(old, buffer.release()));
        combine(result, cleanup)
    }

    /// The context and the four actual weight banks every pass of the gate reads.
    struct Rig<'a> {
        context: &'a Context<'a>,
        refs: [&'a DeviceBuffer<'a>; 4],
    }
    /// Bit patterns of one weight bank: BF16 sparse values, or F32 ones.
    fn weight_bytes(count: usize, bf16: bool) -> Vec<u8> {
        let mut bytes = Vec::new();
        for i in 0..count {
            let value = if bf16 { if i % 13 == 0 { 0.015625f32 } else { 0.0 } } else { 1.0f32 };
            if bf16 {
                bytes.extend_from_slice(&((value.to_bits() >> 16) as u16).to_le_bytes());
            } else {
                bytes.extend_from_slice(&value.to_le_bytes());
            }
        }
        bytes
    }
    fn weight_buffers<'a>(context: &'a Context<'a>) -> Vec<DeviceBuffer<'a>> {
        let mut weights = Vec::new();
        for (count, bf16) in [(10240, false), (320 * 10240, true), (10240 * 320, true), (4 * 10240, true)] {
            weights.push(upload(context, &weight_bytes(count, bf16)).unwrap());
        }
        weights
    }
    /// Host values of every output the bank has to reproduce, bit for bit.
    #[derive(Default)]
    struct Expected {
        mixed: Vec<f32>,
        inject: Vec<f32>,
        streams: Vec<f32>,
        ffn_mixed: Vec<f32>,
        ffn_inject: Vec<f32>,
    }
    /// The original row-by-row passes: attention outputs, then the FFN read of the updated streams.
    fn expected_rows(rig: &Rig<'_>, streams: &[f32], blocks: &[f32]) -> Result<Expected> {
        let tokens = streams.len() / 10240;
        let mut expected = Expected::default();
        for row in 0..tokens {
            let (mixed, inject, next) = original(
                rig.context,
                rig.refs,
                &streams[row * 10240..(row + 1) * 10240],
                &blocks[row * 2560..(row + 1) * 2560],
            )?;
            expected.mixed.extend_from_slice(&mixed);
            expected.inject.extend_from_slice(&inject);
            expected.streams.extend_from_slice(&next);
        }
        for row in 0..tokens {
            let (mixed, inject, _) = original(
                rig.context,
                rig.refs,
                &expected.streams[row * 10240..(row + 1) * 10240],
                &blocks[row * 2560..(row + 1) * 2560],
            )?;
            expected.ffn_mixed.extend_from_slice(&mixed);
            expected.ffn_inject.extend_from_slice(&inject);
        }
        Ok(expected)
    }
    /// Reads, injects and reads the bank again; (all words equal the expected bits, number of words).
    fn bank_words(
        bank: &mut GrMicrobatchRead<'_>,
        rig: &Rig<'_>,
        blocks: &[f32],
        expected: &Expected,
    ) -> Result<(bool, usize)> {
        let first = bank.read(rig.refs, 1e-6)?;
        let injected = bank.inject(blocks)?;
        let ffn = bank.read(rig.refs, 1e-6)?;
        let actual = first
            .mixed
            .iter()
            .chain(first.inject.iter())
            .chain(injected.iter())
            .chain(ffn.mixed.iter())
            .chain(ffn.inject.iter());
        let expected = expected
            .mixed
            .iter()
            .chain(expected.inject.iter())
            .chain(expected.streams.iter())
            .chain(expected.ffn_mixed.iter())
            .chain(expected.ffn_inject.iter());
        Ok(compare_bits(actual, expected))
    }
    /// (all pairs equal bit for bit, number of pairs)
    fn compare_bits<'a>(
        actual: impl Iterator<Item = &'a f32>,
        expected: impl Iterator<Item = &'a f32>,
    ) -> (bool, usize) {
        let mut same = true;
        let mut words = 0usize;
        for (a, b) in actual.zip(expected) {
            same &= a.to_bits() == b.to_bits();
            words += 1;
        }
        (same, words)
    }
    /// One microbatch of `tokens` rows against the original row-by-row passes.
    fn check_tokens(rig: &Rig<'_>, tokens: usize) -> Result<usize> {
        let streams: Vec<f32> = (0..tokens * 10240)
            .map(|i| if i % 29 == 0 { -0.0 } else { ((i % 97) as f32 - 48.) * 0.00390625 })
            .collect();
        let blocks: Vec<f32> = (0..tokens * 2560).map(|i| ((i % 19) as f32 - 9.) * 0.015625).collect();
        let expected = expected_rows(rig, &streams, &blocks)?;
        let mut bank = rig.context.gr_microbatch_read(tokens, &streams)?;
        let attempted = bank_words(&mut bank, rig, &blocks, &expected);
        // Release all real T banks before turning a numerical mismatch
        // into a gate failure. No fake model/current-row authority.
        let (same, words) = combine(attempted, bank.close())?;
        if !same {
            return Err(Error::InvalidDriverValue("GR micro old-first bit mismatch"));
        }
        Ok(words)
    }

    /// The inputs of the late-gamma fault pairs.
    struct Faults<'a> {
        streams: &'a [f32],
        blocks: &'a [f32],
        expected: &'a [f32],
    }
    /// A late gamma NaN/Inf: the old full read refuses first, then the bank status, and the bank stays usable.
    fn fault_refusal<'a>(
        rig: &Rig<'a>,
        bank: &mut GrMicrobatchRead<'a>,
        inputs: &Faults<'_>,
        invalid: f32,
    ) -> Result<()> {
        let mut gamma = vec![1f32; 10240];
        gamma[10239] = invalid;
        let bad = upload(rig.context, &encode(&gamma)?)?;
        let bad_refs = [&bad, rig.refs[1], rig.refs[2], rig.refs[3]];
        let old = original(rig.context, bad_refs, &inputs.streams[..10240], &inputs.blocks[..2560]);
        let changed = bank.read(bad_refs, 1e-6);
        let refused = matches!(old, Err(Error::NonFiniteMmqOutput(_)))
            && matches!(changed, Err(Error::NonFiniteMmqOutput("GR norm")))
            && !bank.is_failed();
        bad.release()?;
        if !refused {
            return Err(Error::InvalidDriverValue("GR micro full finite arbitration"));
        }
        Ok(())
    }
    /// Valid weights reuse the completed numerical-refusal owner; an invalid block is refused before any write.
    fn fault_recovery(rig: &Rig<'_>, bank: &mut GrMicrobatchRead<'_>, inputs: &Faults<'_>, invalid: f32) -> Result<()> {
        let valid = bank.read(rig.refs, 1e-6)?;
        if !valid.mixed[..2560].iter().zip(inputs.expected.iter()).all(|(a, b)| a.to_bits() == b.to_bits()) {
            return Err(Error::InvalidDriverValue("GR micro status reset"));
        }
        let mut invalid_block = inputs.blocks.to_vec();
        let last = invalid_block.len() - 1;
        invalid_block[last] = invalid;
        let before = bank.phase;
        if !matches!(bank.inject(&invalid_block), Err(Error::InvalidDriverValue("GR micro block finite")))
            || bank.phase != before
            || bank.is_failed()
        {
            return Err(Error::InvalidDriverValue("GR micro prewrite refusal"));
        }
        bank.inject(inputs.blocks)?;
        Ok(())
    }
    /// One fault pair, then a fresh bank with the same FIRST-reference input for the next one.
    fn fault_pair<'a>(rig: &Rig<'a>, bank: &mut GrMicrobatchRead<'a>, inputs: &Faults<'_>, invalid: f32) -> Result<()> {
        fault_refusal(rig, bank, inputs, invalid)?;
        fault_recovery(rig, bank, inputs, invalid)?;
        // Healthy bank reuse is already bit-tested above. Restore
        // the same FIRST-reference input for the next fault pair.
        let replacement = rig.context.gr_microbatch_read(3, inputs.streams)?;
        let old_bank = std::mem::replace(bank, replacement);
        old_bank.close()?;
        Ok(())
    }
    /// Same ONE changed-bank entry: a late gamma NaN/Inf is
    /// observed by the old full read FIRST, then ordered bank status;
    /// valid weights reuse the completed numerical-refusal owner.
    fn check_faults(rig: &Rig<'_>) -> Result<()> {
        let streams: Vec<f32> = (0..3 * 10240).map(|i| ((i % 31) as f32 + 1.) / 32.).collect();
        let blocks = vec![0.125f32; 3 * 2560];
        let expected = original(rig.context, rig.refs, &streams[..10240], &blocks[..2560])?.0;
        let mut bank = rig.context.gr_microbatch_read(3, &streams)?;
        let inputs = Faults { streams: &streams, blocks: &blocks, expected: &expected };
        let faults = (|| {
            let mut observations = 0;
            for invalid in [f32::NAN, f32::INFINITY] {
                fault_pair(rig, &mut bank, &inputs, invalid)?;
                observations += 3;
            }
            Ok(observations)
        })();
        let observations = combine(faults, bank.close())?;
        if observations != 6 {
            return Err(Error::InvalidDriverValue("GR micro guard count"));
        }
        Ok(())
    }
    /// All token counts against the original passes, then the fault pairs; the number of words compared.
    fn check_rig(context: &Context<'_>, weights: &[DeviceBuffer<'_>]) -> Result<usize> {
        let refs: [&DeviceBuffer<'_>; 4] =
            weights.iter().collect::<Vec<_>>().try_into().map_err(|_| Error::InvalidQwenShape)?;
        let rig = Rig { context, refs };
        let mut words = 0usize;
        for tokens in [1usize, 3, 64] {
            words += check_tokens(&rig, tokens)?;
        }
        check_faults(&rig)?;
        Ok(words)
    }
    #[test]
    #[ignore = "Root-only changed genuine T-bank transport arithmetic gate"]
    fn original_first_microbank_read_inject_ffn_all_rows_bits_and_cleanup() {
        assert_eq!(std::env::var("LELEKA_STRA169_RUN_GR_MICROBATCH").as_deref(), Ok("yes"));
        let driver = Driver::load().unwrap();
        let device = driver.device(0).unwrap();
        let context = device.create_context(192 * 1024 * 1024).unwrap();
        let weights = weight_buffers(&context);
        let result = check_rig(&context, &weights);
        let cleanup = weights.into_iter().rev().fold(Ok(()), |old, buffer| combine(old, buffer.release()));
        let allocated = context.allocated_bytes();
        let closed = context.close();
        let words = combine(combine(result, cleanup), closed).unwrap();
        assert_eq!(allocated, 0);
        eprintln!("GR microbank original-FIRST words={words} bit_exact=true allocated0=true context_closed=true");
    }
}
#[path = "gr_batch_read/context.rs"]
mod context;
#[allow(unused_imports)]
use context::checked_row;
#[allow(unused_imports)]
use context::encode;
#[path = "gr_batch_read/gr_microbatch_read.rs"]
mod gr_microbatch_read;
#[path = "gr_batch_read/gr_microbatch_read_drop.rs"]
mod gr_microbatch_read_drop;
#[allow(unused_imports)]
use gr_microbatch_read_drop::decode;
