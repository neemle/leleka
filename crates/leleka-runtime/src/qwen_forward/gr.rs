//! Fixed GR admission seam. CUDA math candidates live in gr_fixed.ptx; the
//! stage stays closed until qualified dispatch and intermediate validation land.
#![allow(dead_code)]

use super::contract::{Dimension, Error, LayerId, Result, Stage, TokenLayer};
use super::dense_weight_cache::DenseWeightCache;
use super::input::PleReady;
use super::session::QwenStepTxn;
use crate::model_binding::qwen4exp_input::{
    BindingIdentity, GrWeights, InputBindingError, ModelBinding,
};
pub(crate) use crate::model_binding::qwen4exp_input::GrRole;
use leleka_cuda_driver::{Context, DeviceBuffer, Error as DriverError};
use std::{
    cell::{Cell, RefCell, RefMut},
    rc::Rc,
};

// Complete worst-case device charge: both BF16 matrices, norm and residual,
// every disjoint intermediate, injection matrix, and four injection scalars.
const READ_DEVICE_BYTES: usize =
    2 * 10240 * 320 * 2 + 5 * 10240 * 4 + 2 * 320 * 4 + 2560 * 4 + 4 * 10240 * 2 + 4 * 4 + 4;

// Fixed disjoint outputs are charged once before lazy MoE growth. Their
// contents are never a ready-result cache: the complete queued chain rewrites
// every active byte before any successful read publishes host capabilities.
const GR_OUTPUT_BYTES: [usize; 6] = [40960, 1280, 1280, 40960, 40960, 10240];
const GR_OUTPUT_DEVICE_BYTES: usize = 135680;
const GR_INJECT_BYTES: [usize; 4] = [16, 10240, 16, 40960];
const GR_OWNED_DEVICE_BYTES: usize = 40960 + GR_OUTPUT_DEVICE_BYTES + 51232;

// Closed diagnostic labels contain no tensor, request or artifact data.
#[derive(Debug)]
enum GrPhase {
    Inputs,
    Weights,
    QueuedRead,
    Norm,
    Down,
    Silu,
    Up,
    GateProducts,
    GateMixed,
    InjectProjection,
}

struct ReadCandidate {
    mixed: Box<[f32]>,
    inject: Option<[f32; 4]>,
}

// One eagerly charged actor-owned slot. It is immutable while leased to a
// GR read and is fully overwritten before the next lease can use its bytes.
pub(super) struct GrScratch<'ctx> {
    binding: BindingIdentity,
    context: &'ctx Context<'ctx>,
    residual: Option<DeviceBuffer<'ctx>>,
    outputs: Option<RefCell<[DeviceBuffer<'ctx>; 6]>>,
    read_inject: Option<RefCell<DeviceBuffer<'ctx>>>,
    injection: Option<RefCell<[DeviceBuffer<'ctx>; 3]>>,
    failed: Rc<Cell<bool>>,
}

// The host capability stays unchanged for every downstream stage. The private
// exclusive lease couples its exact original bytes to one matching injection.
pub(super) struct GrRead<'cache, 'ctx> {
    ready: ResidualReady,
    scratch: Option<RefMut<'cache, GrScratch<'ctx>>>,
    injected: bool,
}

pub(super) struct ResidualReady {
    identity: TokenLayer,
    binding: BindingIdentity,
    role: GrRole,
    streams: Box<[f32]>,
    mixed: Box<[f32]>,
    inject: [f32; 4],
}

pub(super) struct InjectedResidual {
    identity: TokenLayer,
    binding: BindingIdentity,
    role: GrRole,
    streams: Box<[f32]>,
}

pub(crate) struct GrStage;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gr_preflight_keeps_all_inputs_unchanged_on_shape_or_numeric_refusal() {
        let mut values = vec![-0.0_f32; 4 * 2560];
        let before: Vec<_> = values.iter().map(|v| v.to_bits()).collect();
        assert_eq!(validate_streams(&values), Ok(()));
        assert_eq!(
            validate_streams(&values[..values.len() - 1]),
            Err(Error::InvalidDimension)
        );
        assert_eq!(
            values.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            before
        );
        for invalid in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            values[10239] = invalid;
            let before: Vec<_> = values.iter().map(|v| v.to_bits()).collect();
            assert_eq!(validate_streams(&values), Err(Error::NonFinite));
            assert_eq!(
                values.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                before
            );
        }
    }

    #[test]
    fn gr_layer_identity_cannot_substitute_a_different_verified_extent() {
        let layer = LayerId::new(47, Dimension::new(48).unwrap()).unwrap();
        assert_eq!(validate_layer(layer, 48), Ok(()));
        assert_eq!(validate_layer(layer, 49), Err(Error::IdentityMismatch));
        assert_eq!(validate_layer(layer, 47), Err(Error::InvalidLayer));
        assert_eq!(validate_layer(layer, 0), Err(Error::InvalidDimension));
    }

    fn identity() -> TokenLayer {
        use super::super::contract::{Position, TokenId};
        TokenLayer::new(
            TokenId::new(0, Dimension::new(248_320).unwrap()).unwrap(),
            Position::new(0, crate::qwen_forward::contract::position_dimension()).unwrap(),
            LayerId::new(0, Dimension::new(48).unwrap()).unwrap(),
        )
    }

    #[test]
    fn gr_candidate_quiet_nan_refuses_late_failure_without_stream_publication() {
        let caller = vec![-0.0_f32; 4 * 2560];
        let before: Vec<_> = caller.iter().map(|v| v.to_bits()).collect();
        let mut candidate = vec![1.0_f32; 4 * 2560];
        candidate[10239] = f32::from_bits(0x7fc0_0000);
        assert!(matches!(
            InjectedResidual::from_candidates(
                identity(),
                BindingIdentity::test_identity(),
                GrRole::Attention(0),
                candidate.into_boxed_slice()
            ),
            Err(Error::NonFinite)
        ));
        assert_eq!(
            caller.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            before
        );
        let accepted = InjectedResidual::from_candidates(
            identity(),
            BindingIdentity::test_identity(),
            GrRole::Attention(0),
            caller.into_boxed_slice(),
        )
        .unwrap();
        assert_eq!(
            accepted
                .streams()
                .iter()
                .map(|v| v.to_bits())
                .collect::<Vec<_>>(),
            before
        );
        assert_eq!(accepted.identity(), identity());
    }

    #[test]
    fn gr_injected_capability_refuses_cross_model_or_wrong_stage_before_read() {
        let binding = BindingIdentity::test_identity();
        let other = BindingIdentity::test_identity();
        let residual = InjectedResidual::from_candidates(
            identity(),
            binding.clone(),
            GrRole::Attention(0),
            vec![-0.0; 10240].into_boxed_slice(),
        )
        .unwrap();
        assert_eq!(
            residual.validate_origin(&binding, GrRole::Attention(0)),
            Ok(())
        );
        for wrong in [GrRole::Ffn(0), GrRole::Attention(1), GrRole::Final] {
            assert_eq!(
                residual.validate_origin(&binding, wrong),
                Err(Error::IdentityMismatch)
            );
        }
        assert_eq!(
            residual.validate_origin(&other, GrRole::Attention(0)),
            Err(Error::IdentityMismatch)
        );
        for role in [GrRole::Attention(1), GrRole::Ffn(1), GrRole::Final] {
            assert!(matches!(
                InjectedResidual::from_candidates(
                    identity(),
                    binding.clone(),
                    role,
                    vec![0.0; 10240].into_boxed_slice()
                ),
                Err(Error::IdentityMismatch)
            ));
        }
        assert!(residual.streams().iter().all(|v| v.to_bits() == 0x80000000));
    }

    #[test]
    fn gr_candidate_norm_overflow_oracle_distinguishes_masked_finite_zero() {
        // Offline malformed-domain facts, not a per-request CPU norm/reference.
        let large = f32::from_bits(0x7f7f_ffff);
        let square = large.mul_add(large, 0.0);
        assert!(square.is_infinite());
        let masked_native = (1.0 / (square / 2560.0).sqrt()) * large;
        assert_eq!(masked_native.to_bits(), 0);
        assert_eq!(validate_streams(&vec![masked_native; 4 * 2560]), Ok(()));
        assert_eq!(
            validate_streams(&vec![f32::from_bits(0x7fc0_0000); 4 * 2560]),
            Err(Error::NonFinite)
        );
        assert!((1.0_f32 / 0.0_f32.sqrt()).is_infinite());
    }

    #[test]
    fn gr_candidate_postop_overflow_oracles_require_signal_not_masked_success() {
        // exp(100)>F32_MAX while sigmoid(-100) can hide that overflow as +0.
        let exponential = 100.0_f32.exp();
        assert!(exponential.is_infinite());
        assert_eq!((1.0_f32 / (1.0 + exponential)).to_bits(), 0);
        let product = f32::from_bits(0x7e96_7699); // 1e38, individually finite.
        assert!(product.is_finite());
        let sum = product + product + product + product;
        assert!(sum.is_infinite());
        for output in [f32::from_bits(0x7fc0_0000), sum, exponential] {
            assert_eq!(
                validate_streams(&vec![output; 4 * 2560]),
                Err(Error::NonFinite)
            );
        }
    }
}

#[cfg(test)]
#[path = "gr_residual_reuse_gpu.rs"]
mod gr_residual_reuse_gpu;

#[path = "gr_batch_chunk.rs"]
mod batch_chunk;
pub(in crate::qwen_forward) use batch_chunk::GrBatchRow;
pub(in crate::qwen_forward) use batch_chunk::GrMicroAttentionBlock as GrMicroBlock;
pub(in crate::qwen_forward) use batch_chunk::{
    GrMicroAttention, GrMicroAttentionBank, GrMicroAttentionBlock, GrMicroInput,
};

#[path = "gr_attention_chunk.rs"]
mod attention_chunk;
pub(in crate::qwen_forward) use attention_chunk::DetachedGrRead;

#[path = "gr_retained_handoff.rs"]
mod retained_handoff;

#[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
mod output_workspace_gpu {
    use super::*;
    use leleka_cuda_driver::Driver;

    fn fresh_read(
        context: &Context<'_>,
        residual: &DeviceBuffer<'_>,
        weights: &[DeviceBuffer<'_>; 4],
    ) -> Result<Vec<Vec<u8>>> {
        // Exact compiled289 per-read allocation boundary FIRST, same queued
        // kernels and fixed finite guard, never candidate-derived arithmetic.
        let mut owned = Vec::new();
        let operation: Result<Vec<Vec<u8>>> = (|| {
            for bytes in GR_OUTPUT_BYTES.into_iter().chain([16]) {
                owned.push(context.allocate(bytes).map_err(driver_error)?);
            }
            let [xn, down, activated, gates, products, mixed, injection] = owned.as_mut_slice()
            else {
                return Err(Error::InvalidDimension);
            };
            let mask = context
                .gr_read_chain_queued(
                    residual,
                    &weights[0],
                    &weights[1],
                    &weights[2],
                    1e-6,
                    xn,
                    down,
                    activated,
                    gates,
                    products,
                    mixed,
                )
                .map_err(driver_error)?;
            if mask != 0 {
                return Err(Error::NonFinite);
            }
            context
                .gr_inject_projection_bf16_f32(&weights[3], xn, injection)
                .map_err(driver_error)?;
            owned
                .iter()
                .map(|buffer| {
                    let mut bytes = vec![0; buffer.len()];
                    buffer.copy_to(&mut bytes).map_err(driver_error)?;
                    Ok(bytes)
                })
                .collect::<Result<Vec<_>>>()
        })();
        let mut cleanup = Ok(());
        for buffer in owned.into_iter().rev() {
            let result = buffer.release().map_err(driver_error);
            if cleanup.is_ok() {
                cleanup = result;
            }
        }
        let value = operation?;
        cleanup?;
        Ok(value)
    }

    fn fresh_inject(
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
            context
                .gr_inject_residual_f32(residual, block, coefficients, candidate)
                .map_err(driver_error)?;
            download_f32(candidate, 10240)
        })();
        let mut cleanup = Ok(());
        for buffer in owned.into_iter().rev() {
            let result = buffer.release().map_err(driver_error);
            if cleanup.is_ok() {
                cleanup = result;
            }
        }
        let value = operation?;
        cleanup?;
        Ok(value)
    }

    fn block(pattern: usize) -> Vec<f32> {
        (0..2560)
            .map(|i| {
                if pattern == 0 {
                    if i % 2 == 0 { -0.0 } else { 0.0 }
                } else {
                    ((i % (13 + pattern)) as f32 - 6.0) / 128.0
                }
            })
            .collect()
    }

    fn coefficients(expected: &[Vec<u8>]) -> Result<[f32; 4]> {
        let bytes = expected.get(6).ok_or(Error::InvalidDimension)?;
        if bytes.len() != 16 {
            return Err(Error::InvalidDimension);
        }
        Ok(std::array::from_fn(|i| {
            f32::from_le_bytes(
                bytes[i * 4..i * 4 + 4]
                    .try_into()
                    .expect("fixed four bytes"),
            )
        }))
    }

    fn streams(pattern: usize) -> Vec<f32> {
        (0..10240)
            .map(|i| {
                if pattern == 0 {
                    if i % 2 == 0 { -0.0 } else { 0.0 }
                } else {
                    ((i % (19 + pattern)) as f32 - 9.0) / 64.0
                }
            })
            .collect()
    }

    fn check_handoff<'ctx>(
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

    #[test]
    #[ignore = "Root-only changed persistent GR outputs, no model/old-suite replay"]
    fn original_first_fixed_outputs_repeat_overwrite_abort_and_cleanup() {
        assert_eq!(
            std::env::var("LELEKA_STRA169_RUN_GR_OUTPUT_WORKSPACE").as_deref(),
            Ok("yes")
        );
        let driver = Driver::load().expect("actual driver");
        let device = driver.device(0).expect("device");
        let context = device
            .create_context(160 * 1024 * 1024)
            .expect("bounded context");
        let foreign = device
            .create_context(160 * 1024 * 1024)
            .expect("foreign context");
        let binding = BindingIdentity::test_identity(); // CPU owner tag, NOT actual ModelBinding.
        let failed = Rc::new(Cell::new(false));
        let mut scratch = None;
        let mut matrices = Vec::new();
        let operation: Result<(usize, usize, usize)> = (|| {
            scratch = Some(RefCell::new(GrScratch::new_identity(
                binding.clone(),
                &context,
                failed.clone(),
            )?));
            matrices.push(upload_f32(&context, &vec![1.0; 10240])?);
            for (count, seed) in [(3276800, 0), (3276800, 1), (40960, 2)] {
                let values: Vec<u16> = (0..count)
                    .map(|i| if (i + seed) % 3 == 0 { 0x3b00 } else { 0xbb00 })
                    .collect();
                matrices.push(upload_bf16(&context, &values)?);
            }
            let cell = scratch.as_ref().ok_or(Error::CudaExecution)?;
            let charged = context.allocated_bytes();
            let mut differences = 0;
            let mut words = 0;
            let mut guards = 0;
            for pattern in [0, 1, 1, 2] {
                let mut lease = cell.try_borrow_mut().map_err(|_| Error::IdentityMismatch)?;
                lease.write(&binding, &context, &streams(pattern))?;
                let weights: &[DeviceBuffer<'_>; 4] = matrices
                    .as_slice()
                    .try_into()
                    .map_err(|_| Error::InvalidDimension)?;
                let expected = fresh_read(&context, lease.buffer(&context)?, weights)?;
                let block = block(pattern);
                let expected_injected = fresh_inject(
                    &context,
                    lease.buffer(&context)?,
                    &block,
                    &coefficients(&expected)?,
                )?;
                // Poison every retained byte BEFORE candidate, proving all
                // six fixed outputs overwrite rather than reuse old results.
                for buffer in lease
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
                lease
                    .read_inject
                    .as_ref()
                    .ok_or(Error::CudaExecution)?
                    .borrow_mut()
                    .copy_from(&f32::NAN.to_le_bytes().repeat(4))
                    .map_err(driver_error)?;
                for buffer in lease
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
                let actual = read_cached_cuda(
                    &context,
                    1e-6,
                    true,
                    &lease,
                    [
                        Some(&weights[0]),
                        Some(&weights[1]),
                        Some(&weights[2]),
                        Some(&weights[3]),
                    ],
                )?;
                let outputs = lease.outputs.as_ref().ok_or(Error::CudaExecution)?.borrow();
                for (buffer, expected) in outputs.iter().zip(&expected) {
                    let mut bytes = vec![0; buffer.len()];
                    buffer.copy_to(&mut bytes).map_err(driver_error)?;
                    differences += bytes
                        .chunks_exact(4)
                        .zip(expected.chunks_exact(4))
                        .filter(|(a, b)| a != b)
                        .count();
                    words += bytes.len() / 4;
                }
                let mixed: Vec<u8> = actual.mixed.iter().flat_map(|v| v.to_le_bytes()).collect();
                if mixed != expected[5] {
                    differences += 1;
                }
                let injected: Vec<u8> = actual
                    .inject
                    .ok_or(Error::InvalidDimension)?
                    .into_iter()
                    .flat_map(f32::to_le_bytes)
                    .collect();
                differences += injected
                    .chunks_exact(4)
                    .zip(expected[6].chunks_exact(4))
                    .filter(|(a, b)| a != b)
                    .count();
                words += 4;
                let injected = inject_cached_cuda(
                    &context,
                    &lease,
                    &block,
                    &actual.inject.ok_or(Error::InvalidDimension)?,
                )?;
                differences += injected
                    .iter()
                    .zip(expected_injected.iter())
                    .filter(|(a, b)| a.to_bits() != b.to_bits())
                    .count();
                words += injected.len();
                if cell.try_borrow_mut().is_ok() || context.allocated_bytes() != charged {
                    differences += 1;
                }
                guards += 1;
                drop(outputs);
                // No finish/publication: dropping the genuine lease is abort.
                drop(lease);
            }
            let mut lease = cell.borrow_mut();
            let before = context.allocated_bytes();
            for (owner, ctx) in [
                (&BindingIdentity::test_identity(), &context),
                (&binding, &foreign),
            ] {
                if lease.write(owner, ctx, &streams(1)) != Err(Error::IdentityMismatch) {
                    differences += 1;
                }
                guards += 1;
            }
            let weights: &[DeviceBuffer<'_>; 4] = matrices
                .as_slice()
                .try_into()
                .map_err(|_| Error::InvalidDimension)?;
            let held = lease
                .outputs
                .as_ref()
                .ok_or(Error::CudaExecution)?
                .borrow_mut();
            if read_cached_cuda(
                &context,
                1e-6,
                true,
                &lease,
                [
                    Some(&weights[0]),
                    Some(&weights[1]),
                    Some(&weights[2]),
                    Some(&weights[3]),
                ],
            )
            .err()
                != Some(Error::IdentityMismatch)
            {
                differences += 1;
            }
            guards += 1;
            drop(held);
            let mut gamma = vec![1.0f32; 10240];
            gamma[10239] = f32::NAN;
            matrices[0]
                .copy_from(
                    &gamma
                        .iter()
                        .flat_map(|v| v.to_le_bytes())
                        .collect::<Vec<_>>(),
                )
                .map_err(driver_error)?;
            let weights: &[DeviceBuffer<'_>; 4] = matrices
                .as_slice()
                .try_into()
                .map_err(|_| Error::InvalidDimension)?;
            if read_cached_cuda(
                &context,
                1e-6,
                true,
                &lease,
                [
                    Some(&weights[0]),
                    Some(&weights[1]),
                    Some(&weights[2]),
                    Some(&weights[3]),
                ],
            )
            .err()
                != Some(Error::NonFinite)
                || failed.get()
            {
                differences += 1;
            }
            guards += 1;
            matrices[0]
                .copy_from(&1.0f32.to_le_bytes().repeat(10240))
                .map_err(driver_error)?;
            let weights: &[DeviceBuffer<'_>; 4] = matrices
                .as_slice()
                .try_into()
                .map_err(|_| Error::InvalidDimension)?;
            lease.write(&binding, &context, &streams(3))?;
            let expected = fresh_read(&context, lease.buffer(&context)?, weights)?;
            let block = block(3);
            let expected_injected = fresh_inject(
                &context,
                lease.buffer(&context)?,
                &block,
                &coefficients(&expected)?,
            )?;
            let recovered = read_cached_cuda(
                &context,
                1e-6,
                true,
                &lease,
                [
                    Some(&weights[0]),
                    Some(&weights[1]),
                    Some(&weights[2]),
                    Some(&weights[3]),
                ],
            )?;
            let outputs = lease.outputs.as_ref().ok_or(Error::CudaExecution)?.borrow();
            for (buffer, expected) in outputs.iter().zip(&expected) {
                let mut bytes = vec![0; buffer.len()];
                buffer.copy_to(&mut bytes).map_err(driver_error)?;
                differences += bytes
                    .chunks_exact(4)
                    .zip(expected.chunks_exact(4))
                    .filter(|(a, b)| a != b)
                    .count();
                words += bytes.len() / 4;
            }
            let injection: Vec<u8> = recovered
                .inject
                .ok_or(Error::InvalidDimension)?
                .into_iter()
                .flat_map(f32::to_le_bytes)
                .collect();
            differences += injection
                .chunks_exact(4)
                .zip(expected[6].chunks_exact(4))
                .filter(|(a, b)| a != b)
                .count();
            words += 4;
            drop(outputs);
            let actual_injected = inject_cached_cuda(
                &context,
                &lease,
                &block,
                &recovered.inject.ok_or(Error::InvalidDimension)?,
            )?;
            differences += actual_injected
                .iter()
                .zip(expected_injected.iter())
                .filter(|(a, b)| a.to_bits() != b.to_bits())
                .count();
            words += actual_injected.len();
            if context.allocated_bytes() != before {
                differences += 1;
            }
            guards += 1;
            let held = lease
                .read_inject
                .as_ref()
                .ok_or(Error::CudaExecution)?
                .borrow_mut();
            if read_cached_cuda(
                &context,
                1e-6,
                true,
                &lease,
                [
                    Some(&weights[0]),
                    Some(&weights[1]),
                    Some(&weights[2]),
                    Some(&weights[3]),
                ],
            )
            .err()
                != Some(Error::IdentityMismatch)
            {
                differences += 1;
            }
            guards += 1;
            drop(held);
            let held = lease
                .injection
                .as_ref()
                .ok_or(Error::CudaExecution)?
                .borrow_mut();
            if inject_cached_cuda(&context, &lease, &block, &coefficients(&expected)?).err()
                != Some(Error::IdentityMismatch)
            {
                differences += 1;
            }
            guards += 1;
            drop(held);
            let before_refusal = download_f32(
                &lease
                    .injection
                    .as_ref()
                    .ok_or(Error::CudaExecution)?
                    .borrow()[2],
                10240,
            )?;
            if inject_cached_cuda(&context, &lease, &block[..2559], &coefficients(&expected)?).err()
                != Some(Error::InvalidDimension)
            {
                differences += 1;
            }
            guards += 1;
            let mut invalid = block.clone();
            invalid[2559] = f32::NAN;
            if inject_cached_cuda(&context, &lease, &invalid, &coefficients(&expected)?).err()
                != Some(Error::NonFinite)
                || failed.get()
            {
                differences += 1;
            }
            guards += 1;
            let after_refusal = download_f32(
                &lease
                    .injection
                    .as_ref()
                    .ok_or(Error::CudaExecution)?
                    .borrow()[2],
                10240,
            )?;
            differences += before_refusal
                .iter()
                .zip(after_refusal.iter())
                .filter(|(a, b)| a.to_bits() != b.to_bits())
                .count();
            for pattern in [0, 1, 1, 2] {
                let (checked, different) =
                    check_handoff(&mut lease, &context, &binding, weights, pattern)?;
                words += checked;
                differences += different;
                if context.allocated_bytes() != before || cell.try_borrow_mut().is_ok() {
                    differences += 1;
                }
                guards += 1;
            }
            let sentinel = download_f32(lease.buffer(&context)?, 10240)?;
            let input = streams(1);
            let block = self::block(1);
            let coefficients = [0.5, -0.25, 0.0, 1.0];
            for (ctx, current, expected) in [
                (&foreign, &block[..], Error::IdentityMismatch),
                (&context, &block[..2559], Error::InvalidDimension),
            ] {
                if retained_handoff::inject_replace_residual(
                    &mut lease,
                    ctx,
                    &input,
                    current,
                    &coefficients,
                )
                .err()
                    != Some(expected)
                {
                    differences += 1;
                }
                guards += 1;
            }
            let mut invalid = block.clone();
            invalid[2559] = f32::NAN;
            if retained_handoff::inject_replace_residual(
                &mut lease,
                &context,
                &input,
                &invalid,
                &coefficients,
            )
            .err()
                != Some(Error::NonFinite)
            {
                differences += 1;
            }
            guards += 1;
            let after = download_f32(lease.buffer(&context)?, 10240)?;
            differences += sentinel
                .iter()
                .zip(&after)
                .filter(|(a, b)| a.to_bits() != b.to_bits())
                .count();
            words += 10240;
            // Valid finite inputs producing a genuinely nonfinite output must
            // refuse BEFORE the residual swap; the current input remains.
            let overflow = vec![f32::MAX; 2560];
            if retained_handoff::inject_replace_residual(
                &mut lease, &context, &input, &overflow, &[20.0; 4],
            )
            .err()
                != Some(Error::NonFinite)
                || failed.get()
            {
                differences += 1;
            }
            let after = download_f32(lease.buffer(&context)?, 10240)?;
            differences += input
                .iter()
                .zip(&after)
                .filter(|(a, b)| a.to_bits() != b.to_bits())
                .count();
            words += 10240;
            guards += 1;
            // Abort exposes no readiness capability. Next actual call fully
            // overwrites the failed candidate and all FFN read outputs.
            drop(lease);
            let mut lease = cell.try_borrow_mut().map_err(|_| Error::IdentityMismatch)?;
            let (checked, different) = check_handoff(&mut lease, &context, &binding, weights, 3)?;
            words += checked;
            differences += different;
            if context.allocated_bytes() != before || failed.get() {
                differences += 1;
            }
            guards += 1;
            drop(lease);
            Ok((words, differences, guards))
        })();
        let mut cleanup = Ok(());
        for buffer in matrices.into_iter().rev() {
            let result = buffer.release().map_err(driver_error);
            if cleanup.is_ok() {
                cleanup = result;
            }
        }
        if let Some(scratch) = scratch.take() {
            let result = scratch.into_inner().close();
            if cleanup.is_ok() {
                cleanup = result;
            }
        }
        drop(scratch);
        let allocated = context.allocated_bytes();
        let foreign_allocated = foreign.allocated_bytes();
        let closed = context.close().map_err(driver_error);
        let foreign_closed = foreign.close().map_err(driver_error);
        let (words, differences, guards) = operation.expect("completed changed boundary");
        cleanup.expect("attempted all resource cleanup");
        closed.expect("context closed");
        foreign_closed.expect("foreign context closed");
        assert_eq!(allocated, 0);
        assert_eq!(foreign_allocated, 0);
        assert_eq!(words, 564520);
        assert_eq!(differences, 0);
        assert_eq!(guards, 22);
        eprintln!(
            "GR_OUTPUT_WORKSPACE PASS exact_words={words} guards={guards} allocated0=true original_first=true full_overwrite=true"
        );
    }
}

mod diagnose_fn;
#[allow(unused_imports)]
use diagnose_fn::diagnose;
#[allow(unused_imports)]
use diagnose_fn::diagnose_extrema;
mod impl_residualready;
mod impl_grstage;
mod read_cuda_fn;
#[allow(unused_imports)]
use read_cuda_fn::read_cuda;
mod read_cached_cuda_fn;
#[allow(unused_imports)]
use read_cached_cuda_fn::read_cached_cuda;
#[allow(unused_imports)]
use read_cached_cuda_fn::inject_cached_cuda;
#[allow(unused_imports)]
use read_cached_cuda_fn::copy_cached_f32;
#[allow(unused_imports)]
use read_cached_cuda_fn::upload_cached_f32;
#[allow(unused_imports)]
use read_cached_cuda_fn::release_all;
#[allow(unused_imports)]
use read_cached_cuda_fn::admit_budget;
#[allow(unused_imports)]
use read_cached_cuda_fn::upload_f32;
#[allow(unused_imports)]
use read_cached_cuda_fn::upload_bf16;
mod download_f32_fn;
#[allow(unused_imports)]
use download_f32_fn::download_f32;
#[allow(unused_imports)]
use download_f32_fn::driver_error;
#[allow(unused_imports)]
use download_f32_fn::binding_error;
#[allow(unused_imports)]
use download_f32_fn::validate_values;
#[allow(unused_imports)]
use download_f32_fn::validate_layer;
#[allow(unused_imports)]
use download_f32_fn::validate_streams;
