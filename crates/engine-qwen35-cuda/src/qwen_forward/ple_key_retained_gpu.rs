//! Whole Value and retained PLE versus the unchanged forty-tile baseline.
#![cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
use super::super::{ple_upload, ple_upload_f32};
use super::{
    Bf16ProjectionShape, Cell, Context, DeviceBuffer, Error, Finite, PLE_HC, PLE_HISTORY, PleCandidate, PleRows, Rc,
    Result, Role, Transport, at, compose, ple_download, ple_driver_error, role,
};
#[cfg(test)]
use super::{Observations, compose_observed};
use leleka_cuda_driver::{Driver, PleClosedWeights};
struct Matrices<'ctx> {
    key: DeviceBuffer<'ctx>,
    value: DeviceBuffer<'ctx>,
    aux: [DeviceBuffer<'ctx>; 4],
}

type Inputs = (Vec<f32>, Vec<f32>, Vec<f32>);

/// A composition over the given weights and inputs, with a fresh failure flag.
fn refused(
    ctx: &Context<'_>,
    (key, value, aux): (&DeviceBuffer<'_>, &DeviceBuffer<'_>, [&DeviceBuffer<'_>; 4]),
    (embedding, streams, history): (&[f32], &[f32], &[f32]),
) -> Result<PleCandidate> {
    let rows = PleRows { embedding, streams, history };
    compose(ctx, PleClosedWeights { key, value, aux }, rows, Rc::new(Cell::new(false)))
}

#[test]
#[ignore = "root schedules one new retained PLE Key component proof"]
fn retained_key_and_whole_value_match_original_40_tiles_and_fence_abort() {
    let driver = Driver::load().unwrap();
    let device = driver.device(0).unwrap();
    let ctx = device.create_context(256 * 1024 * 1024).unwrap();
    let mut matrices = Matrices::new(&ctx);
    let charged = ctx.allocated_bytes();
    assert_eq!(charged, 65_740_800);
    for zero in [false, true] {
        prove_trace(&ctx, &matrices, charged, zero);
    }
    let inputs: Inputs = (vec![0.125; 2560], vec![0.125; 10240], vec![0.125; 92160]);
    prove_shape_refusals(&ctx, &matrices, charged, &inputs);
    prove_wrong_weights(&ctx, &matrices, charged, &inputs);
    prove_foreign_context(&ctx, &device, &matrices, charged, &inputs);
    prove_nan_value(&ctx, &mut matrices, charged, &inputs);
    prove_nan_conv(&ctx, &mut matrices, charged, &inputs);
    prove_transport(&ctx, &device, &matrices, charged, &inputs.0);
    matrices.unchanged();
    matrices.close();
    assert_eq!(ctx.allocated_bytes(), 0);
    ctx.close().unwrap();
    println!("PLE_KEY_RETAINED total_exact_words=537608 guards=20 aborts=2 cleanup=0 sticky_policy_only=true");
}

/// The observed composition is word for word the forty-tile original, and leaves its inputs and the charge alone.
fn prove_trace(ctx: &Context<'_>, matrices: &Matrices<'_>, charged: usize, zero: bool) {
    let embedding = source(2560, 17, 8., 64., zero);
    let streams = source(10240, 19, 9., 64., zero);
    let history = source(92160, 23, 11., 128., zero);
    let snapshot: Vec<_> = embedding.iter().chain(&streams).chain(&history).map(|x| x.to_bits()).collect();
    let expected = original(ctx, matrices, &embedding, &streams, &history);
    assert_eq!(ctx.allocated_bytes(), charged);
    let failed = Rc::new(Cell::new(false));
    let weights = PleClosedWeights { key: &matrices.key, value: &matrices.value, aux: matrices.aux() };
    let rows = PleRows { embedding: &embedding, streams: &streams, history: &history };
    let observed = compose_observed(ctx, weights, rows, failed.clone()).unwrap();
    check_trace(observed, &expected);
    assert_eq!(embedding.iter().chain(&streams).chain(&history).map(|x| x.to_bits()).collect::<Vec<_>>(), snapshot);
    assert!(!failed.get());
    assert_eq!(ctx.allocated_bytes(), charged);
    println!("PLE_KEY_RETAINED zero={zero} trace_words=166404 returned_words=102400 exact=true");
}

fn check_trace((actual, trace): (PleCandidate, Vec<(Role, Box<[f32]>)>), expected: &[(Role, Box<[f32]>)]) {
    assert_eq!(trace.len(), 10);
    assert_eq!(trace.iter().map(|(_, v)| v.len()).sum::<usize>(), 166404);
    for ((role, values), (wanted_role, wanted)) in trace.iter().zip(expected) {
        assert_eq!(role, wanted_role);
        exact(values, wanted);
    }
    exact(&actual.streams, &expected[9].1);
    exact(&actual.history, &expected[8].1);
}

/// Short inputs and non-finite history words are refused without touching the charge.
fn prove_shape_refusals(ctx: &Context<'_>, matrices: &Matrices<'_>, charged: usize, inputs: &Inputs) {
    let (embedding, streams, history) = inputs;
    let weights = (&matrices.key, &matrices.value, matrices.aux());
    for short in 0..3 {
        assert!(matches!(
            refused(
                ctx,
                weights,
                (
                    if short == 0 { &embedding[..2559] } else { embedding },
                    if short == 1 { &streams[..10239] } else { streams },
                    if short == 2 { &history[..92159] } else { history },
                ),
            ),
            Err(Error::InvalidDimension)
        ));
        assert_eq!(ctx.allocated_bytes(), charged);
    }
    for raw in [0x7fc00001, 0x7f800000, 0xff800000] {
        let mut malformed = history.clone();
        malformed[92159] = f32::from_bits(raw);
        assert!(matches!(refused(ctx, weights, (embedding, streams, &malformed)), Err(Error::NonFinite)));
        assert_eq!(ctx.allocated_bytes(), charged);
    }
}

/// Weights of the wrong size are refused.
fn prove_wrong_weights(ctx: &Context<'_>, matrices: &Matrices<'_>, charged: usize, inputs: &Inputs) {
    let all = (inputs.0.as_slice(), inputs.1.as_slice(), inputs.2.as_slice());
    let short_value = ctx.allocate(13_107_198).unwrap();
    let weights = (&matrices.key, &short_value, matrices.aux());
    assert!(matches!(refused(ctx, weights, all), Err(Error::InvalidDimension)));
    short_value.release().unwrap();
    let wrong = ctx.allocate(4).unwrap();
    let aux = matrices.aux();
    assert!(matches!(refused(ctx, (&matrices.key, &wrong, aux), all), Err(Error::InvalidDimension)));
    assert!(matches!(refused(ctx, (&wrong, &matrices.value, aux), all), Err(Error::InvalidDimension)));
    let wrong_aux = [&wrong, aux[1], aux[2], aux[3]];
    assert!(matches!(refused(ctx, (&matrices.key, &matrices.value, wrong_aux), all), Err(Error::InvalidDimension)));
    wrong.release().unwrap();
    assert_eq!(ctx.allocated_bytes(), charged);
}

/// A norm from another context is an identity mismatch.
fn prove_foreign_context(
    ctx: &Context<'_>,
    device: &leleka_cuda_driver::Device<'_>,
    matrices: &Matrices<'_>,
    charged: usize,
    inputs: &Inputs,
) {
    let all = (inputs.0.as_slice(), inputs.1.as_slice(), inputs.2.as_slice());
    let foreign = device.create_context(256 * 1024 * 1024).unwrap();
    let foreign_norm = ple_upload_f32(&foreign, &[1.; 10240]).unwrap();
    let aux = matrices.aux();
    let weights = (&matrices.key, &matrices.value, [&foreign_norm, aux[1], aux[2], aux[3]]);
    assert!(matches!(refused(ctx, weights, all), Err(Error::IdentityMismatch)));
    assert_eq!(ctx.allocated_bytes(), charged);
    foreign_norm.release().unwrap();
    assert_eq!(foreign.allocated_bytes(), 0);
    foreign.close().unwrap();
}

/// Last row of the actual whole Value matrix: raw kernel may return NaN,
/// but its complete finite readback must prevent all downstream publication.
fn prove_nan_value(ctx: &Context<'_>, matrices: &mut Matrices<'_>, charged: usize, inputs: &Inputs) {
    let all = (inputs.0.as_slice(), inputs.1.as_slice(), inputs.2.as_slice());
    let mut value_raw = value_bytes();
    let tail = value_raw.len() - 2;
    let saved_value: [u8; 2] = value_raw[tail..].try_into().unwrap();
    value_raw[tail..].copy_from_slice(&0x7fc1u16.to_le_bytes());
    matrices.value.copy_from(&value_raw).unwrap();
    assert!(matches!(refused(ctx, (&matrices.key, &matrices.value, matrices.aux()), all), Err(Error::NonFinite)));
    assert_eq!(ctx.allocated_bytes(), charged);
    value_raw[tail..].copy_from_slice(&saved_value);
    matrices.value.copy_from(&value_raw).unwrap();
}

/// Late real Conv weights produce NaN after Key/Value/norm/gate have passed.
fn prove_nan_conv(ctx: &Context<'_>, matrices: &mut Matrices<'_>, charged: usize, inputs: &Inputs) {
    let all = (inputs.0.as_slice(), inputs.1.as_slice(), inputs.2.as_slice());
    let mut conv_bytes = bf16(4, 10240, 4);
    let last = conv_bytes.len() - 2;
    let saved: [u8; 2] = conv_bytes[last..].try_into().unwrap();
    conv_bytes[last..].copy_from_slice(&0x7fc1u16.to_le_bytes());
    matrices.aux[3].copy_from(&conv_bytes).unwrap();
    assert!(matches!(refused(ctx, (&matrices.key, &matrices.value, matrices.aux()), all), Err(Error::NonFinite)));
    assert_eq!(ctx.allocated_bytes(), charged);
    conv_bytes[last..].copy_from_slice(&saved);
    matrices.aux[3].copy_from(&conv_bytes).unwrap();
}

/// The transport refuses foreign, wrong-role, wrong-size and released buffers, cleans up and keeps its sticky policy.
fn prove_transport(
    ctx: &Context<'_>,
    device: &leleka_cuda_driver::Device<'_>,
    matrices: &Matrices<'_>,
    charged: usize,
    embedding: &[f32],
) {
    let mut first = Transport::new(ctx, Rc::new(Cell::new(false))).unwrap();
    let finite = owned_key(&mut first, matrices);
    assert_eq!(first.validate(&finite, Role::KeyNorm), Err(Error::IdentityMismatch));
    let second = Transport::new(ctx, Rc::new(Cell::new(false))).unwrap();
    assert_eq!(second.validate(&finite, Role::Key), Err(Error::IdentityMismatch));
    second.finish(Ok(())).unwrap();
    let bad = first.allocate(4).unwrap();
    assert!(matches!(first.certify(bad, Role::Key), Err(Error::InvalidDimension)));
    assert!(matches!(first.certify(usize::MAX, Role::Value), Err(Error::IdentityMismatch)));
    first.release(finite.index).unwrap();
    assert_eq!(first.validate(&finite, Role::Key), Err(Error::IdentityMismatch));
    assert_eq!(first.finish::<()>(Err(Error::NonFinite)), Err(Error::NonFinite));
    assert_eq!(ctx.allocated_bytes(), charged);
    {
        let mut t = Transport::new(ctx, Rc::new(Cell::new(false))).unwrap();
        t.upload(embedding).unwrap();
    }
    assert_eq!(ctx.allocated_bytes(), charged);
    prove_sticky_policy(ctx, device);
}

/// A sticky failure flag refuses a new transport, and a context below the peak refuses it too.
fn prove_sticky_policy(ctx: &Context<'_>, device: &leleka_cuda_driver::Device<'_>) {
    let sticky = Rc::new(Cell::new(true));
    assert!(matches!(Transport::new(ctx, sticky.clone()), Err(Error::CudaExecution)));
    assert!(sticky.get());
    let tiny = device.create_context(super::super::PLE_DEVICE_PEAK - 1).unwrap();
    assert!(matches!(Transport::new(&tiny, Rc::new(Cell::new(false))), Err(Error::InputAllocation)));
    assert_eq!(tiny.allocated_bytes(), 0);
    tiny.close().unwrap();
}

#[path = "ple_key_retained_gpu/bf16.rs"]
mod bf16;
#[allow(unused_imports)]
use bf16::bf16;
#[allow(unused_imports)]
use bf16::exact;
#[allow(unused_imports)]
use bf16::original;
#[allow(unused_imports)]
use bf16::owned_key;
#[allow(unused_imports)]
use bf16::run;
#[allow(unused_imports)]
use bf16::source;
#[allow(unused_imports)]
use bf16::value_bytes;
