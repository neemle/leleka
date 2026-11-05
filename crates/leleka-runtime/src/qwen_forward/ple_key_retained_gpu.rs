//! Whole Value and retained PLE versus the unchanged forty-tile baseline.
#![cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
use super::super::{ple_upload, ple_upload_f32};
use super::*;
use leleka_cuda_driver::Driver;
struct Matrices<'ctx> {
    key: DeviceBuffer<'ctx>,
    value: DeviceBuffer<'ctx>,
    aux: [DeviceBuffer<'ctx>; 4],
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
        let embedding = source(2560, 17, 8., 64., zero);
        let streams = source(10240, 19, 9., 64., zero);
        let history = source(92160, 23, 11., 128., zero);
        let snapshot: Vec<_> = embedding
            .iter()
            .chain(&streams)
            .chain(&history)
            .map(|x| x.to_bits())
            .collect();
        let expected = original(&ctx, &matrices, &embedding, &streams, &history);
        assert_eq!(ctx.allocated_bytes(), charged);
        let failed = Rc::new(Cell::new(false));
        let (actual, trace) = compose_observed(
            &ctx,
            &matrices.key,
            &matrices.value,
            matrices.aux(),
            &embedding,
            &streams,
            &history,
            failed.clone(),
        )
        .unwrap();
        assert_eq!(trace.len(), 10);
        assert_eq!(trace.iter().map(|(_, v)| v.len()).sum::<usize>(), 166404);
        for ((role, values), (wanted_role, wanted)) in trace.iter().zip(&expected) {
            assert_eq!(role, wanted_role);
            exact(values, wanted);
        }
        exact(&actual.streams, &expected[9].1);
        exact(&actual.history, &expected[8].1);
        assert_eq!(
            embedding
                .iter()
                .chain(&streams)
                .chain(&history)
                .map(|x| x.to_bits())
                .collect::<Vec<_>>(),
            snapshot
        );
        assert!(!failed.get());
        assert_eq!(ctx.allocated_bytes(), charged);
        println!(
            "PLE_KEY_RETAINED zero={zero} trace_words=166404 returned_words=102400 exact=true"
        );
    }
    let embedding = vec![0.125; 2560];
    let streams = vec![0.125; 10240];
    let history = vec![0.125; 92160];
    for short in 0..3 {
        assert!(matches!(
            compose(
                &ctx,
                &matrices.key,
                &matrices.value,
                matrices.aux(),
                if short == 0 {
                    &embedding[..2559]
                } else {
                    &embedding
                },
                if short == 1 {
                    &streams[..10239]
                } else {
                    &streams
                },
                if short == 2 {
                    &history[..92159]
                } else {
                    &history
                },
                Rc::new(Cell::new(false))
            ),
            Err(Error::InvalidDimension)
        ));
        assert_eq!(ctx.allocated_bytes(), charged);
    }
    for raw in [0x7fc00001, 0x7f800000, 0xff800000] {
        let mut malformed = history.clone();
        malformed[92159] = f32::from_bits(raw);
        assert!(matches!(
            compose(
                &ctx,
                &matrices.key,
                &matrices.value,
                matrices.aux(),
                &embedding,
                &streams,
                &malformed,
                Rc::new(Cell::new(false))
            ),
            Err(Error::NonFinite)
        ));
        assert_eq!(ctx.allocated_bytes(), charged);
    }
    let short_value = ctx.allocate(13_107_198).unwrap();
    assert!(matches!(
        compose(
            &ctx,
            &matrices.key,
            &short_value,
            matrices.aux(),
            &embedding,
            &streams,
            &history,
            Rc::new(Cell::new(false))
        ),
        Err(Error::InvalidDimension)
    ));
    short_value.release().unwrap();
    let wrong = ctx.allocate(4).unwrap();
    assert!(matches!(
        compose(
            &ctx,
            &matrices.key,
            &wrong,
            matrices.aux(),
            &embedding,
            &streams,
            &history,
            Rc::new(Cell::new(false))
        ),
        Err(Error::InvalidDimension)
    ));
    assert!(matches!(
        compose(
            &ctx,
            &wrong,
            &matrices.value,
            matrices.aux(),
            &embedding,
            &streams,
            &history,
            Rc::new(Cell::new(false))
        ),
        Err(Error::InvalidDimension)
    ));
    let aux = matrices.aux();
    assert!(matches!(
        compose(
            &ctx,
            &matrices.key,
            &matrices.value,
            [&wrong, aux[1], aux[2], aux[3]],
            &embedding,
            &streams,
            &history,
            Rc::new(Cell::new(false))
        ),
        Err(Error::InvalidDimension)
    ));
    wrong.release().unwrap();
    assert_eq!(ctx.allocated_bytes(), charged);
    let foreign = device.create_context(256 * 1024 * 1024).unwrap();
    let foreign_norm = ple_upload_f32(&foreign, &[1.; 10240]).unwrap();
    let aux = matrices.aux();
    assert!(matches!(
        compose(
            &ctx,
            &matrices.key,
            &matrices.value,
            [&foreign_norm, aux[1], aux[2], aux[3]],
            &embedding,
            &streams,
            &history,
            Rc::new(Cell::new(false))
        ),
        Err(Error::IdentityMismatch)
    ));
    assert_eq!(ctx.allocated_bytes(), charged);
    foreign_norm.release().unwrap();
    assert_eq!(foreign.allocated_bytes(), 0);
    foreign.close().unwrap();
    // Last row of the actual whole Value matrix: raw kernel may return NaN,
    // but its complete finite readback must prevent all downstream publication.
    let mut value_raw = value_bytes();
    let tail = value_raw.len() - 2;
    let saved_value: [u8; 2] = value_raw[tail..].try_into().unwrap();
    value_raw[tail..].copy_from_slice(&0x7fc1u16.to_le_bytes());
    matrices.value.copy_from(&value_raw).unwrap();
    assert!(matches!(
        compose(
            &ctx,
            &matrices.key,
            &matrices.value,
            matrices.aux(),
            &embedding,
            &streams,
            &history,
            Rc::new(Cell::new(false))
        ),
        Err(Error::NonFinite)
    ));
    assert_eq!(ctx.allocated_bytes(), charged);
    value_raw[tail..].copy_from_slice(&saved_value);
    matrices.value.copy_from(&value_raw).unwrap();
    // Late real Conv weights produce NaN after Key/Value/norm/gate have passed.
    let mut conv_bytes = bf16(4, 10240, 4);
    let last = conv_bytes.len() - 2;
    let saved: [u8; 2] = conv_bytes[last..].try_into().unwrap();
    conv_bytes[last..].copy_from_slice(&0x7fc1u16.to_le_bytes());
    matrices.aux[3].copy_from(&conv_bytes).unwrap();
    assert!(matches!(
        compose(
            &ctx,
            &matrices.key,
            &matrices.value,
            matrices.aux(),
            &embedding,
            &streams,
            &history,
            Rc::new(Cell::new(false))
        ),
        Err(Error::NonFinite)
    ));
    assert_eq!(ctx.allocated_bytes(), charged);
    conv_bytes[last..].copy_from_slice(&saved);
    matrices.aux[3].copy_from(&conv_bytes).unwrap();
    let mut first = Transport::new(&ctx, Rc::new(Cell::new(false))).unwrap();
    let finite = owned_key(&mut first, &matrices);
    assert_eq!(
        first.validate(&finite, Role::KeyNorm),
        Err(Error::IdentityMismatch)
    );
    let second = Transport::new(&ctx, Rc::new(Cell::new(false))).unwrap();
    assert_eq!(
        second.validate(&finite, Role::Key),
        Err(Error::IdentityMismatch)
    );
    second.finish(Ok(())).unwrap();
    let bad = first.allocate(4).unwrap();
    assert!(matches!(
        first.certify(bad, Role::Key),
        Err(Error::InvalidDimension)
    ));
    assert!(matches!(
        first.certify(usize::MAX, Role::Value),
        Err(Error::IdentityMismatch)
    ));
    first.release(finite.index).unwrap();
    assert_eq!(
        first.validate(&finite, Role::Key),
        Err(Error::IdentityMismatch)
    );
    assert_eq!(
        first.finish::<()>(Err(Error::NonFinite)),
        Err(Error::NonFinite)
    );
    assert_eq!(ctx.allocated_bytes(), charged);
    {
        let mut t = Transport::new(&ctx, Rc::new(Cell::new(false))).unwrap();
        t.upload(&embedding).unwrap();
    }
    assert_eq!(ctx.allocated_bytes(), charged);
    let sticky = Rc::new(Cell::new(true));
    assert!(matches!(
        Transport::new(&ctx, sticky.clone()),
        Err(Error::CudaExecution)
    ));
    assert!(sticky.get());
    let tiny = device
        .create_context(super::super::PLE_DEVICE_PEAK - 1)
        .unwrap();
    assert!(matches!(
        Transport::new(&tiny, Rc::new(Cell::new(false))),
        Err(Error::InputAllocation)
    ));
    assert_eq!(tiny.allocated_bytes(), 0);
    tiny.close().unwrap();
    matrices.unchanged();
    matrices.close();
    assert_eq!(ctx.allocated_bytes(), 0);
    ctx.close().unwrap();
    println!(
        "PLE_KEY_RETAINED total_exact_words=537608 guards=20 aborts=2 cleanup=0 sticky_policy_only=true"
    );
}

#[path = "ple_key_retained_gpu/bf16_fn.rs"]
mod bf16_fn;
#[allow(unused_imports)]
use bf16_fn::bf16;
#[allow(unused_imports)]
use bf16_fn::source;
#[allow(unused_imports)]
use bf16_fn::exact;
#[allow(unused_imports)]
use bf16_fn::value_bytes;
#[allow(unused_imports)]
use bf16_fn::run;
#[allow(unused_imports)]
use bf16_fn::original;
#[allow(unused_imports)]
use bf16_fn::owned_key;
