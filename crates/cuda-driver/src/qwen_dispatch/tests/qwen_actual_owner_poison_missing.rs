//! Tests of tests by topic (moved out of the test file by STRA-338): qwen_actual_owner_poison_missing_budget_refusal_and_retained_charge, mtp_new_exact_dense_and_input_ranges_fail_closed, mtp_new_public_dense_preflight_preserves_owners_on_refusal, mtp_new_pair_second_lookup_and_restore_failures_publish_nothing.

#[allow(unused_imports)]
use super::*;

#[cfg(not(all(
    feature = "cuda-driver",
    any(target_os = "linux", target_os = "windows"),
    target_pointer_width = "64"
)))]
#[test]
fn qwen_actual_owner_poison_missing_budget_refusal_and_retained_charge() {
    use crate::{Driver, FixedPairKernels, ProjectionKernels};
    use std::marker::PhantomData;
    let driver = Driver {
        api: Rc::new(ffi::Api),
        version: 0,
    };
    let make_context = || Context {
        driver: &driver,
        handle: Some(ffi::ContextHandle::synthetic(1)),
        ordinal: 0,
        budget: 100_000_000,
        allocated: Cell::new(99),
        poisoned: Cell::new(false),
        vector_add_kernel: Cell::new(None),
        matvec_kernel: Cell::new(None),
        q5_k_kernel: Cell::<Option<FixedPairKernels>>::new(None),
        q6_k_kernel: Cell::new(None),
        common_quantizer: Cell::new(None),
        projection_kernels: std::array::from_fn(|_| {
            Cell::<Option<ProjectionKernels>>::new(None)
        }),
        qwen_kernels: Cache::new(),
    };
    let context = make_context();
    let other = make_context();
    for op in OPERATIONS {
        let layout = op.layout();
        let asset = qwen_ffi::mock_asset(op);
        let make_buffer = |i: usize| DeviceBuffer {
            context: &context,
            handle: Some(ffi::BufferHandle::synthetic(0x10000000 * (i + 1) as u64)),
            bytes: layout.bytes[i],
            _thread: PhantomData,
            borrowed: false,
        };
        let mut storage: Vec<_> = (0..layout.count).map(make_buffer).collect();
        let call = |buffers: &[&DeviceBuffer<'_>], qualified: bool, epsilon: f32| {
            admission(
                &context,
                buffers,
                Admission {
                    operation: op,
                    layout: Ok(layout),
                    asset: if qualified { Some(&asset) } else { None },
                    epsilon,
                    in_place: false,
                },
            )
        };
        let refs: Vec<_> = storage.iter().collect();
        assert!(call(&refs, true, 1e-6).is_ok());
        assert!(matches!(
            call(&refs, false, 1e-6),
            Err(Error::UnsupportedQwenOperation)
        ));
        context.poisoned.set(true);
        assert!(matches!(
            call(&refs, true, 1e-6),
            Err(Error::ContextPoisoned)
        ));
        context.poisoned.set(false);
        let foreign = DeviceBuffer {
            context: &other,
            handle: Some(ffi::BufferHandle::synthetic(0x6000000)),
            bytes: layout.bytes[0],
            _thread: PhantomData,
            borrowed: false,
        };
        let mut foreign_refs = refs.clone();
        foreign_refs[0] = &foreign;
        assert!(matches!(
            call(&foreign_refs, true, 1e-6),
            Err(Error::ContextMismatch)
        ));
        context.allocated.set(context.budget + 1);
        assert!(matches!(
            call(&refs, true, 1e-6),
            Err(Error::BudgetExceeded)
        ));
        context.allocated.set(99);
        if op == Operation::Norm {
            for eps in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, -1.0] {
                assert!(matches!(
                    call(&refs, true, eps),
                    Err(Error::InvalidQwenShape)
                ));
            }
            for eps in [0.0, -0.0, 1e-6] {
                assert!(call(&refs, true, eps).is_ok());
            }
        }
        assert_eq!(ready(&context.qwen_kernels), 0);
        assert_eq!(context.allocated.get(), 99);
        drop(foreign_refs);
        drop(refs);
        storage[0].handle = None;
        assert!(matches!(
            call(&storage.iter().collect::<Vec<_>>(), true, 1e-6),
            Err(Error::ContextPoisoned)
        ));
        context.poisoned.set(true);
        other.poisoned.set(true);
        let last = storage.pop().unwrap();
        assert_eq!(last.release(), Err(Error::ContextPoisoned));
        assert_eq!(context.allocated.get(), 99);
        drop(storage);
        drop(foreign);
        context.poisoned.set(false);
        other.poisoned.set(false);
    }
}
#[test]
fn mtp_new_exact_dense_and_input_ranges_fail_closed() {
    for operation in [
        Operation::MtpEmbeddingNorm,
        Operation::MtpHiddenNorm,
        Operation::MtpBroadcast,
        Operation::MtpDenseChunk,
        Operation::MtpDenseMerge,
    ] {
        let layout = if matches!(
            operation,
            Operation::MtpDenseChunk | Operation::MtpDenseMerge
        ) {
            qwen_ffi::mtp_dense_layout(operation, 262143).unwrap()
        } else {
            operation.layout()
        };
        let handles =
            std::array::from_fn(|i| ffi::BufferHandle::synthetic(0x10000000 * (i as u64 + 1)));
        assert_eq!(
            ranges_layout(operation, layout, handles, layout.bytes, false),
            Ok(())
        );
        for i in 0..layout.count {
            let mut short = layout.bytes;
            short[i] -= 1;
            assert_eq!(
                ranges_layout(operation, layout, handles, short, false),
                Err(Error::InvalidQwenShape)
            );
            let mut wrong = handles;
            wrong[i] = ffi::BufferHandle::synthetic(handles[i].qwen_address() + 1);
            assert_eq!(
                ranges_layout(operation, layout, wrong, layout.bytes, false),
                Err(Error::InvalidQwenShape)
            );
        }
        let first_output = layout.outputs.trailing_zeros() as usize;
        let mut overlap = handles;
        overlap[first_output] = handles[0];
        assert_eq!(
            ranges_layout(operation, layout, overlap, layout.bytes, false),
            Err(Error::OutputAliasesInput)
        );
    }
}

#[cfg(not(all(
    feature = "cuda-driver",
    any(target_os = "linux", target_os = "windows"),
    target_pointer_width = "64"
)))]
#[test]
fn mtp_new_public_dense_preflight_preserves_owners_on_refusal() {
    use crate::{Driver, FixedPairKernels, ProjectionKernels};
    use std::marker::PhantomData;
    let driver = Driver {
        api: Rc::new(ffi::Api),
        version: 0,
    };
    let context = Context {
        driver: &driver,
        handle: Some(ffi::ContextHandle::synthetic(1)),
        ordinal: 0,
        budget: 100000,
        allocated: Cell::new(99),
        poisoned: Cell::new(false),
        vector_add_kernel: Cell::new(None),
        matvec_kernel: Cell::new(None),
        q5_k_kernel: Cell::<Option<FixedPairKernels>>::new(None),
        q6_k_kernel: Cell::new(None),
        common_quantizer: Cell::new(None),
        projection_kernels: std::array::from_fn(|_| {
            Cell::<Option<ProjectionKernels>>::new(None)
        }),
        qwen_kernels: Cache::new(),
    };
    let layout = qwen_ffi::mtp_dense_layout(Operation::MtpDenseChunk, 0).unwrap();
    let mut buffers: Vec<_> = [layout.bytes[0], layout.bytes[1], layout.bytes[2], 24576]
        .iter()
        .enumerate()
        .map(|(i, bytes)| DeviceBuffer {
            context: &context,
            handle: Some(ffi::BufferHandle::synthetic(0x1000000 * (i as u64 + 1))),
            bytes: *bytes,
            _thread: PhantomData,
            borrowed: false,
        })
        .collect();
    let (inputs, out) = buffers.split_at_mut(3);
    assert_eq!(
        context.mtp_dense_attend_f16(&inputs[0], &inputs[1], &inputs[2], &mut out[0], crate::MAX_CONTEXT_CELLS as u32),
        Err(Error::InvalidQwenShape)
    );
    let prior = out[0].bytes;
    out[0].bytes -= 4;
    assert_eq!(
        context.mtp_dense_attend_f16(&inputs[0], &inputs[1], &inputs[2], &mut out[0], 0),
        Err(Error::InvalidQwenShape)
    );
    out[0].bytes = prior;
    context.allocated.set(99999);
    assert_eq!(
        context.mtp_dense_attend_f16(&inputs[0], &inputs[1], &inputs[2], &mut out[0], 0),
        Err(Error::BudgetExceeded)
    );
    context.allocated.set(99);
    assert_eq!(
        context.mtp_dense_attend_f16(&inputs[0], &inputs[1], &inputs[2], &mut out[0], 0),
        Err(Error::UnsupportedPlatform)
    );
    assert_eq!(context.allocated.get(), 99);
    assert!(!context.poisoned.get());
    assert_eq!(ready(&context.qwen_kernels), 0);
    for buffer in buffers.iter_mut() {
        buffer.handle = None;
    }
}
#[test]
fn mtp_new_pair_second_lookup_and_restore_failures_publish_nothing() {
    let chunk = qwen_ffi::asset(Operation::MtpDenseChunk).unwrap();
    let merge = qwen_ffi::asset(Operation::MtpDenseMerge).unwrap();
    for faults in [
        &["lookup_merge"][..],
        &["lookup_merge", "unload"][..],
        &["restore"][..],
    ] {
        let backend = Mock::fault(faults);
        let cache = Cache::new();
        assert!(prepare_pair(&backend, &cache, [chunk, merge]).is_err());
        assert_eq!(ready(&cache), 0);
        let trace = backend.trace.borrow();
        assert!(!trace.contains(&"launch"));
        assert!(!trace.contains(&"sync"));
        assert_eq!(trace.iter().filter(|&&v| v == "load").count(), 2);
        assert_eq!(trace.iter().filter(|&&v| v == "lookup").count(), 2);
        assert_eq!(trace.iter().filter(|&&v| v == "restore").count(), 1);
        if faults.len() == 1 && faults[0] == "lookup_merge" {
            assert_eq!(trace.iter().filter(|&&v| v == "unload").count(), 2);
            assert!(!backend.poisoned());
        } else {
            assert!(backend.poisoned());
            assert!(backend.retained.get() > 0);
        }
    }
    let backend = Mock::default();
    let cache = Cache::new();
    prepare_pair(&backend, &cache, [chunk, merge]).unwrap();
    assert_eq!(ready(&cache), 2);
    prepare_pair(&backend, &cache, [chunk, merge]).unwrap();
    assert_eq!(
        backend
            .trace
            .borrow()
            .iter()
            .filter(|&&v| v == "load")
            .count(),
        2
    );
}
