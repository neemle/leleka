//! Tests of tests by topic (moved out of the test file by STRA-338): qsa_new_slots_keep_atomic_lookup_and_uncertain_completion_owners, qsa_qualified_asset_receipts_refuse_corruption_before_cache_mutation, moe_qualified_methods_refuse_unsupported_platform_without_mutation, qsa_qualified_public_slots_refuse_platform_without_owner_mutation.

#[allow(unused_imports)]
use super::*;


#[test]
fn qsa_new_slots_keep_atomic_lookup_and_uncertain_completion_owners() {
    for operation in qwen_ffi::QSA_OPERATIONS {
        let asset = qwen_ffi::mock_asset(operation);
        let backend = Mock::default();
        let cache = Cache::new();
        execute(&backend, &cache, &asset, arguments(operation)).unwrap();
        execute(&backend, &cache, &asset, arguments(operation)).unwrap();
        assert_eq!(
            *backend.trace.borrow(),
            [
                "push", "load", "lookup", "launch", "sync", "restore", "push", "launch",
                "sync", "restore"
            ]
        );
        assert_eq!(ready(&cache), 1);
        let failed = Mock::fault(&["lookup", "unload"]);
        let cache = Cache::new();
        assert_eq!(
            execute(&failed, &cache, &asset, arguments(operation)),
            Err(nested(error("lookup"), error("unload")))
        );
        assert_eq!(ready(&cache), 0);
        assert!(failed.poison.get());
        assert_eq!(
            *failed.trace.borrow(),
            ["push", "load", "lookup", "unload", "restore"]
        );
        let failed = Mock::fault(&["launch", "sync", "restore"]);
        let cache = Cache::new();
        let drops = Rc::new(Cell::new(0));
        assert_eq!(
            execute(
                &failed,
                &cache,
                &asset,
                arguments(operation).observe_drop(Rc::clone(&drops))
            ),
            Err(nested(
                nested(error("launch"), error("sync")),
                error("restore")
            ))
        );
        assert_eq!(drops.get(), 0);
        assert!(failed.poison.get());
        let before = failed.trace.borrow().clone();
        assert_eq!(
            execute(&failed, &cache, &asset, arguments(operation)),
            Err(Error::ContextPoisoned)
        );
        assert_eq!(*failed.trace.borrow(), before);
        unload(&failed, &cache).unwrap();
        assert_eq!(*failed.trace.borrow(), before);
        assert_eq!(ready(&cache), 0);
    }
}

#[test]
fn qsa_qualified_asset_receipts_refuse_corruption_before_cache_mutation() {
    for operation in qwen_ffi::QSA_OPERATIONS {
        let asset = qwen_ffi::asset(operation).expect("thirteen qualified fixed entries");
        asset.validate(operation).unwrap();
        let original_bytes = asset.ptx;
        let mut invalid = Asset {
            operation,
            ptx: original_bytes,
            receipt: asset.receipt,
            pin: asset.pin,
        };
        invalid.receipt.ptx_sha256[0] ^= 1;
        let backend = Mock::default();
        let cache = Cache::new();
        assert_eq!(
            execute(&backend, &cache, &invalid, arguments(operation)),
            Err(Error::UnsupportedQwenOperation)
        );
        assert!(backend.trace.borrow().is_empty());
        assert_eq!(ready(&cache), 0);

        invalid.receipt = asset.receipt;
        invalid.ptx = b"changed PTX\0";
        assert_eq!(
            execute(&backend, &cache, &invalid, arguments(operation)),
            Err(Error::UnsupportedQwenOperation)
        );
        assert!(backend.trace.borrow().is_empty());
        assert_eq!(ready(&cache), 0);

        // A real admitted pin still follows the inherited lookup/restore
        // failure path and cannot publish a partly resolved kernel.
        let failed = Mock::fault(&["lookup"]);
        assert!(execute(&failed, &cache, asset, arguments(operation)).is_err());
        assert_eq!(
            *failed.trace.borrow(),
            ["push", "load", "lookup", "unload", "restore"]
        );
        assert_eq!(ready(&cache), 0);
        assert!(!failed.poison.get());
    }
}

#[cfg(not(all(
    feature = "cuda-driver",
    any(target_os = "linux", target_os = "windows"),
    target_pointer_width = "64"
)))]
#[test]
fn moe_qualified_methods_refuse_unsupported_platform_without_mutation() {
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
        budget: 1_000_000,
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
    for operation in MOE_OPERATIONS {
        let layout = operation.layout();
        let mut buffers: Vec<_> = (0..layout.count)
            .map(|i| DeviceBuffer {
                context: &context,
                handle: Some(ffi::BufferHandle::synthetic(0x1000000 * (i as u64 + 1))),
                bytes: layout.bytes[i],
                _thread: PhantomData,
                borrowed: false,
            })
            .collect();
        let (inputs, outputs) = buffers.split_at_mut(layout.count - 1);
        let result = match operation {
            Operation::MoeSwiglu => {
                context.moe_swiglu_f32(&inputs[0], &inputs[1], &mut outputs[0])
            }
            Operation::MoeSharedScalar => {
                context.moe_shared_scalar_f32_bf16(&inputs[0], &inputs[1], &mut outputs[0])
            }
            Operation::MoeSharedScale => {
                context.moe_shared_scale_f32(&inputs[0], &inputs[1], &mut outputs[0])
            }
            Operation::MoeCombine => {
                context.moe_combine_f64(&inputs[0], &inputs[1], &inputs[2], &mut outputs[0])
            }
            _ => unreachable!("four frozen MoE methods"),
        };
        assert_eq!(result, Err(Error::UnsupportedPlatform));
        assert_eq!(context.allocated.get(), 99);
        assert_eq!(ready(&context.qwen_kernels), 0);
        assert!(!context.poisoned.get());
        for (i, buffer) in buffers.iter_mut().enumerate() {
            assert!(
                buffer.handle == Some(ffi::BufferHandle::synthetic(0x1000000 * (i as u64 + 1)))
            );
            assert_eq!(buffer.bytes, layout.bytes[i]);
            // Synthetic owners have no CUDA allocation to free.
            buffer.handle = None;
        }
    }
}

#[cfg(not(all(
    feature = "cuda-driver",
    any(target_os = "linux", target_os = "windows"),
    target_pointer_width = "64"
)))]
#[test]
fn qsa_qualified_public_slots_refuse_platform_without_owner_mutation() {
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
        budget: 1_000_000,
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
    for operation in qwen_ffi::QSA_OPERATIONS {
        let layout = operation.layout();
        let mut buffers: Vec<_> = (0..layout.count)
            .map(|i| DeviceBuffer {
                context: &context,
                handle: Some(ffi::BufferHandle::synthetic(0x1000000 * (i as u64 + 1))),
                bytes: layout.bytes[i],
                _thread: PhantomData,
                borrowed: false,
            })
            .collect();
        let (inputs, outputs) = buffers.split_at_mut(layout.outputs.trailing_zeros() as usize);
        let result = match operation {
            Operation::QsaSplit => {
                let (q, gate) = outputs.split_at_mut(1);
                context.qsa_split_q_gate(&inputs[0], &mut q[0], &mut gate[0])
            }
            Operation::QsaNormQ => context.qsa_norm_q(&inputs[0], &inputs[1], &mut outputs[0]),
            Operation::QsaNormK => context.qsa_norm_k(&inputs[0], &inputs[1], &mut outputs[0]),
            Operation::QsaNormIndexQ => {
                context.qsa_norm_index_q(&inputs[0], &inputs[1], &mut outputs[0])
            }
            Operation::QsaRopeQ => context.qsa_rope_q(&inputs[0], 0, &mut outputs[0]),
            Operation::QsaRopeK => context.qsa_rope_k(&inputs[0], 0, &mut outputs[0]),
            Operation::QsaRopeIndexQ => {
                context.qsa_rope_index_q(&inputs[0], 0, &mut outputs[0])
            }
            Operation::QsaIndexAppend => {
                context.qsa_index_append(&inputs[0], &inputs[1], &inputs[2], &mut outputs[0], 0)
            }
            Operation::QsaPackKv => {
                let (k, v) = outputs.split_at_mut(1);
                context.qsa_pack_kv(&inputs[0], &inputs[1], &mut k[0], &mut v[0])
            }
            Operation::QsaBlockScores => {
                context.qsa_block_scores(&inputs[0], &inputs[1], &inputs[2], &mut outputs[0], 0)
            }
            Operation::QsaBlockTopk => context.qsa_block_topk(&inputs[0], &mut outputs[0], 0),
            Operation::QsaAttend => {
                context.qsa_attend(&inputs[0], &inputs[1], &inputs[2], &mut outputs[0], 1)
            }
            Operation::QsaGate => context.qsa_gate_f32(&inputs[0], &inputs[1], &mut outputs[0]),
            _ => unreachable!("exact thirteen QSA methods"),
        };
        assert_eq!(result, Err(Error::UnsupportedPlatform));
        let mut foreign = DeviceBuffer {
            context: &other,
            handle: Some(ffi::BufferHandle::synthetic(0x90000000)),
            bytes: layout.bytes[0],
            _thread: PhantomData,
            borrowed: false,
        };
        assert_eq!(
            context.qsa_call(operation, &[&foreign], 0),
            Err(Error::ContextMismatch)
        );
        foreign.handle = None;
        context.poisoned.set(true);
        let refs: Vec<_> = buffers.iter().collect();
        assert_eq!(
            context.qsa_call(operation, &refs, 0),
            Err(Error::ContextPoisoned)
        );
        context.poisoned.set(false);
        assert_eq!(context.allocated.get(), 99);
        assert_eq!(ready(&context.qwen_kernels), 0);
        assert!(!context.poisoned.get());
        for (i, buffer) in buffers.iter_mut().enumerate() {
            assert!(
                buffer.handle == Some(ffi::BufferHandle::synthetic(0x1000000 * (i as u64 + 1)))
            );
            assert_eq!(buffer.bytes, layout.bytes[i]);
            // Synthetic owners have no CUDA allocation to free.
            buffer.handle = None;
        }
    }
}
