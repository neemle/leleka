//! Moved out of the parent file by STRA-338 (same module path as before).

#[test]
fn full_s2_bank_extent_and_output_refusals() {
    for operation in [Operation::MtpS2GateUpFull, Operation::MtpS2DownFull] {
        let layout = qwen_ffi::mtp_s2_full_layout(operation, 511).unwrap();
        // Distinct synthetic ranges; no707MB host/device allocation.
        let handles = std::array::from_fn(|i| {
            ffi::BufferHandle::synthetic(0x1_0000_0000 * (i as u64 + 1))
        });
        ranges_layout(operation, layout, handles, layout.bytes, false).unwrap();
        for i in 0..layout.count {
            for difference in [-1i64, 1] {
                let mut bytes = layout.bytes;
                bytes[i] = (bytes[i] as i64 + difference) as usize;
                assert_eq!(
                    ranges_layout(operation, layout, handles, bytes, false),
                    Err(Error::InvalidQwenShape)
                );
            }
            if i != 3 {
                let mut aliased = handles;
                aliased[3] = handles[i];
                assert_eq!(
                    ranges_layout(operation, layout, aliased, layout.bytes, false),
                    Err(Error::OutputAliasesInput)
                );
            }
        }
        // Full-bank slots are admitted only by their independent actual-GPU receipt.
        qwen_ffi::asset(operation)
            .expect("qualified full S2 asset")
            .validate(operation)
            .unwrap();
    }
}

#[test]
fn mtp_new_ninth_output_and_scale_extent_refuse() {
    for operation in [
        Operation::MtpGrMlpDown,
        Operation::MtpGrMlpUp,
        Operation::MtpQuant2560,
        Operation::MtpQuant640,
        Operation::MtpS2GateUp,
        Operation::MtpS2Down,
        Operation::MtpS2Swiglu,
    ] {
        let layout = operation.layout();
        let handles =
            std::array::from_fn(|i| ffi::BufferHandle::synthetic((i as u64 + 1) * 0x1000000));
        ranges_layout(operation, layout, handles, layout.bytes, false).unwrap();
        for i in 0..layout.count {
            let mut short = layout.bytes;
            short[i] -= 1;
            assert_eq!(
                ranges_layout(operation, layout, handles, short, false),
                Err(Error::InvalidQwenShape)
            );
            if layout.outputs & (1 << i) != 0 {
                let mut aliased = handles;
                aliased[i] = handles[0];
                assert_eq!(
                    ranges_layout(operation, layout, aliased, layout.bytes, false),
                    Err(Error::OutputAliasesInput)
                );
            }
        }
    }
}
use super::*;
use std::cell::RefCell;

#[test]
fn kar_ple_qualified_receipt_corruption_refuses_before_mutation() {
    for operation in [Operation::KarPleScatter, Operation::KarPleDecode] {
        let qualified = qwen_ffi::asset(operation).unwrap();
        qualified.validate(operation).unwrap();
        for change in 0..4 {
            let mut invalid = Asset {
                operation,
                ptx: qualified.ptx,
                receipt: qualified.receipt,
                pin: qualified.pin,
            };
            match change {
                0 => invalid.receipt.source_sha256[0] ^= 1,
                1 => invalid.receipt.oracle_sha256[0] ^= 1,
                2 => invalid.receipt.ptx_sha256[0] ^= 1,
                _ => invalid.ptx = b"changed KAR PTX\0",
            }
            let backend = Mock::default();
            let cache = Cache::new();
            assert_eq!(
                execute(&backend, &cache, &invalid, arguments(operation)),
                Err(Error::UnsupportedQwenOperation)
            );
            assert!(backend.trace.borrow().is_empty());
            assert_eq!(ready(&cache), 0);
        }
    }
}

#[test]
fn kar_ple_whole_spans_require_all_disjoint_allocations() {
    for (operation, value) in [
        (Operation::KarPleScatter, 16),
        (Operation::KarPleDecode, 65_535),
    ] {
        let layout = qwen_ffi::kar_ple_layout(operation, value).unwrap();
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
            if layout.align[i] > 1 {
                let mut misaligned = handles;
                misaligned[i] = ffi::BufferHandle::synthetic(handles[i].qwen_address() + 1);
                assert_eq!(
                    ranges_layout(operation, layout, misaligned, layout.bytes, false),
                    Err(Error::InvalidQwenShape)
                );
            }
            for j in i + 1..layout.count {
                let mut alias = handles;
                alias[j] = handles[i];
                assert_eq!(
                    ranges_layout(operation, layout, alias, layout.bytes, false),
                    Err(Error::OutputAliasesInput)
                );
            }
        }
        let mut overflow = handles;
        overflow[0] = ffi::BufferHandle::synthetic(u64::MAX - 63);
        assert_eq!(
            ranges_layout(operation, layout, overflow, layout.bytes, false),
            Err(Error::InvalidQwenShape)
        );
        assert_eq!(
            ranges_layout(operation, layout, handles, layout.bytes, true),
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
fn kar_ple_qualified_public_calls_refuse_unsupported_platform_preserve_owner_and_cache() {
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
        budget: 100_000_000,
        allocated: Cell::new(67_119_176),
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
    let buffer = |address, bytes| DeviceBuffer {
        context: &context,
        handle: Some(ffi::BufferHandle::synthetic(address)),
        bytes,
        _thread: PhantomData,
        borrowed: false,
    };
    let mut cache = buffer(0x10000000, 67_108_864);
    let mut updates = buffer(0x20000000, 56);
    let mut slots = buffer(0x30000000, 64);
    let mut books = buffer(0x40000000, 8);
    let mut out = buffer(0x50000000, 10_240);
    assert_eq!(
        context.kar_ple_scatter(&mut cache, &updates, 1),
        Err(Error::UnsupportedPlatform)
    );
    assert_eq!(
        context.kar_ple_decode(&cache, &slots, &books, &mut out),
        Err(Error::UnsupportedPlatform)
    );
    assert_eq!(context.allocated.get(), 67_119_176);
    assert!(!context.poisoned.get());
    assert!(
        context
            .qwen_kernels
            .slots
            .iter()
            .all(|slot| slot.get().is_none())
    );
    context.poisoned.set(true);
    assert_eq!(
        context.kar_ple_scatter(&mut cache, &updates, 1),
        Err(Error::ContextPoisoned)
    );
    context.poisoned.set(false);
    // Synthetic buffers never own real device allocations.
    for b in [&mut cache, &mut updates, &mut slots, &mut books, &mut out] {
        b.handle = None;
    }
}

#[test]
fn qsa_new_preflight_checks_whole_spans_aliases_and_fixed_shared_memory() {
    for operation in qwen_ffi::QSA_OPERATIONS {
        let value = if operation == Operation::QsaAttend {
            2051
        } else {
            crate::MAX_CONTEXT_CELLS as u32 - 1
        };
        let layout = qwen_ffi::qsa_layout(operation, value).unwrap();
        let handles =
            std::array::from_fn(|i| ffi::BufferHandle::synthetic(0x10000000 * (i as u64 + 1)));
        assert_eq!(
            ranges_layout(operation, layout, handles, layout.bytes, false),
            Ok(())
        );
        for output in (0..layout.count).filter(|i| layout.outputs & (1 << i) != 0) {
            let mut short = layout.bytes;
            short[output] -= 1;
            assert_eq!(
                ranges_layout(operation, layout, handles, short, false),
                Err(Error::InvalidQwenShape)
            );
            for input in 0..layout.count {
                if input == output {
                    continue;
                }
                let mut alias = handles;
                alias[output] = handles[input];
                assert_eq!(
                    ranges_layout(operation, layout, alias, layout.bytes, false),
                    Err(Error::OutputAliasesInput)
                );
            }
        }
        let mut wrapped = handles;
        wrapped[0] = ffi::BufferHandle::synthetic(u64::MAX - 3);
        assert_eq!(
            ranges_layout(operation, layout, wrapped, layout.bytes, false),
            Err(Error::InvalidQwenShape)
        );
        let mut malformed = layout;
        malformed.shared_bytes = if layout.shared_bytes == 0 { 8332 } else { 0 };
        assert_eq!(
            ranges_layout(operation, malformed, handles, layout.bytes, false),
            Err(Error::InvalidQwenShape)
        );
        assert_eq!(
            ranges_layout(operation, layout, handles, layout.bytes, true),
            Err(Error::OutputAliasesInput)
        );
        qwen_ffi::asset(operation)
            .expect("qualified QSA component")
            .validate(operation)
            .unwrap();
    }
}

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

const MOE_OPERATIONS: [Operation; 4] = [
    Operation::MoeSwiglu,
    Operation::MoeSharedScalar,
    Operation::MoeSharedScale,
    Operation::MoeCombine,
];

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

#[test]
fn moe_new_preflight_requires_exact_disjoint_owner_spans() {
    let handles =
        std::array::from_fn(|i| ffi::BufferHandle::synthetic(0x1000000 * (i as u64 + 1)));
    for operation in MOE_OPERATIONS {
        let layout = operation.layout();
        assert_eq!(ranges(operation, handles, layout.bytes, false), Ok(()));
        for index in 0..layout.count {
            let mut short = layout.bytes;
            short[index] -= 1;
            assert_eq!(
                ranges(operation, handles, short, false),
                Err(Error::InvalidQwenShape)
            );
            for address in [handles[index].qwen_address() + 1, u64::MAX - 1] {
                let mut wrong = handles;
                wrong[index] = ffi::BufferHandle::synthetic(address);
                assert_eq!(
                    ranges(operation, wrong, layout.bytes, false),
                    Err(Error::InvalidQwenShape)
                );
            }
        }
        let output = layout.count - 1;
        for input in 0..output {
            let mut aliased = handles;
            aliased[output] = handles[input];
            assert_eq!(
                ranges(operation, aliased, layout.bytes, false),
                Err(Error::OutputAliasesInput)
            );
        }
        assert_eq!(
            ranges(operation, handles, layout.bytes, true),
            Err(Error::OutputAliasesInput)
        );
    }
}

#[test]
fn moe_new_slots_cache_atomically_and_keep_launch_sync_restore_order() {
    for operation in MOE_OPERATIONS {
        let backend = Mock::default();
        let cache = Cache::new();
        let asset = qwen_ffi::mock_asset(operation);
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

        let backend = Mock::fault(&["lookup", "unload", "restore"]);
        let cache = Cache::new();
        assert_eq!(
            execute(&backend, &cache, &asset, arguments(operation)),
            Err(nested(
                nested(error("lookup"), error("unload")),
                error("restore")
            ))
        );
        assert_eq!(ready(&cache), 0);
        assert_eq!(
            *backend.trace.borrow(),
            ["push", "load", "lookup", "unload", "restore"]
        );
        assert!(backend.poisoned());

        let backend = Mock::fault(&["launch", "sync", "restore"]);
        let cache = Cache::new();
        assert_eq!(
            execute(&backend, &cache, &asset, arguments(operation)),
            Err(nested(
                nested(error("launch"), error("sync")),
                error("restore")
            ))
        );
        assert_eq!(
            *backend.trace.borrow(),
            ["push", "load", "lookup", "launch", "sync", "restore"]
        );
        assert!(backend.poisoned());
        assert!(backend.retained.get() > 0);
        let trace = backend.trace.borrow().clone();
        assert_eq!(
            execute(&backend, &cache, &asset, arguments(operation)),
            Err(Error::ContextPoisoned)
        );
        assert_eq!(*backend.trace.borrow(), trace);
    }
}

#[test]
fn gdn_fixed_abi_keeps_recurrent_order_and_refuses_prior_output_alias() {
    let operation = Operation::GdnStep;
    let layout = operation.layout();
    assert_eq!(
        layout.bytes,
        [3145728, 8192, 8192, 24576, 192, 192, 3145728, 24576, 0]
    );
    assert_eq!(
        (layout.grid, layout.grid_z, layout.block, layout.block_y),
        (48, 32, 32, 4)
    );
    assert_eq!((layout.count, layout.outputs), (8, 0b11000000));
    let handles =
        std::array::from_fn(|i| ffi::BufferHandle::synthetic(0x1000000 * (i as u64 + 1)));
    assert_eq!(
        ranges_layout(operation, layout, handles, layout.bytes, false),
        Ok(())
    );
    let mut aliased = handles;
    aliased[6] = handles[0];
    assert_eq!(
        ranges_layout(operation, layout, aliased, layout.bytes, false),
        Err(Error::OutputAliasesInput)
    );
    let mut shortened = layout.bytes;
    shortened[7] -= 4;
    assert_eq!(
        ranges_layout(operation, layout, handles, shortened, false),
        Err(Error::InvalidQwenShape)
    );
    qwen_ffi::asset(operation)
        .expect("separately admitted163 component")
        .validate(operation)
        .unwrap();
}

#[derive(Default)]
struct Mock {
    trace: RefCell<Vec<&'static str>>,
    faults: Vec<&'static str>,
    poison: Cell<bool>,
    retained: Cell<usize>,
}
impl Mock {
    fn fault(faults: &[&'static str]) -> Self {
        Self {
            faults: faults.to_vec(),
            ..Self::default()
        }
    }
    fn call(&self, operation: &'static str) -> Result<()> {
        self.trace.borrow_mut().push(operation);
        if self.faults.contains(&operation) {
            Err(Error::Driver {
                operation,
                code: 71,
            })
        } else {
            Ok(())
        }
    }
}
impl Backend for Mock {
    fn poisoned(&self) -> bool {
        self.poison.get()
    }
    fn poison(&self) {
        self.poison.set(true);
    }
    fn retain_driver(&self) {
        self.retained.set(self.retained.get() + 1);
    }
    fn push(&self) -> Result<()> {
        self.call("push")
    }
    fn restore(&self) -> Result<()> {
        self.call("restore")
    }
    fn load(&self, _: &Asset) -> Result<ffi::ModuleHandle> {
        self.call("load")?;
        ffi::ModuleHandle::qwen_success(if self.faults.contains(&"null_module") {
            0
        } else {
            11
        })
    }
    fn resolve(
        &self,
        _: ffi::ModuleHandle,
        operation: Operation,
    ) -> Result<ffi::FunctionHandle> {
        self.call("lookup")?;
        if operation == Operation::MtpDenseMerge && self.faults.contains(&"lookup_merge") {
            return Err(error("lookup_merge"));
        }
        ffi::FunctionHandle::qwen_success(if self.faults.contains(&"null_function") {
            0
        } else {
            22
        })
    }
    fn unload(&self, _: ffi::ModuleHandle) -> Result<()> {
        self.call("unload")
    }
    fn launch(&self, _: ffi::FunctionHandle, _: Operation, _: &mut Arguments) -> Result<()> {
        self.call("launch")
    }
    fn synchronize(&self) -> Result<()> {
        self.call("sync")
    }
}
fn arguments(op: Operation) -> Arguments {
    Arguments::new(
        op,
        [
            0x1000000, 0x2000000, 0x3000000, 0x4000000, 0x5000000, 0x6000000, 0x7000000,
            0x8000000, 0x9000000,
        ]
        .map(ffi::BufferHandle::synthetic),
        1e-6,
    )
}
fn ready(cache: &Cache) -> usize {
    cache.slots.iter().filter(|s| s.get().is_some()).count()
}
fn error(operation: &'static str) -> Error {
    Error::Driver {
        operation,
        code: 71,
    }
}
fn nested(primary: Error, secondary: Error) -> Error {
    Error::Multiple {
        primary: Box::new(primary),
        secondary: Box::new(secondary),
    }
}
#[test]
fn qwen_fixed_slots_atomic_cache_and_no_quantizer() {
    let backend = Mock::default();
    let cache = Cache::new();
    for op in OPERATIONS {
        let asset = qwen_ffi::mock_asset(op);
        execute(&backend, &cache, &asset, arguments(op)).unwrap();
        execute(&backend, &cache, &asset, arguments(op)).unwrap();
    }
    assert_eq!(ready(&cache), OPERATIONS.len());
    let trace = backend.trace.borrow();
    assert_eq!(
        trace.iter().filter(|&&x| x == "load").count(),
        OPERATIONS.len()
    );
    assert_eq!(
        trace.iter().filter(|&&x| x == "lookup").count(),
        OPERATIONS.len()
    );
    assert_eq!(
        trace.iter().filter(|&&x| x == "launch").count(),
        2 * OPERATIONS.len()
    );
    assert_eq!(
        trace.iter().filter(|&&x| x == "sync").count(),
        2 * OPERATIONS.len()
    );
    drop(trace);
    unload(&backend, &cache).unwrap();
    unload(&backend, &cache).unwrap();
    assert_eq!(ready(&cache), 0);
    assert_eq!(
        backend
            .trace
            .borrow()
            .iter()
            .filter(|&&x| x == "unload")
            .count(),
        OPERATIONS.len()
    );
}
#[test]
fn qwen_load_lookup_faults_never_publish_partial_slot() {
    for op in OPERATIONS {
        for fault in ["push", "load", "lookup"] {
            let backend = Mock::fault(&[fault]);
            let cache = Cache::new();
            let other = (op as usize + 1) % OPERATIONS.len();
            cache.slots[other].set(Some(FixedKernel {
                module: ffi::ModuleHandle::synthetic(99),
                function: ffi::FunctionHandle::synthetic(100),
            }));
            let asset = qwen_ffi::mock_asset(op);
            assert_eq!(
                execute(&backend, &cache, &asset, arguments(op)),
                Err(error(fault))
            );
            assert!(cache.slots[op as usize].get().is_none());
            assert!(cache.slots[other].get().is_some());
            let expected = match fault {
                "push" => vec!["push"],
                "load" => vec!["push", "load", "restore"],
                _ => vec!["push", "load", "lookup", "unload", "restore"],
            };
            assert_eq!(*backend.trace.borrow(), expected);
            assert!(!backend.poison.get());
        }
    }
}
#[test]
fn qwen_success_codes_with_null_handles_still_refuse_atomically() {
    for op in OPERATIONS {
        for (fault, label, expected_trace) in [
            (
                "null_module",
                "cuModuleLoadData",
                vec!["push", "load", "restore"],
            ),
            (
                "null_function",
                "cuModuleGetFunction",
                vec!["push", "load", "lookup", "unload", "restore"],
            ),
        ] {
            let backend = Mock::fault(&[fault]);
            let cache = Cache::new();
            assert_eq!(
                execute(&backend, &cache, &qwen_ffi::mock_asset(op), arguments(op)),
                Err(Error::InvalidDriverValue(label))
            );
            assert_eq!(ready(&cache), 0);
            assert_eq!(*backend.trace.borrow(), expected_trace);
            assert!(!backend.poisoned());
        }
    }
}
#[test]
fn qwen_partial_init_unload_and_restore_errors_are_ordered() {
    let backend = Mock::fault(&["lookup", "unload", "restore"]);
    let cache = Cache::new();
    let asset = qwen_ffi::mock_asset(Operation::Down);
    assert_eq!(
        execute(&backend, &cache, &asset, arguments(Operation::Down)),
        Err(nested(
            nested(error("lookup"), error("unload")),
            error("restore")
        ))
    );
    assert_eq!(ready(&cache), 0);
    assert!(backend.poison.get());
    assert!(backend.retained.get() > 0);
    let trace = backend.trace.borrow().clone();
    assert_eq!(
        execute(&backend, &cache, &asset, arguments(Operation::Down)),
        Err(Error::ContextPoisoned)
    );
    assert_eq!(*backend.trace.borrow(), trace);
    unload(&backend, &cache).unwrap();
    assert_eq!(*backend.trace.borrow(), trace);
}
#[test]
fn qwen_attempted_launch_always_syncs_and_uncertainty_never_retries() {
    for op in OPERATIONS {
        for mask in 0..8 {
            let faults: Vec<_> = ["launch", "sync", "restore"]
                .into_iter()
                .enumerate()
                .filter_map(|(i, label)| {
                    if mask & (1 << i) != 0 {
                        Some(label)
                    } else {
                        None
                    }
                })
                .collect();
            let backend = Mock::fault(&faults);
            let cache = Cache::new();
            let asset = qwen_ffi::mock_asset(op);
            let expected = faults
                .iter()
                .map(|&label| error(label))
                .reduce(nested)
                .map_or(Ok(()), Err);
            let drops = Rc::new(Cell::new(0));
            assert_eq!(
                execute(
                    &backend,
                    &cache,
                    &asset,
                    arguments(op).observe_drop(Rc::clone(&drops))
                ),
                expected
            );
            assert_eq!(
                *backend.trace.borrow(),
                vec!["push", "load", "lookup", "launch", "sync", "restore"]
            );
            assert_eq!(backend.poison.get(), mask & 6 != 0);
            assert_eq!(drops.get(), usize::from(mask & 6 == 0));
            if mask & 6 != 0 {
                assert!(backend.retained.get() > 0);
                assert_eq!(
                    execute(&backend, &cache, &asset, arguments(op)),
                    Err(Error::ContextPoisoned)
                );
                unload(&backend, &cache).unwrap();
                unload(&backend, &cache).unwrap();
                assert_eq!(backend.trace.borrow().len(), 6);
                assert_eq!(ready(&cache), 0);
            }
        }
    }
}
#[test]
fn qwen_failed_teardown_consumes_once_and_retains_other_slots() {
    for fault in ["push", "unload", "restore"] {
        let backend = Mock::default();
        let cache = Cache::new();
        for op in [Operation::Down, Operation::Up] {
            execute(&backend, &cache, &qwen_ffi::mock_asset(op), arguments(op)).unwrap();
        }
        let faulty = Mock::fault(&[fault]);
        assert_eq!(unload(&faulty, &cache), Err(error(fault)));
        assert!(faulty.poison.get());
        assert_eq!(ready(&cache), 0);
        let trace = faulty.trace.borrow().clone();
        unload(&faulty, &cache).unwrap();
        assert_eq!(*faulty.trace.borrow(), trace);
        assert!(trace.iter().filter(|&&x| x == "unload").count() <= 1);
    }
}
#[test]
fn qwen_receipt_refusal_precedes_any_backend_mutation() {
    for op in OPERATIONS {
        qwen_ffi::asset(op)
            .expect("admitted component")
            .validate(op)
            .unwrap();
        for change in 0..9 {
            let mut asset = qwen_ffi::mock_asset(op);
            match change {
                0 => asset.receipt.version = 2,
                1 => asset.receipt.abi_version = 2,
                2 => asset.receipt.topology[0] += 1,
                3 => asset.receipt.source_sha256[0] ^= 1,
                4 => asset.receipt.ptx_sha256[0] ^= 1,
                5 => asset.receipt.oracle_sha256[0] ^= 1,
                6 => asset.receipt.compiler = "sentinel credential/path/prompt",
                7 => asset.ptx = b"wrong frozen bytes\0",
                _ => asset.operation = OPERATIONS[(op as usize + 1) % OPERATIONS.len()],
            }
            let backend = Mock::default();
            let cache = Cache::new();
            let result = if change == 8 {
                asset.validate(op)
            } else {
                execute(&backend, &cache, &asset, arguments(op))
            };
            assert_eq!(result, Err(Error::UnsupportedQwenOperation));
            assert!(backend.trace.borrow().is_empty());
            assert_eq!(ready(&cache), 0);
            assert!(!format!("{}", result.unwrap_err()).contains("sentinel"));
        }
    }
}
#[test]
fn qwen_exact_shapes_alignment_endpoints_aliases_and_signed_byte_boundary() {
    assert!(native_span(i32::MAX as usize + 1).is_ok());
    assert_eq!(native_span(2_147_483_808), Err(Error::InvalidQwenShape));
    assert_eq!(native_span(0), Err(Error::InvalidQwenShape));
    for op in OPERATIONS {
        // 256 MiB spacing keeps every synthetic range disjoint, including
        // the 64 MiB first buffer of KarPleScatter.
        let handles =
            std::array::from_fn(|i| ffi::BufferHandle::synthetic(0x10000000 * (i as u64 + 1)));
        let bytes = op.layout().bytes;
        assert!(ranges(op, handles, bytes, false).is_ok());
        for i in 0..op.layout().count {
            let mut wrong = bytes;
            wrong[i] = wrong[i].saturating_sub(1);
            assert_eq!(
                ranges(op, handles, wrong, false),
                Err(Error::InvalidQwenShape)
            );
            for address in [0, u64::MAX - 3, handles[i].qwen_address() + 1] {
                // A byte-aligned buffer (KAR PLE) has no misalignment case.
                if address == handles[i].qwen_address() + 1 && op.layout().align[i] == 1 {
                    continue;
                }
                let mut wrong = handles;
                wrong[i] = ffi::BufferHandle::synthetic(address);
                assert_eq!(
                    ranges(op, wrong, bytes, false),
                    Err(Error::InvalidQwenShape)
                );
            }
        }
        for i in 0..op.layout().count {
            for j in i + 1..op.layout().count {
                if op.layout().outputs & ((1 << i) | (1 << j)) == 0 {
                    continue;
                }
                let mut wrong = handles;
                wrong[j] = wrong[i];
                assert_eq!(
                    ranges(op, wrong, bytes, false),
                    Err(Error::OutputAliasesInput)
                );
                // Offset by a step that keeps buffer j aligned.
                let step = 8.max(op.layout().align[j]);
                if (bytes[i].min(bytes[j]) as u64) > step {
                    wrong[j] = ffi::BufferHandle::synthetic(wrong[i].qwen_address() + step);
                    assert_eq!(
                        ranges(op, wrong, bytes, false),
                        Err(Error::OutputAliasesInput)
                    );
                }
            }
        }
        let mut inplace = handles;
        inplace[3] = inplace[0];
        if op == Operation::InjectResidual {
            assert!(ranges(op, inplace, bytes, true).is_ok());
            inplace[3] = ffi::BufferHandle::synthetic(inplace[0].qwen_address() + 4);
            assert_eq!(
                ranges(op, inplace, bytes, true),
                Err(Error::OutputAliasesInput)
            );
        } else {
            assert_eq!(
                ranges(op, handles, bytes, true),
                Err(Error::OutputAliasesInput)
            );
        }
    }
}
#[test]
fn qwen_bf16_structural_geometry_and_wide_address_admission() {
    // These are new checks of the new host selector, not numerical tests
    // of previously qualified CUDA. Strict improvements preserve ties.
    for (n, block) in [
        (2, 32),
        (66, 64),
        (130, 96),
        (194, 128),
        (258, 160),
        (322, 192),
        (386, 224),
        (450, 256),
        (640, 160),
        (2560, 256),
    ] {
        let layout = qwen_ffi::bf16_layout(3, n).unwrap();
        assert_eq!(layout.block, block);
        assert_eq!(layout.grid, 3);
        assert_eq!(layout.bytes, [6 * n, 4 * n, 12, 0, 0, 0, 0, 0, 0]);
    }
    for (n, block) in [
        (64, 32),
        (128, 64),
        (192, 96),
        (256, 128),
        (320, 160),
        (384, 192),
        (448, 224),
        (512, 256),
    ] {
        assert_eq!(qwen_ffi::bf16_layout(1, n).unwrap().block, block);
    }
    for (m, n) in [
        (0, 2),
        (1, 0),
        (1, 1),
        (1, 3),
        (usize::MAX, 2),
        (1, usize::MAX),
        (i32::MAX as usize + 1, 2),
        (1, i32::MAX as usize + 1),
    ] {
        assert!(matches!(
            qwen_ffi::bf16_layout(m, n),
            Err(Error::InvalidBf16ProjectionShape)
        ));
    }
    let handles = [
        0x1000000, 0x2000000, 0x3000000, 0x4000000, 0x5000000, 0x6000000, 0x7000000, 0x8000000,
        0,
    ]
    .map(ffi::BufferHandle::synthetic);
    let layout = qwen_ffi::bf16_layout(3, 66).unwrap();
    let mut overlap = handles;
    overlap[2] = ffi::BufferHandle::synthetic(overlap[0].qwen_address() + 8);
    assert_eq!(
        ranges_layout(Operation::Bf16, layout, overlap, layout.bytes, false),
        Err(Error::OutputAliasesInput)
    );
    let large = qwen_ffi::bf16_layout(1_048_577, 1024).unwrap();
    assert!(large.bytes[0] > i32::MAX as usize);
    let wide = [
        0x100000000,
        0x300000000,
        0x400000000,
        0x500000000,
        0x600000000,
        0x700000000,
        0x800000000,
        0x900000000,
        0,
    ]
    .map(ffi::BufferHandle::synthetic);
    assert!(ranges_layout(Operation::Bf16, large, wide, large.bytes, false).is_ok());
}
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
