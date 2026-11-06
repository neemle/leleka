//! Tests of tests by topic (moved out of the test file by STRA-338): moe_new_preflight_requires_exact_disjoint_owner_spans, moe_new_slots_cache_atomically_and_keep_launch_sync_restore_order, gdn_fixed_abi_keeps_recurrent_order_and_refuses_prior_output_alias, qwen_fixed_slots_atomic_cache_and_no_quantizer ....

#[allow(unused_imports)]
use super::*;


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
