//! Tests of tests by topic (moved out of the test file by STRA-338):
//! qwen_attempted_launch_always_syncs_and_uncertainty_never_retries,
//! qwen_failed_teardown_consumes_once_and_retains_other_slots, qwen_receipt_refusal_precedes_any_backend_mutation,
//! qwen_exact_shapes_alignment_endpoints_aliases_and_signed_byte_boundary ....

use super::{
    Asset, Cache, Cell, Error, Mock, OPERATIONS, Operation, Rc, arguments, error, execute, ffi, native_span, nested,
    qwen_ffi, ranges, ranges_layout, ready, unload,
};

#[test]
fn qwen_attempted_launch_always_syncs_and_uncertainty_never_retries() {
    for op in OPERATIONS {
        for mask in 0..8 {
            let faults: Vec<_> = ["launch", "sync", "restore"]
                .into_iter()
                .enumerate()
                .filter_map(|(i, label)| if mask & (1 << i) != 0 { Some(label) } else { None })
                .collect();
            let backend = Mock::fault(&faults);
            let cache = Cache::new();
            let asset = qwen_ffi::mock_asset(op);
            let expected = faults.iter().map(|&label| error(label)).reduce(nested).map_or(Ok(()), Err);
            let drops = Rc::new(Cell::new(0));
            assert_eq!(execute(&backend, &cache, &asset, arguments(op).observe_drop(Rc::clone(&drops))), expected);
            assert_eq!(*backend.trace.borrow(), vec!["push", "load", "lookup", "launch", "sync", "restore"]);
            assert_eq!(backend.poison.get(), mask & 6 != 0);
            assert_eq!(drops.get(), usize::from(mask & 6 == 0));
            if mask & 6 != 0 {
                assert!(backend.retained.get() > 0);
                assert_eq!(execute(&backend, &cache, &asset, arguments(op)), Err(Error::ContextPoisoned));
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
        qwen_ffi::asset(op).expect("admitted component").validate(op).unwrap();
        for change in 0..9 {
            let mut asset = qwen_ffi::mock_asset(op);
            corrupt_receipt(&mut asset, op, change);
            let backend = Mock::default();
            let cache = Cache::new();
            let result =
                if change == 8 { asset.validate(op) } else { execute(&backend, &cache, &asset, arguments(op)) };
            assert_eq!(result, Err(Error::UnsupportedQwenOperation));
            assert!(backend.trace.borrow().is_empty());
            assert_eq!(ready(&cache), 0);
            assert!(!format!("{}", result.unwrap_err()).contains("sentinel"));
        }
    }
}

/// Corrupt one piece of the frozen asset: the receipt fields 0 to 6, the PTX bytes (7) or the operation (any other).
fn corrupt_receipt(asset: &mut Asset, op: Operation, change: usize) {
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
}

#[test]
fn qwen_exact_shapes_alignment_endpoints_aliases_and_signed_byte_boundary() {
    assert!(native_span(i32::MAX as usize + 1).is_ok());
    assert_eq!(native_span(2_147_483_808), Err(Error::InvalidQwenShape));
    assert_eq!(native_span(0), Err(Error::InvalidQwenShape));
    for op in OPERATIONS {
        // 256 MiB spacing keeps every synthetic range disjoint, including
        // the 64 MiB first buffer of KarPleScatter.
        let handles = std::array::from_fn(|i| ffi::BufferHandle::synthetic(0x10000000 * (i as u64 + 1)));
        let bytes = op.layout().bytes;
        assert!(ranges(op, handles, bytes, false).is_ok());
        assert_wrong_spans_and_addresses_refused(op, handles, bytes);
        assert_output_overlaps_refused(op, handles, bytes);
        assert_in_place_admission(op, handles, bytes);
    }
}

/// Each buffer too short, at address 0, at the end of the address space or (when aligned) misaligned is refused.
fn assert_wrong_spans_and_addresses_refused(op: Operation, handles: [ffi::BufferHandle; 9], bytes: [usize; 9]) {
    for i in 0..op.layout().count {
        let mut wrong = bytes;
        wrong[i] = wrong[i].saturating_sub(1);
        assert_eq!(ranges(op, handles, wrong, false), Err(Error::InvalidQwenShape));
        for address in [0, u64::MAX - 3, handles[i].qwen_address() + 1] {
            // A byte-aligned buffer (KAR PLE) has no misalignment case.
            if address == handles[i].qwen_address() + 1 && op.layout().align[i] == 1 {
                continue;
            }
            let mut wrong = handles;
            wrong[i] = ffi::BufferHandle::synthetic(address);
            assert_eq!(ranges(op, wrong, bytes, false), Err(Error::InvalidQwenShape));
        }
    }
}

/// An output aliased onto another buffer, exactly or by an aligned offset inside it, is refused.
fn assert_output_overlaps_refused(op: Operation, handles: [ffi::BufferHandle; 9], bytes: [usize; 9]) {
    for i in 0..op.layout().count {
        for j in i + 1..op.layout().count {
            if op.layout().outputs & ((1 << i) | (1 << j)) == 0 {
                continue;
            }
            let mut wrong = handles;
            wrong[j] = wrong[i];
            assert_eq!(ranges(op, wrong, bytes, false), Err(Error::OutputAliasesInput));
            // Offset by a step that keeps buffer j aligned.
            let step = 8.max(op.layout().align[j]);
            if (bytes[i].min(bytes[j]) as u64) > step {
                wrong[j] = ffi::BufferHandle::synthetic(wrong[i].qwen_address() + step);
                assert_eq!(ranges(op, wrong, bytes, false), Err(Error::OutputAliasesInput));
            }
        }
    }
}

/// Only the residual injection may run in place, and only exactly onto its input.
fn assert_in_place_admission(op: Operation, handles: [ffi::BufferHandle; 9], bytes: [usize; 9]) {
    let mut inplace = handles;
    inplace[3] = inplace[0];
    if op == Operation::InjectResidual {
        assert!(ranges(op, inplace, bytes, true).is_ok());
        inplace[3] = ffi::BufferHandle::synthetic(inplace[0].qwen_address() + 4);
        assert_eq!(ranges(op, inplace, bytes, true), Err(Error::OutputAliasesInput));
    } else {
        assert_eq!(ranges(op, handles, bytes, true), Err(Error::OutputAliasesInput));
    }
}

#[test]
fn qwen_bf16_structural_geometry_and_wide_address_admission() {
    assert_bf16_block_selection();
    assert_bf16_shape_refusals();
    assert_bf16_address_admission();
}

fn assert_bf16_block_selection() {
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
    for (n, block) in [(64, 32), (128, 64), (192, 96), (256, 128), (320, 160), (384, 192), (448, 224), (512, 256)] {
        assert_eq!(qwen_ffi::bf16_layout(1, n).unwrap().block, block);
    }
}

fn assert_bf16_shape_refusals() {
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
        assert!(matches!(qwen_ffi::bf16_layout(m, n), Err(Error::InvalidBf16ProjectionShape)));
    }
}

fn assert_bf16_address_admission() {
    let handles = [0x1000000, 0x2000000, 0x3000000, 0x4000000, 0x5000000, 0x6000000, 0x7000000, 0x8000000, 0]
        .map(ffi::BufferHandle::synthetic);
    let layout = qwen_ffi::bf16_layout(3, 66).unwrap();
    let mut overlap = handles;
    overlap[2] = ffi::BufferHandle::synthetic(overlap[0].qwen_address() + 8);
    assert_eq!(ranges_layout(Operation::Bf16, layout, overlap, layout.bytes, false), Err(Error::OutputAliasesInput));
    let large = qwen_ffi::bf16_layout(1_048_577, 1024).unwrap();
    assert!(large.bytes[0] > i32::MAX as usize);
    let wide =
        [0x100000000, 0x300000000, 0x400000000, 0x500000000, 0x600000000, 0x700000000, 0x800000000, 0x900000000, 0]
            .map(ffi::BufferHandle::synthetic);
    assert!(ranges_layout(Operation::Bf16, large, wide, large.bytes, false).is_ok());
}
