//! Tests of tests by topic (moved out of the test file by STRA-338): moe_fixed_pointer_abi_extents_and_qualified_receipts, qwen_hash_known_vectors_and_padding_boundaries, qwen_raw_abi_remains_stable_after_moves, qwen_router_has_exact_three_pointer_abi_and_32_by_8_geometry ....

#[allow(unused_imports)]
use super::*;


#[test]
fn moe_fixed_pointer_abi_extents_and_qualified_receipts() {
    // Literal expectations come from STRA-167 AD v1 / STRA-172 AD v8.
    for (operation, entry, bytes, align, count, outputs, grid) in [
        (
            Operation::MoeSwiglu,
            c"leleka_moe_swiglu_f32",
            [2560, 2560, 2560, 0],
            [4, 4, 4, 4],
            3,
            4,
            3,
        ),
        (
            Operation::MoeSharedScalar,
            c"leleka_moe_shared_gate_f32_bf16",
            [10240, 5120, 4, 0],
            [4, 2, 4, 4],
            3,
            4,
            1,
        ),
        (
            Operation::MoeSharedScale,
            c"leleka_moe_scale_shared_f32",
            [10240, 4, 10240, 0],
            [4, 4, 4, 4],
            3,
            4,
            10,
        ),
        (
            Operation::MoeCombine,
            c"leleka_moe_combine_f32",
            [102400, 40, 10240, 10240],
            [4, 4, 4, 4],
            4,
            8,
            10,
        ),
    ] {
        let layout = operation.layout();
        assert_eq!(operation.entry(), entry);
        assert_eq!(layout.bytes[..4], bytes);
        assert_eq!(layout.align[..4], align);
        assert_eq!((layout.count, layout.outputs), (count, outputs));
        assert_eq!(
            (layout.grid, layout.grid_z, layout.block, layout.block_y),
            (grid, 1, 256, 1)
        );
        assert!(!layout.projection);
        assert!(!operation.has_epsilon());
        let qualified = asset(operation).expect("frozen167 qualified component");
        qualified.validate(operation).unwrap();
        assert_eq!(qualified.receipt, MOE_RECEIPT);
        let handles =
            [101, 202, 303, 404, 505, 606, 707, 808, 0].map(ffi::BufferHandle::synthetic);
        let mut arguments = Arguments::new(operation, handles, 0.0);
        let parameters = arguments.parameters();
        // SAFETY: inspect only live initialized pointer-table fields.
        unsafe {
            for (index, expected) in [101u64, 202, 303, 404].iter().take(count).enumerate() {
                assert_eq!(*(*parameters.add(index)).cast::<u64>(), *expected);
            }
            assert!((*parameters.add(count)).is_null());
        }
    }
    assert_eq!(OPERATIONS.len(), 58);
}

#[test]
fn qwen_hash_known_vectors_and_padding_boundaries() {
    let hex = |bytes: &[u8]| {
        sha256(bytes)
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect::<String>()
    };
    assert_eq!(
        hex(b""),
        "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
    );
    assert_eq!(
        hex(b"abc"),
        "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    );
    assert_eq!(
        hex(b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq"),
        "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"
    );
}
#[test]
fn qwen_raw_abi_remains_stable_after_moves() {
    for op in OPERATIONS {
        let handles = [11, 22, 33, 44, 55, 66, 77, 88, 0].map(ffi::BufferHandle::synthetic);
        let args = Arguments::new(op, handles, 1e-6);
        let pointer = args.storage.as_ptr();
        let mut moved = vec![args].pop().unwrap();
        let churn: Vec<_> = (0..64).map(|_| Box::new([0xdeadu64; 16])).collect();
        std::hint::black_box(churn);
        assert_eq!(pointer, moved.storage.as_ptr());
        let layout = op.layout();
        let table = moved.parameters();
        // SAFETY: read exactly the live owner's initialized scalar fields;
        // private ABI pointer table is valid across the owner moves above.
        unsafe {
            for (i, expected) in [11u64, 22, 33, 44, 55, 66, 77, 88, 0]
                .iter()
                .enumerate()
                .take(layout.count)
            {
                let slot = i + usize::from(layout.integer.is_some_and(|(_, index)| index <= i));
                assert_eq!(*(*table.add(slot)).cast::<u64>(), *expected);
            }
            if let Some((value, index)) = layout.integer {
                assert_eq!(*(*table.add(index)).cast::<u32>(), value);
            }
            if op == Operation::MtpDenseChunk {
                assert_eq!(*(*table.add(6)).cast::<u32>(), layout.rows);
                assert_eq!(*(*table.add(7)).cast::<u32>(), layout.columns);
            } else if layout.projection {
                assert_eq!(*(*table.add(3)).cast::<u32>(), layout.rows);
                assert_eq!(*(*table.add(4)).cast::<u32>(), layout.columns);
            } else if op.has_epsilon() {
                assert_eq!(
                    (*(*table.add(layout.count)).cast::<f32>()).to_bits(),
                    1e-6f32.to_bits()
                );
            }
        }
    }
}
#[test]
fn qwen_router_has_exact_three_pointer_abi_and_32_by_8_geometry() {
    let op = Operation::RouteTop10;
    let layout = op.layout();
    assert_eq!(op.entry(), c"leleka_moe_route_top10");
    assert_eq!(layout.bytes, [2048, 40, 40, 0, 0, 0, 0, 0, 0]);
    assert_eq!((layout.grid, layout.block, layout.block_y), (1, 32, 8));
    assert_eq!(layout.count, 3);
    assert!(!layout.projection);
    let mut args = Arguments::new(
        op,
        [11, 22, 33, 44, 55, 66, 77, 88, 0].map(ffi::BufferHandle::synthetic),
        0.0,
    );
    let parameters = args.parameters();
    // SAFETY: read the initialized private table while its owner is live.
    // The exact router ABI has no hidden scalar/status/count arguments.
    unsafe {
        assert!((*parameters.add(3)).is_null());
        assert!((*parameters.add(4)).is_null());
    }
    let admitted = asset(op).expect("independently qualified router component");
    assert_eq!(admitted.validate(op), Ok(()));
    assert_eq!(
        admitted.receipt.qualification_receipt,
        "STRA-166 b31a40ef-50b1-4ece-8d9d-1467c1feb388"
    );
}

#[test]
fn qwen_ple_fixed_geometry_has_pointer_only_abi_and_exact_component_receipt() {
    // Expectations are the independently frozen STRA-161/172 contract.
    for (op, entry, bytes, outputs, grid) in [
        (
            Operation::PleValue,
            c"leleka_ple_value_bf16_f32",
            vec![10240, 327680, 256],
            4,
            1,
        ),
        (
            Operation::PleNorm,
            c"leleka_ple_grouped_norm_f32",
            vec![40960, 40960, 40960],
            4,
            4,
        ),
        (
            Operation::PleGate,
            c"leleka_ple_signed_gate_f32",
            vec![40960, 40960, 16],
            4,
            4,
        ),
        (
            Operation::PleBroadcast,
            c"leleka_ple_broadcast_f32",
            vec![10240, 16, 40960],
            4,
            40,
        ),
        (
            Operation::PleConv,
            c"leleka_ple_conv_history_f32",
            vec![368640, 40960, 81920, 40960, 368640],
            24,
            40,
        ),
        (
            Operation::PleResidual,
            c"leleka_ple_residual_f32",
            vec![40960, 40960, 40960, 40960],
            8,
            40,
        ),
    ] {
        let layout = op.layout();
        assert_eq!(op.entry(), entry);
        assert_eq!(layout.count, bytes.len());
        assert_eq!(layout.bytes[..layout.count], bytes);
        assert!(layout.bytes[layout.count..].iter().all(|b| *b == 0));
        assert_eq!(layout.outputs, outputs);
        assert_eq!(
            (layout.grid, layout.grid_z, layout.block, layout.block_y),
            (grid, 1, 256, 1)
        );
        assert!(!layout.projection && !op.has_epsilon());
        for i in 0..layout.count {
            let expected = if (op == Operation::PleValue && i == 1)
                || (op == Operation::PleConv && i == 2)
            {
                2
            } else {
                4
            };
            assert_eq!(layout.align[i], expected);
        }
        let mut args = Arguments::new(
            op,
            [11, 22, 33, 44, 55, 66, 77, 88, 0].map(ffi::BufferHandle::synthetic),
            0.0,
        );
        let pointers = args.parameters();
        // SAFETY: table storage belongs to live args. These fixed entries
        // have no scalar or hidden shape arguments after their pointers.
        unsafe {
            for i in layout.count..9 {
                assert!((*pointers.add(i)).is_null());
            }
        }
        let admitted = asset(op).expect("independently reviewed PLE component");
        assert_eq!(admitted.validate(op), Ok(()));
        assert_eq!(
            admitted.receipt.qualification_receipt,
            "STRA-161 ada1a470-76ad-47af-a326-e388ae592d51"
        );
        // A self-consistent forged pin still cannot admit different bytes.
        let mut bad = admitted.receipt;
        bad.ptx_sha256[0] ^= 1;
        let corrupt = Asset {
            operation: op,
            ptx: admitted.ptx,
            receipt: bad,
            pin: bad,
        };
        assert_eq!(corrupt.validate(op), Err(Error::UnsupportedQwenOperation));
    }
}
