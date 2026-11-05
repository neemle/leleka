//! Moved out of the parent file by STRA-338 (same module path as before).

#[test]
fn full_s2_expert_scalar_and_fixed_bank_abi() {
    for (operation, q, scales, out, name) in [
        (
            Operation::MtpS2GateUpFull,
            2720,
            320,
            5120,
            c"leleka_mtp_s2_gate_up_full",
        ),
        (
            Operation::MtpS2DownFull,
            680,
            80,
            10240,
            c"leleka_mtp_s2_down_full",
        ),
    ] {
        for expert in [0, 257, 511] {
            let layout = mtp_s2_full_layout(operation, expert).unwrap();
            assert_eq!(layout.bytes[..4], [707_788_800, q, scales, out]);
            assert_eq!(layout.align[..4], [8, 4, 4, 4]);
            assert_eq!(
                (layout.count, layout.outputs, layout.grid, layout.block),
                (4, 8, 40, 256)
            );
            assert_eq!(
                (layout.grid_y, layout.grid_z, layout.shared_bytes),
                (1, 1, 0)
            );
            assert_eq!(layout.integer, Some((expert, 1)));
            assert_eq!(operation.entry(), name);
            let handles = [11, 22, 33, 44, 0, 0, 0, 0, 0].map(ffi::BufferHandle::synthetic);
            let mut args = Arguments::with_layout(operation, layout, handles, 0.0);
            let table = args.parameters();
            // SAFETY: these initialized raw-owned scalar fields are live;
            // the pointer table is inspected only before driver execution.
            unsafe {
                assert_eq!(*(*table).cast::<u64>(), 11);
                assert_eq!(*(*table.add(1)).cast::<u32>(), expert);
                for (i, value) in [22u64, 33, 44].into_iter().enumerate() {
                    assert_eq!(*(*table.add(i + 2)).cast::<u64>(), value);
                }
                assert!((*table.add(5)).is_null());
            }
        }
        for expert in [512, u32::MAX] {
            assert!(matches!(
                mtp_s2_full_layout(operation, expert),
                Err(Error::InvalidQwenShape)
            ));
        }
    }
}

#[test]
fn mtp_new_nine_pointer_owner_and_scaled_packets() {
    for (operation, count) in [
        (Operation::MtpGrMlpDown, 9),
        (Operation::MtpGrMlpUp, 9),
        (Operation::MtpS2GateUp, 5),
        (Operation::MtpQuant2560, 3),
        (Operation::MtpQuant640, 3),
    ] {
        let asset = asset(operation).unwrap();
        asset.validate(operation).unwrap();
        let layout = operation.layout();
        assert_eq!(layout.count, count);
        let handles =
            std::array::from_fn(|i| ffi::BufferHandle::synthetic((i as u64 + 1) * 0x1000000));
        let owner = Arguments::with_layout(operation, layout, handles, 0.0);
        let mut moved = std::hint::black_box(vec![owner]).pop().unwrap();
        let table = moved.parameters();
        // SAFETY: every pointer belongs to the same live, immovable storage.
        unsafe {
            for (i, handle) in handles.iter().enumerate().take(count) {
                assert_eq!(*(*table.add(i)).cast::<u64>(), handle.qwen_address());
            }
            assert!((*table.add(count)).is_null());
        }
    }
    assert_eq!(
        &Operation::MtpQuant2560.layout().bytes[..3],
        &[10240, 2720, 320]
    );
    assert_eq!(
        &Operation::MtpQuant640.layout().bytes[..3],
        &[2560, 680, 80]
    );
    assert_eq!(Operation::MtpGrMlpDown.layout().outputs, 0b111000000);
    assert_eq!(Operation::MtpGrMlpUp.layout().outputs, 0b110000000);
}
use super::*;

#[test]
fn gr_saturation_asset_requires_exact_independent_qualification_and_bytes() {
    assert_eq!(
        sha256(include_bytes!("../offline_gr_kernel.cu")),
        GR_RECEIPT.source_sha256
    );
    for operation in [
        Operation::Norm,
        Operation::DownSilu,
        Operation::LayerGate,
        Operation::FinalGate,
        Operation::InjectResidual,
    ] {
        let admitted = asset(operation).expect("independently reviewed GR asset");
        assert_eq!(admitted.validate(operation), Ok(()));
        assert_eq!(admitted.receipt, GR_RECEIPT);
        let mut bad = GR_RECEIPT;
        bad.ptx_sha256[0] ^= 1;
        let corrupted = Asset {
            operation,
            ptx: admitted.ptx,
            receipt: bad,
            pin: bad,
        };
        assert_eq!(
            corrupted.validate(operation),
            Err(Error::UnsupportedQwenOperation)
        );
    }
}

#[test]
fn kar_ple_qualified_receipt_matches_frozen_source_and_ptx() {
    assert_eq!(
        sha256(include_bytes!("../offline_kar_ple_kernel.cu")),
        KAR_PLE_RECEIPT.source_sha256
    );
    assert_eq!(
        sha256(include_bytes!("../kar_ple_fixed.ptx")),
        KAR_PLE_RECEIPT.ptx_sha256
    );
    assert_eq!(
        KAR_PLE_RECEIPT.qualification_receipt,
        "STRA161 SDET7ca247af-161d-4215-9128-f4ba19018b7b; GPUbb8d133b-2286-4b59-8ab0-876c2ca03321; DEV2df2eb3d-7d75-43a4-8019-7583921daf0d"
    );
    for op in [Operation::KarPleScatter, Operation::KarPleDecode] {
        let admitted = asset(op).unwrap();
        assert_eq!(admitted.receipt, KAR_PLE_RECEIPT);
        admitted.validate(op).unwrap();
        assert!(
            std::str::from_utf8(admitted.ptx)
                .unwrap()
                .contains(op.entry().to_str().unwrap())
        );
    }
}

#[test]
fn kar_ple_fixed_abi_and_boundary_refusals() {
    for (op, value, entry, bytes, align, outputs, grid, block, scalar_index) in [
        (
            Operation::KarPleScatter,
            16,
            c"leleka_kar_ple_scatter",
            vec![67_108_864, 896],
            vec![1, 4],
            1,
            16,
            64,
            2,
        ),
        (
            Operation::KarPleDecode,
            65_535,
            c"leleka_kar_ple_decode",
            vec![67_108_864, 64, 524_280, 10_240],
            vec![1, 4, 2, 4],
            8,
            16,
            256,
            4,
        ),
    ] {
        let layout = kar_ple_layout(op, value).unwrap();
        assert_eq!(op.entry(), entry);
        assert_eq!(&layout.bytes[..layout.count], bytes);
        assert_eq!(&layout.align[..layout.count], align);
        assert_eq!(
            (layout.outputs, layout.grid, layout.block),
            (outputs, grid, block)
        );
        assert_eq!(
            (
                layout.grid_y,
                layout.grid_z,
                layout.block_y,
                layout.shared_bytes
            ),
            (1, 1, 1, 0)
        );
        assert_eq!(layout.integer, Some((value, scalar_index)));
        asset(op)
            .expect("qualified fixed KAR entry")
            .validate(op)
            .unwrap();
        let addresses = [101u64, 202, 303, 404, 505, 606, 707, 808, 0];
        let args = Arguments::with_layout(
            op,
            layout,
            addresses.map(ffi::BufferHandle::synthetic),
            0.0,
        );
        let mut moved = std::hint::black_box(args);
        let table = moved.parameters();
        // SAFETY: the private raw-owned table is live, and this frozen ABI
        // contains exactly its buffer addresses followed by one u32.
        unsafe {
            for (i, address) in addresses.iter().enumerate().take(layout.count) {
                assert_eq!(*(*table.add(i)).cast::<u64>(), *address);
            }
            assert_eq!(*(*table.add(scalar_index)).cast::<u32>(), value);
            assert!((*table.add(scalar_index + 1)).is_null());
        }
    }
    for (op, maximum) in [
        (Operation::KarPleScatter, 16),
        (Operation::KarPleDecode, 65_535),
    ] {
        assert!(kar_ple_layout(op, 1).is_ok());
        assert!(kar_ple_layout(op, maximum).is_ok());
        for invalid in [0, maximum + 1, u32::MAX] {
            assert!(matches!(
                kar_ple_layout(op, invalid),
                Err(Error::InvalidQwenShape)
            ));
        }
    }
    assert!(matches!(
        kar_ple_layout(Operation::Norm, 1),
        Err(Error::InvalidQwenShape)
    ));
}
#[test]
fn qsa_new_literal_abi_scalar_order_and_geometry() {
    // Independently frozen producer ABI, STRA-172 AD10; no candidate PTX.
    for (operation, entry, bytes, outputs, grid, grid_y, shared, index) in [
        (
            Operation::QsaSplit,
            c"leleka_qsa_split_q_gate",
            vec![49152, 24576, 24576],
            6,
            24,
            1,
            0,
            None,
        ),
        (
            Operation::QsaNormQ,
            c"leleka_qsa_norm_q",
            vec![24576, 1024, 24576],
            4,
            24,
            1,
            0,
            None,
        ),
        (
            Operation::QsaNormK,
            c"leleka_qsa_norm_k",
            vec![2048, 1024, 2048],
            4,
            2,
            1,
            0,
            None,
        ),
        (
            Operation::QsaNormIndexQ,
            c"leleka_qsa_norm_index_q",
            vec![2048, 512, 2048],
            4,
            4,
            1,
            0,
            None,
        ),
        (
            Operation::QsaRopeQ,
            c"leleka_qsa_rope_q",
            vec![24576, 24576],
            2,
            1,
            24,
            0,
            Some(1),
        ),
        (
            Operation::QsaRopeK,
            c"leleka_qsa_rope_k",
            vec![2048, 2048],
            2,
            1,
            2,
            0,
            Some(1),
        ),
        (
            Operation::QsaRopeIndexQ,
            c"leleka_qsa_rope_index_q",
            vec![2048, 2048],
            2,
            1,
            4,
            0,
            Some(1),
        ),
        (
            Operation::QsaIndexAppend,
            c"leleka_qsa_index_append",
            vec![512, 512, 2048, 2560],
            8,
            1,
            1,
            0,
            Some(4),
        ),
        (
            Operation::QsaPackKv,
            c"leleka_qsa_pack_kv",
            vec![2048, 2048, 1024, 1024],
            12,
            2,
            1,
            0,
            None,
        ),
        (
            Operation::QsaBlockScores,
            c"leleka_qsa_block_scores",
            vec![1024, 512, 2048, 8],
            8,
            256,
            1,
            0,
            Some(4),
        ),
        (
            Operation::QsaBlockTopk,
            c"leleka_qsa_block_topk",
            vec![8, 8204],
            2,
            1,
            1,
            0,
            Some(2),
        ),
        (
            Operation::QsaAttend,
            c"leleka_qsa_attend",
            vec![24576, 3072, 3072, 24576],
            8,
            24,
            1,
            8332,
            Some(4),
        ),
        (
            Operation::QsaGate,
            c"leleka_qsa_gate_f32",
            vec![24576, 24576, 24576],
            4,
            24,
            1,
            0,
            None,
        ),
    ] {
        let layout = qsa_layout(operation, 3).unwrap();
        assert_eq!(operation.entry(), entry);
        assert_eq!(&layout.bytes[..layout.count], bytes);
        assert_eq!(
            (
                layout.outputs,
                layout.grid,
                layout.grid_y,
                layout.grid_z,
                layout.block,
                layout.block_y,
                layout.shared_bytes
            ),
            (outputs, grid, grid_y, 1, 256, 1, shared)
        );
        assert_eq!(layout.integer, index.map(|i| (3, i)));
        asset(operation)
            .expect("qualified fixed QSA asset")
            .validate(operation)
            .unwrap();
        let addresses = [101, 202, 303, 404, 505, 606, 707, 808, 0];
        let handles = addresses.map(ffi::BufferHandle::synthetic);
        let arguments = Arguments::with_layout(operation, layout, handles, 0.0);
        // Move the raw allocation owner, then read its initialized fields;
        // no Box ownership/reborrow is introduced after pointer formation.
        let mut moved = std::hint::black_box(arguments);
        let table = moved.parameters();
        // SAFETY: table points into one live raw-owned allocation, exact
        // parameter types/order are the independent frozen ABI above.
        unsafe {
            for (i, address) in addresses.iter().take(bytes.len()).enumerate() {
                let slot = i + usize::from(index.is_some_and(|j| j <= i));
                assert_eq!(*(*table.add(slot)).cast::<u64>(), *address);
            }
            if let Some(i) = index {
                assert_eq!(*(*table.add(i)).cast::<u32>(), 3);
            }
            assert!((*table.add(bytes.len() + usize::from(index.is_some()))).is_null());
        }
        for (i, alignment) in layout.align.iter().take(layout.count).enumerate() {
            let packed = (operation == Operation::QsaPackKv && i >= 2)
                || (operation == Operation::QsaAttend && (i == 1 || i == 2));
            assert_eq!(*alignment, if packed { 2 } else { 4 });
        }
    }
    assert_eq!(OPERATIONS.len(), 58);
    for operation in OPERATIONS.into_iter().filter(|op| {
        !QSA_OPERATIONS.contains(op)
            && !matches!(
                op,
                Operation::KarPleScatter
                    | Operation::KarPleDecode
                    | Operation::MtpDenseChunk
                    | Operation::MtpDenseMerge
                    | Operation::MtpS2GateUpFull
                    | Operation::MtpS2DownFull
            )
    }) {
        let old = operation.layout();
        assert_eq!((old.grid_y, old.shared_bytes, old.integer), (1, 0, None));
    }
}

#[test]
fn qsa_new_position_block_boundaries_and_attention_width_refusals() {
    // Literal causal/block boundaries, including one past the context.
    for (position, pooled, scores) in [
        (0, 512, 4),
        (2, 512, 4),
        (3, 1024, 8),
        (4, 1024, 8),
        (2047, 262656, 2052),
        (262143, 33554944, 262148),
        // the lifted context ceiling: 131073 pooled rows of 512 bytes, 4 score bytes each
        (262144, 33554944, 262148),
        (524287, 67109376, 524292),
    ] {
        let score = qsa_layout(Operation::QsaBlockScores, position).unwrap();
        assert_eq!((score.bytes[0], score.bytes[3]), (pooled, scores));
        let ids = qsa_layout(Operation::QsaBlockTopk, position).unwrap();
        assert_eq!((ids.bytes[0], ids.bytes[1]), (scores, 8204));
        assert_eq!(score.integer, Some((position, 4)));
    }
    for operation in QSA_OPERATIONS
        .into_iter()
        .filter(|op| *op != Operation::QsaAttend)
    {
        assert!(qsa_layout(operation, 262143).is_ok());
        assert!(qsa_layout(operation, 262144).is_ok());
        assert!(qsa_layout(operation, crate::MAX_CONTEXT_CELLS as u32 - 1).is_ok());
        for position in [crate::MAX_CONTEXT_CELLS as u32, u32::MAX] {
            assert!(matches!(
                qsa_layout(operation, position),
                Err(Error::InvalidQwenShape)
            ));
        }
    }
    for (width, extent) in [(1, 1024), (2051, 2100224)] {
        let layout = qsa_layout(Operation::QsaAttend, width).unwrap();
        assert_eq!((layout.bytes[1], layout.bytes[2]), (extent, extent));
        assert_eq!(layout.integer, Some((width, 4)));
    }
    for width in [0, 2052, u32::MAX] {
        assert!(matches!(
            qsa_layout(Operation::QsaAttend, width),
            Err(Error::InvalidQwenShape)
        ));
    }
    assert!(matches!(
        qsa_layout(Operation::Norm, 0),
        Err(Error::InvalidQwenShape)
    ));
}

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
#[test]
fn mtp_new_qualified_assets_and_fixed_dense_scalar_abi() {
    for operation in [
        Operation::MtpEmbeddingNorm,
        Operation::MtpHiddenNorm,
        Operation::MtpBroadcast,
        Operation::MtpDenseChunk,
        Operation::MtpDenseMerge,
    ] {
        let asset = asset(operation).unwrap();
        asset.validate(operation).unwrap();
        // A caller who modifies both the metadata and its duplicate pin
        // still cannot admit different executable bytes.
        let mut forged = Asset {
            operation,
            ptx: asset.ptx,
            receipt: asset.receipt,
            pin: asset.pin,
        };
        forged.receipt.ptx_sha256[0] ^= 1;
        forged.pin = forged.receipt;
        assert_eq!(
            forged.validate(operation),
            Err(Error::UnsupportedQwenOperation)
        );
    }
    for (position, width, chunks) in [
        (0, 1, 1),
        (63, 64, 1),
        (64, 65, 2),
        (32767, 32768, 512),
        (262143, 32768, 512),
    ] {
        let layout = mtp_dense_layout(Operation::MtpDenseChunk, position).unwrap();
        assert_eq!(
            (layout.rows, layout.columns, layout.grid, layout.grid_y),
            (width, chunks, chunks, 2)
        );
        assert_eq!(
            (layout.bytes[1], layout.bytes[3], layout.bytes[4]),
            (
                width as usize * 1024,
                chunks as usize * 24576,
                chunks as usize * 96
            )
        );
        let handles = [11, 22, 33, 44, 55, 66, 77, 88, 0].map(ffi::BufferHandle::synthetic);
        let owner = Arguments::with_layout(Operation::MtpDenseChunk, layout, handles, 0.0);
        let mut moved = std::hint::black_box(vec![owner]).pop().unwrap();
        let table = moved.parameters();
        // SAFETY: exact initialized fields in one live stable ABI owner.
        unsafe {
            for (i, address) in [11u64, 22, 33, 44, 55, 66].iter().enumerate() {
                assert_eq!(*(*table.add(i)).cast::<u64>(), *address);
            }
            assert_eq!(*(*table.add(6)).cast::<u32>(), width);
            assert_eq!(*(*table.add(7)).cast::<u32>(), chunks);
            assert!((*table.add(8)).is_null());
        }
        let merge = mtp_dense_layout(Operation::MtpDenseMerge, position).unwrap();
        assert_eq!(merge.integer, Some((chunks, 4)));
        assert_eq!((merge.grid, merge.block, merge.outputs), (24, 256, 8));
    }
    for position in [crate::MAX_CONTEXT_CELLS as u32, u32::MAX] {
        assert_eq!(
            mtp_dense_layout(Operation::MtpDenseChunk, position).err(),
            Some(Error::InvalidQwenShape)
        );
    }
    assert_eq!(
        mtp_dense_layout(Operation::Norm, 0).err(),
        Some(Error::InvalidQwenShape)
    );
}
