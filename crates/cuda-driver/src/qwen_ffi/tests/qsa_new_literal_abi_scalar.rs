//! Tests of tests by topic (moved out of the test file by STRA-338): qsa_new_literal_abi_scalar_order_and_geometry, qsa_new_position_block_boundaries_and_attention_width_refusals.

#[allow(unused_imports)]
use super::*;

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
