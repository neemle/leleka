//! Tests of `tests` by topic: qsa_new_literal_abi_scalar_order_and_geometry,
//! qsa_new_position_block_boundaries_and_attention_width_refusals.

use super::{Arguments, Error, Layout, OPERATIONS, Operation, QSA_OPERATIONS, asset, ffi, qsa_layout};

/// One independently frozen QSA entry: operation, entry name, ABI sizes, geometry and the scalar parameter index.
struct QsaCase {
    operation: Operation,
    entry: &'static std::ffi::CStr,
    bytes: &'static [usize],
    outputs: u16,
    grid: u32,
    grid_y: u32,
    shared: u32,
    index: Option<usize>,
}

// Independently frozen producer ABI, STRA-172 AD10; no candidate PTX.
const QSA_CASES: [QsaCase; 13] = [
    QsaCase {
        operation: Operation::QsaSplit,
        entry: c"leleka_qsa_split_q_gate",
        bytes: &[49152, 24576, 24576],
        outputs: 6,
        grid: 24,
        grid_y: 1,
        shared: 0,
        index: None,
    },
    QsaCase {
        operation: Operation::QsaNormQ,
        entry: c"leleka_qsa_norm_q",
        bytes: &[24576, 1024, 24576],
        outputs: 4,
        grid: 24,
        grid_y: 1,
        shared: 0,
        index: None,
    },
    QsaCase {
        operation: Operation::QsaNormK,
        entry: c"leleka_qsa_norm_k",
        bytes: &[2048, 1024, 2048],
        outputs: 4,
        grid: 2,
        grid_y: 1,
        shared: 0,
        index: None,
    },
    QsaCase {
        operation: Operation::QsaNormIndexQ,
        entry: c"leleka_qsa_norm_index_q",
        bytes: &[2048, 512, 2048],
        outputs: 4,
        grid: 4,
        grid_y: 1,
        shared: 0,
        index: None,
    },
    QsaCase {
        operation: Operation::QsaRopeQ,
        entry: c"leleka_qsa_rope_q",
        bytes: &[24576, 24576],
        outputs: 2,
        grid: 1,
        grid_y: 24,
        shared: 0,
        index: Some(1),
    },
    QsaCase {
        operation: Operation::QsaRopeK,
        entry: c"leleka_qsa_rope_k",
        bytes: &[2048, 2048],
        outputs: 2,
        grid: 1,
        grid_y: 2,
        shared: 0,
        index: Some(1),
    },
    QsaCase {
        operation: Operation::QsaRopeIndexQ,
        entry: c"leleka_qsa_rope_index_q",
        bytes: &[2048, 2048],
        outputs: 2,
        grid: 1,
        grid_y: 4,
        shared: 0,
        index: Some(1),
    },
    QsaCase {
        operation: Operation::QsaIndexAppend,
        entry: c"leleka_qsa_index_append",
        bytes: &[512, 512, 2048, 2560],
        outputs: 8,
        grid: 1,
        grid_y: 1,
        shared: 0,
        index: Some(4),
    },
    QsaCase {
        operation: Operation::QsaPackKv,
        entry: c"leleka_qsa_pack_kv",
        bytes: &[2048, 2048, 1024, 1024],
        outputs: 12,
        grid: 2,
        grid_y: 1,
        shared: 0,
        index: None,
    },
    QsaCase {
        operation: Operation::QsaBlockScores,
        entry: c"leleka_qsa_block_scores",
        bytes: &[1024, 512, 2048, 8],
        outputs: 8,
        grid: 256,
        grid_y: 1,
        shared: 0,
        index: Some(4),
    },
    QsaCase {
        operation: Operation::QsaBlockTopk,
        entry: c"leleka_qsa_block_topk",
        bytes: &[8, 8204],
        outputs: 2,
        grid: 1,
        grid_y: 1,
        shared: 0,
        index: Some(2),
    },
    QsaCase {
        operation: Operation::QsaAttend,
        entry: c"leleka_qsa_attend",
        bytes: &[24576, 3072, 3072, 24576],
        outputs: 8,
        grid: 24,
        grid_y: 1,
        shared: 8332,
        index: Some(4),
    },
    QsaCase {
        operation: Operation::QsaGate,
        entry: c"leleka_qsa_gate_f32",
        bytes: &[24576, 24576, 24576],
        outputs: 4,
        grid: 24,
        grid_y: 1,
        shared: 0,
        index: None,
    },
];

fn assert_qsa_layout(case: &QsaCase, layout: &Layout) {
    assert_eq!(case.operation.entry(), case.entry);
    assert_eq!(&layout.bytes[..layout.count], case.bytes);
    assert_eq!(
        (layout.outputs, layout.grid, layout.grid_y, layout.grid_z, layout.block, layout.block_y, layout.shared_bytes),
        (case.outputs, case.grid, case.grid_y, 1, 256, 1, case.shared)
    );
    assert_eq!(layout.integer, case.index.map(|i| (3, i)));
    asset(case.operation).expect("qualified fixed QSA asset").validate(case.operation).unwrap();
}

fn assert_qsa_parameter_table(case: &QsaCase, layout: Layout) {
    let (bytes, index) = (case.bytes, case.index);
    let addresses = [101, 202, 303, 404, 505, 606, 707, 808, 0];
    let handles = addresses.map(ffi::BufferHandle::synthetic);
    let arguments = Arguments::with_layout(case.operation, layout, handles, 0.0);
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
}

fn assert_qsa_alignment(operation: Operation, layout: &Layout) {
    for (i, alignment) in layout.align.iter().take(layout.count).enumerate() {
        let packed =
            (operation == Operation::QsaPackKv && i >= 2) || (operation == Operation::QsaAttend && (i == 1 || i == 2));
        assert_eq!(*alignment, if packed { 2 } else { 4 });
    }
}

fn assert_older_layouts_have_no_qsa_fields() {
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
fn qsa_new_literal_abi_scalar_order_and_geometry() {
    for case in &QSA_CASES {
        let layout = qsa_layout(case.operation, 3).unwrap();
        assert_qsa_layout(case, &layout);
        assert_qsa_parameter_table(case, layout);
        assert_qsa_alignment(case.operation, &layout);
    }
    assert_older_layouts_have_no_qsa_fields();
}

fn assert_qsa_block_boundaries() {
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
}

fn assert_qsa_position_ceiling() {
    for operation in QSA_OPERATIONS.into_iter().filter(|op| *op != Operation::QsaAttend) {
        assert!(qsa_layout(operation, 262143).is_ok());
        assert!(qsa_layout(operation, 262144).is_ok());
        assert!(qsa_layout(operation, crate::MAX_CONTEXT_CELLS as u32 - 1).is_ok());
        for position in [crate::MAX_CONTEXT_CELLS as u32, u32::MAX] {
            assert!(matches!(qsa_layout(operation, position), Err(Error::InvalidQwenShape)));
        }
    }
}

#[test]
fn qsa_new_position_block_boundaries_and_attention_width_refusals() {
    assert_qsa_block_boundaries();
    assert_qsa_position_ceiling();
    for (width, extent) in [(1, 1024), (2051, 2100224)] {
        let layout = qsa_layout(Operation::QsaAttend, width).unwrap();
        assert_eq!((layout.bytes[1], layout.bytes[2]), (extent, extent));
        assert_eq!(layout.integer, Some((width, 4)));
    }
    for width in [0, 2052, u32::MAX] {
        assert!(matches!(qsa_layout(Operation::QsaAttend, width), Err(Error::InvalidQwenShape)));
    }
    assert!(matches!(qsa_layout(Operation::Norm, 0), Err(Error::InvalidQwenShape)));
}
