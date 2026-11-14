//! Tests of `tests` by topic: full_s2_expert_scalar_and_fixed_bank_abi,
//! mtp_new_nine_pointer_owner_and_scaled_packets,
//! gr_saturation_asset_requires_exact_independent_qualification_and_bytes,
//! kar_ple_qualified_receipt_matches_frozen_source_and_ptx ....

use super::{
    Arguments, Asset, Error, GR_RECEIPT, KAR_PLE_RECEIPT, Layout, Operation, asset, ffi, kar_ple_layout,
    mtp_s2_full_layout, sha256,
};

#[test]
fn full_s2_expert_scalar_and_fixed_bank_abi() {
    for (operation, q, scales, out, name) in [
        (Operation::MtpS2GateUpFull, 2720, 320, 5120, c"leleka_mtp_s2_gate_up_full"),
        (Operation::MtpS2DownFull, 680, 80, 10240, c"leleka_mtp_s2_down_full"),
    ] {
        for expert in [0, 257, 511] {
            let layout = mtp_s2_full_layout(operation, expert).unwrap();
            assert_full_s2_layout(&layout, [q, scales, out]);
            assert_eq!(layout.integer, Some((expert, 1)));
            assert_eq!(operation.entry(), name);
            assert_full_s2_parameter_table(operation, layout, expert);
        }
        for expert in [512, u32::MAX] {
            assert!(matches!(mtp_s2_full_layout(operation, expert), Err(Error::InvalidQwenShape)));
        }
    }
}

fn assert_full_s2_layout(layout: &Layout, [q, scales, out]: [usize; 3]) {
    assert_eq!(layout.bytes[..4], [707_788_800, q, scales, out]);
    assert_eq!(layout.align[..4], [8, 4, 4, 4]);
    assert_eq!((layout.count, layout.outputs, layout.grid, layout.block), (4, 8, 40, 256));
    assert_eq!((layout.grid_y, layout.grid_z, layout.shared_bytes), (1, 1, 0));
}

fn assert_full_s2_parameter_table(operation: Operation, layout: Layout, expert: u32) {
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
        let handles = std::array::from_fn(|i| ffi::BufferHandle::synthetic((i as u64 + 1) * 0x1000000));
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
    assert_eq!(&Operation::MtpQuant2560.layout().bytes[..3], &[10240, 2720, 320]);
    assert_eq!(&Operation::MtpQuant640.layout().bytes[..3], &[2560, 680, 80]);
    assert_eq!(Operation::MtpGrMlpDown.layout().outputs, 0b111000000);
    assert_eq!(Operation::MtpGrMlpUp.layout().outputs, 0b110000000);
}

#[test]
fn gr_saturation_asset_requires_exact_independent_qualification_and_bytes() {
    assert_eq!(sha256(include_bytes!("../../offline_gr_kernel.cu")), GR_RECEIPT.source_sha256);
    for operation in
        [Operation::Norm, Operation::DownSilu, Operation::LayerGate, Operation::FinalGate, Operation::InjectResidual]
    {
        let admitted = asset(operation).expect("independently reviewed GR asset");
        assert_eq!(admitted.validate(operation), Ok(()));
        assert_eq!(admitted.receipt, GR_RECEIPT);
        let mut bad = GR_RECEIPT;
        bad.ptx_sha256[0] ^= 1;
        let corrupted = Asset { operation, ptx: admitted.ptx, receipt: bad, pin: bad };
        assert_eq!(corrupted.validate(operation), Err(Error::UnsupportedQwenOperation));
    }
}

#[test]
fn kar_ple_qualified_receipt_matches_frozen_source_and_ptx() {
    assert_eq!(sha256(include_bytes!("../../offline_kar_ple_kernel.cu")), KAR_PLE_RECEIPT.source_sha256);
    assert_eq!(sha256(include_bytes!("../../kar_ple_fixed.ptx")), KAR_PLE_RECEIPT.ptx_sha256);
    assert_eq!(
        KAR_PLE_RECEIPT.qualification_receipt,
        "STRA161 SDET7ca247af-161d-4215-9128-f4ba19018b7b; GPUbb8d133b-2286-4b59-8ab0-876c2ca03321; \
         DEV2df2eb3d-7d75-43a4-8019-7583921daf0d"
    );
    for op in [Operation::KarPleScatter, Operation::KarPleDecode] {
        let admitted = asset(op).unwrap();
        assert_eq!(admitted.receipt, KAR_PLE_RECEIPT);
        admitted.validate(op).unwrap();
        assert!(std::str::from_utf8(admitted.ptx).unwrap().contains(op.entry().to_str().unwrap()));
    }
}

/// One frozen KAR PLE entry: operation, scalar value, entry name, ABI sizes, alignments and geometry.
struct KarPleCase {
    op: Operation,
    value: u32,
    entry: &'static std::ffi::CStr,
    bytes: &'static [usize],
    align: &'static [u64],
    geometry: (u16, u32, u32),
    scalar_index: usize,
}

const KAR_PLE_CASES: [KarPleCase; 2] = [
    KarPleCase {
        op: Operation::KarPleScatter,
        value: 16,
        entry: c"leleka_kar_ple_scatter",
        bytes: &[67_108_864, 896],
        align: &[1, 4],
        geometry: (1, 16, 64),
        scalar_index: 2,
    },
    KarPleCase {
        op: Operation::KarPleDecode,
        value: 65_535,
        entry: c"leleka_kar_ple_decode",
        bytes: &[67_108_864, 64, 524_280, 10_240],
        align: &[1, 4, 2, 4],
        geometry: (8, 16, 256),
        scalar_index: 4,
    },
];

fn assert_kar_ple_layout(case: &KarPleCase, layout: &Layout) {
    assert_eq!(case.op.entry(), case.entry);
    assert_eq!(&layout.bytes[..layout.count], case.bytes);
    assert_eq!(&layout.align[..layout.count], case.align);
    let (outputs, grid, block) = case.geometry;
    assert_eq!((layout.outputs, layout.grid, layout.block), (outputs, grid, block));
    assert_eq!((layout.grid_y, layout.grid_z, layout.block_y, layout.shared_bytes), (1, 1, 1, 0));
    assert_eq!(layout.integer, Some((case.value, case.scalar_index)));
    asset(case.op).expect("qualified fixed KAR entry").validate(case.op).unwrap();
}

fn assert_kar_ple_parameter_table(case: &KarPleCase, layout: Layout) {
    let addresses = [101u64, 202, 303, 404, 505, 606, 707, 808, 0];
    let args = Arguments::with_layout(case.op, layout, addresses.map(ffi::BufferHandle::synthetic), 0.0);
    let mut moved = std::hint::black_box(args);
    let table = moved.parameters();
    // SAFETY: the private raw-owned table is live, and this frozen ABI
    // contains exactly its buffer addresses followed by one u32.
    unsafe {
        for (i, address) in addresses.iter().enumerate().take(layout.count) {
            assert_eq!(*(*table.add(i)).cast::<u64>(), *address);
        }
        assert_eq!(*(*table.add(case.scalar_index)).cast::<u32>(), case.value);
        assert!((*table.add(case.scalar_index + 1)).is_null());
    }
}

#[test]
fn kar_ple_fixed_abi_and_boundary_refusals() {
    for case in &KAR_PLE_CASES {
        let layout = kar_ple_layout(case.op, case.value).unwrap();
        assert_kar_ple_layout(case, &layout);
        assert_kar_ple_parameter_table(case, layout);
    }
    for (op, maximum) in [(Operation::KarPleScatter, 16), (Operation::KarPleDecode, 65_535)] {
        assert!(kar_ple_layout(op, 1).is_ok());
        assert!(kar_ple_layout(op, maximum).is_ok());
        for invalid in [0, maximum + 1, u32::MAX] {
            assert!(matches!(kar_ple_layout(op, invalid), Err(Error::InvalidQwenShape)));
        }
    }
    assert!(matches!(kar_ple_layout(Operation::Norm, 1), Err(Error::InvalidQwenShape)));
}
