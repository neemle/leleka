//! Tests of tests by topic (moved out of the test file by STRA-338):
//! mtp_new_qualified_assets_and_fixed_dense_scalar_abi.

use super::{Arguments, Asset, Error, Layout, Operation, asset, ffi, mtp_dense_layout};

fn assert_forged_pin_is_refused(operation: Operation) {
    let asset = asset(operation).unwrap();
    asset.validate(operation).unwrap();
    // A caller who modifies both the metadata and its duplicate pin
    // still cannot admit different executable bytes.
    let mut forged = Asset { operation, ptx: asset.ptx, receipt: asset.receipt, pin: asset.pin };
    forged.receipt.ptx_sha256[0] ^= 1;
    forged.pin = forged.receipt;
    assert_eq!(forged.validate(operation), Err(Error::UnsupportedQwenOperation));
}

fn assert_dense_chunk_table(layout: Layout, width: u32, chunks: u32) {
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
}

fn assert_dense_position(position: u32, width: u32, chunks: u32) {
    let layout = mtp_dense_layout(Operation::MtpDenseChunk, position).unwrap();
    assert_eq!((layout.rows, layout.columns, layout.grid, layout.grid_y), (width, chunks, chunks, 2));
    assert_eq!(
        (layout.bytes[1], layout.bytes[3], layout.bytes[4]),
        (width as usize * 1024, chunks as usize * 24576, chunks as usize * 96)
    );
    assert_dense_chunk_table(layout, width, chunks);
    let merge = mtp_dense_layout(Operation::MtpDenseMerge, position).unwrap();
    assert_eq!(merge.integer, Some((chunks, 4)));
    assert_eq!((merge.grid, merge.block, merge.outputs), (24, 256, 8));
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
        assert_forged_pin_is_refused(operation);
    }
    for (position, width, chunks) in [(0, 1, 1), (63, 64, 1), (64, 65, 2), (32767, 32768, 512), (262143, 32768, 512)] {
        assert_dense_position(position, width, chunks);
    }
    for position in [crate::MAX_CONTEXT_CELLS as u32, u32::MAX] {
        assert_eq!(mtp_dense_layout(Operation::MtpDenseChunk, position).err(), Some(Error::InvalidQwenShape));
    }
    assert_eq!(mtp_dense_layout(Operation::Norm, 0).err(), Some(Error::InvalidQwenShape));
}
