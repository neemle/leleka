//! Moved out of the parent module by STRA-338: fn mtp_s2_full_layout, fn mtp_extended_layout, fn mtp_input_layout, fn mtp_dense_layout.

#[allow(unused_imports)]
use super::*;


pub(in super::super) fn mtp_s2_full_layout(operation: Operation, expert: u32) -> Result<Layout> {
    if expert >= 512 {
        return Err(Error::InvalidQwenShape);
    }
    // Last blob/plane/tile endpoint is bounded by the exact original bank.
    let end = (expert as usize)
        .checked_mul(1_382_400)
        .and_then(|base| base.checked_add(1_382_400))
        .ok_or(Error::InvalidQwenShape)?;
    if end > 707_788_800 {
        return Err(Error::InvalidQwenShape);
    }
    let (q, scales, out) = match operation {
        Operation::MtpS2GateUpFull => (2720, 320, 5120),
        Operation::MtpS2DownFull => (680, 80, 10240),
        _ => return Err(Error::InvalidQwenShape),
    };
    Ok(Layout {
        bytes: [707_788_800, q, scales, out, 0, 0, 0, 0, 0],
        align: [8, 4, 4, 4, 1, 1, 1, 1, 1],
        count: 4,
        outputs: 8,
        rows: 2560,
        columns: 1,
        grid: 40,
        grid_y: 1,
        grid_z: 1,
        shared_bytes: 0,
        integer: Some((expert, 1)),
        block: 256,
        block_y: 1,
        projection: false,
    })
}

pub(super) fn mtp_extended_layout(operation: Operation) -> Option<Layout> {
    let (bytes, align, count, outputs, grid, block) = match operation {
        Operation::MtpGrAttentionDown => (
            [40960, 40960, 6553600, 81920, 1280, 16, 16, 0, 0],
            [16, 16, 16, 16, 16, 4, 4, 1, 1],
            7,
            112,
            41,
            256,
        ),
        Operation::MtpGrAttentionUp => (
            [40960, 40960, 6553600, 1280, 16, 10240, 0, 0, 0],
            [16, 16, 16, 16, 4, 16, 1, 1, 1],
            6,
            32,
            80,
            256,
        ),
        Operation::MtpGrMlpDown => (
            [40960, 10240, 16, 40960, 6553600, 81920, 1280, 16, 16],
            [16, 16, 4, 16, 16, 16, 16, 4, 4],
            9,
            448,
            41,
            256,
        ),
        Operation::MtpGrMlpUp => (
            [40960, 10240, 16, 40960, 6553600, 1280, 16, 40960, 10240],
            [16, 16, 4, 16, 16, 16, 4, 16, 16],
            9,
            384,
            80,
            256,
        ),
        Operation::MtpQuant2560 => (
            [10240, 2720, 320, 0, 0, 0, 0, 0, 0],
            [4, 4, 4, 1, 1, 1, 1, 1, 1],
            3,
            6,
            1,
            128,
        ),
        Operation::MtpQuant640 => (
            [2560, 680, 80, 0, 0, 0, 0, 0, 0],
            [4, 4, 4, 1, 1, 1, 1, 1, 1],
            3,
            6,
            1,
            128,
        ),
        Operation::MtpS2GateUp => (
            [20480, 2560, 2720, 320, 128, 0, 0, 0, 0],
            [8, 2, 4, 4, 4, 1, 1, 1, 1],
            5,
            16,
            1,
            256,
        ),
        Operation::MtpS2Down => (
            [10240, 1280, 680, 80, 256, 0, 0, 0, 0],
            [8, 2, 4, 4, 4, 1, 1, 1, 1],
            5,
            16,
            1,
            256,
        ),
        Operation::MtpS2Swiglu => (
            [5120, 2560, 0, 0, 0, 0, 0, 0, 0],
            [4, 4, 1, 1, 1, 1, 1, 1, 1],
            2,
            2,
            3,
            256,
        ),
        _ => return None,
    };
    Some(Layout {
        bytes,
        align,
        count,
        outputs,
        rows: 2560,
        columns: 4,
        grid,
        grid_y: 1,
        grid_z: 1,
        shared_bytes: 0,
        integer: None,
        block,
        block_y: 1,
        projection: false,
    })
}
pub(super) fn mtp_input_layout(operation: Operation) -> Option<Layout> {
    let (bytes, count, rows, columns, grid, block) = match operation {
        Operation::MtpEmbeddingNorm => {
            ([10240, 10240, 10240, 0, 0, 0, 0, 0, 0], 3, 1, 2560, 1, 1024)
        }
        Operation::MtpHiddenNorm => (
            [40960, 40960, 40960, 0, 0, 0, 0, 0, 0],
            3,
            1,
            10240,
            1,
            1024,
        ),
        Operation::MtpBroadcast => (
            [40960, 10240, 40960, 0, 0, 0, 0, 0, 0],
            3,
            10240,
            2560,
            40,
            256,
        ),
        _ => return None,
    };
    Some(Layout {
        bytes,
        align: [4; 9],
        count,
        outputs: 4,
        rows,
        columns,
        grid,
        grid_y: 1,
        grid_z: 1,
        shared_bytes: 0,
        integer: None,
        block,
        block_y: 1,
        projection: false,
    })
}

/// Position derives the entire causal window and launch geometry. The caller
/// supplies only exact contiguous ascending cell-major FP16 K/V buffers.
pub(in super::super) fn mtp_dense_layout(operation: Operation, position: u32) -> Result<Layout> {
    if position >= crate::MAX_CONTEXT_CELLS as u32 {
        return Err(Error::InvalidQwenShape);
    }
    let width = (position + 1).min(32768);
    let chunks = width.div_ceil(64);
    let acc = chunks as usize * 24 * 256 * 4;
    let scalar = chunks as usize * 24 * 4;
    let (bytes, align, count, outputs, grid, grid_y, integer) = match operation {
        Operation::MtpDenseChunk => (
            [
                24576,
                width as usize * 1024,
                width as usize * 1024,
                acc,
                scalar,
                scalar,
                0,
                0,
                0,
            ],
            [16, 16, 16, 4, 4, 4, 1, 1, 0],
            6,
            56,
            chunks,
            2,
            None,
        ),
        Operation::MtpDenseMerge => (
            [acc, scalar, scalar, 24576, 0, 0, 0, 0, 0],
            [4, 4, 4, 4, 1, 1, 1, 1, 0],
            4,
            8,
            24,
            1,
            Some((chunks, 4)),
        ),
        _ => return Err(Error::InvalidQwenShape),
    };
    Ok(Layout {
        bytes,
        align,
        count,
        outputs,
        rows: width,
        columns: chunks,
        grid,
        grid_y,
        grid_z: 1,
        shared_bytes: 0,
        integer,
        block: 256,
        block_y: 1,
        projection: false,
    })
}
