//! Moved out of the parent module by STRA-338: fn qsa_layout, fn ple_layout, fn moe_layout, fn gdn_layout.

#[allow(unused_imports)]
use super::*;


/// Closed source-defined QSA extents. Position and selected width are the only
/// semantic scalars; native index/launch calculations never come from callers.
pub(in super::super) fn qsa_layout(operation: Operation, value: u32) -> Result<Layout> {
    if !QSA_OPERATIONS.contains(&operation) {
        return Err(Error::InvalidQwenShape);
    }
    if operation == Operation::QsaAttend {
        if !(1..=2051).contains(&value) {
            return Err(Error::InvalidQwenShape);
        }
    } else if value >= crate::MAX_CONTEXT_CELLS as u32 {
        return Err(Error::InvalidQwenShape);
    }
    let rows = value.checked_add(1).ok_or(Error::InvalidQwenShape)? / 4 + 1;
    let pooled = usize::try_from(rows)
        .ok()
        .and_then(|n| n.checked_mul(512))
        .ok_or(Error::InvalidQwenShape)?;
    let scores = usize::try_from(rows)
        .ok()
        .and_then(|n| n.checked_mul(4))
        .ok_or(Error::InvalidQwenShape)?;
    let packed = usize::try_from(value)
        .ok()
        .and_then(|n| n.checked_mul(1024))
        .ok_or(Error::InvalidQwenShape)?;
    let (bytes, count, outputs, grid, grid_y, integer) = match operation {
        Operation::QsaSplit => ([49152, 24576, 24576, 0, 0, 0, 0, 0, 0], 3, 6, 24, 1, None),
        Operation::QsaNormQ => ([24576, 1024, 24576, 0, 0, 0, 0, 0, 0], 3, 4, 24, 1, None),
        Operation::QsaNormK => ([2048, 1024, 2048, 0, 0, 0, 0, 0, 0], 3, 4, 2, 1, None),
        Operation::QsaNormIndexQ => ([2048, 512, 2048, 0, 0, 0, 0, 0, 0], 3, 4, 4, 1, None),
        Operation::QsaRopeQ => (
            [24576, 24576, 0, 0, 0, 0, 0, 0, 0],
            2,
            2,
            1,
            24,
            Some((value, 1)),
        ),
        Operation::QsaRopeK => (
            [2048, 2048, 0, 0, 0, 0, 0, 0, 0],
            2,
            2,
            1,
            2,
            Some((value, 1)),
        ),
        Operation::QsaRopeIndexQ => (
            [2048, 2048, 0, 0, 0, 0, 0, 0, 0],
            2,
            2,
            1,
            4,
            Some((value, 1)),
        ),
        Operation::QsaIndexAppend => (
            [512, 512, 2048, 2560, 0, 0, 0, 0, 0],
            4,
            8,
            1,
            1,
            Some((value, 4)),
        ),
        Operation::QsaPackKv => ([2048, 2048, 1024, 1024, 0, 0, 0, 0, 0], 4, 12, 2, 1, None),
        Operation::QsaBlockScores => (
            [pooled, 512, 2048, scores, 0, 0, 0, 0, 0],
            4,
            8,
            256,
            1,
            Some((value, 4)),
        ),
        Operation::QsaBlockTopk => (
            [scores, 8204, 0, 0, 0, 0, 0, 0, 0],
            2,
            2,
            1,
            1,
            Some((value, 2)),
        ),
        Operation::QsaAttend => (
            [24576, packed, packed, 24576, 0, 0, 0, 0, 0],
            4,
            8,
            24,
            1,
            Some((value, 4)),
        ),
        Operation::QsaGate => ([24576, 24576, 24576, 0, 0, 0, 0, 0, 0], 3, 4, 24, 1, None),
        _ => return Err(Error::InvalidQwenShape),
    };
    let mut align = [4; 9];
    match operation {
        Operation::QsaPackKv => {
            align[2] = 2;
            align[3] = 2;
        }
        Operation::QsaAttend => {
            align[1] = 2;
            align[2] = 2;
        }
        _ => (),
    }
    Ok(Layout {
        bytes,
        align,
        count,
        outputs,
        rows: 24,
        columns: 256,
        grid,
        grid_y,
        grid_z: 1,
        block: 256,
        block_y: 1,
        projection: false,
        integer,
        shared_bytes: if operation == Operation::QsaAttend {
            8332
        } else {
            0
        },
    })
}

pub(super) fn ple_layout(operation: Operation) -> Option<Layout> {
    let (bytes, count, outputs, grid) = match operation {
        Operation::PleValue => ([10240, 327680, 256, 0, 0, 0, 0, 0, 0], 3, 4, 1),
        Operation::PleValueFull => ([10240, 13107200, 10240, 0, 0, 0, 0, 0, 0], 3, 4, 40),
        Operation::PleNorm => ([40960, 40960, 40960, 0, 0, 0, 0, 0, 0], 3, 4, 4),
        Operation::PleGate => ([40960, 40960, 16, 0, 0, 0, 0, 0, 0], 3, 4, 4),
        Operation::PleBroadcast => ([10240, 16, 40960, 0, 0, 0, 0, 0, 0], 3, 4, 40),
        Operation::PleConv => ([368640, 40960, 81920, 40960, 368640, 0, 0, 0, 0], 5, 24, 40),
        Operation::PleResidual => ([40960, 40960, 40960, 40960, 0, 0, 0, 0, 0], 4, 8, 40),
        _ => return None,
    };
    let mut align = [4; 9];
    match operation {
        Operation::PleValue | Operation::PleValueFull => align[1] = 2,
        Operation::PleConv => align[2] = 2,
        _ => (),
    }
    Some(Layout {
        bytes,
        align,
        count,
        outputs,
        rows: 4,
        columns: 2560,
        grid,
        grid_y: 1,
        shared_bytes: 0,
        integer: None,
        grid_z: 1,
        block: 256,
        block_y: 1,
        projection: false,
    })
}

pub(super) fn moe_layout(operation: Operation) -> Option<Layout> {
    let (bytes, count, outputs, grid) = match operation {
        Operation::MoeSwiglu => ([2560, 2560, 2560, 0, 0, 0, 0, 0, 0], 3, 0b100, 3),
        Operation::MoeSharedScalar => ([10240, 5120, 4, 0, 0, 0, 0, 0, 0], 3, 0b100, 1),
        Operation::MoeSharedScale => ([10240, 4, 10240, 0, 0, 0, 0, 0, 0], 3, 0b100, 10),
        Operation::MoeCombine => ([102400, 40, 10240, 10240, 0, 0, 0, 0, 0], 4, 0b1000, 10),
        _ => return None,
    };
    let mut align = [4; 9];
    if operation == Operation::MoeSharedScalar {
        align[1] = 2;
    }
    Some(Layout {
        bytes,
        align,
        count,
        outputs,
        rows: 10,
        columns: 2560,
        grid,
        grid_y: 1,
        shared_bytes: 0,
        integer: None,
        grid_z: 1,
        block: 256,
        block_y: 1,
        projection: false,
    })
}

pub(super) fn gdn_layout(operation: Operation) -> Option<Layout> {
    let (bytes, count, outputs, grid, grid_z, block, block_y) = match operation {
        Operation::GdnConv => (
            [122880, 40960, 163840, 122880, 40960, 40960, 0, 0, 0],
            6,
            0b111000,
            40,
            1,
            256,
            1,
        ),
        Operation::GdnQk => ([40960, 40960, 0, 0, 0, 0, 0, 0, 0], 2, 0b10, 32, 1, 256, 1),
        Operation::GdnBeta => ([192, 192, 0, 0, 0, 0, 0, 0, 0], 2, 0b10, 1, 1, 256, 1),
        Operation::GdnGate => ([192, 192, 192, 192, 0, 0, 0, 0, 0], 4, 0b1000, 1, 1, 256, 1),
        Operation::GdnStep => (
            [3145728, 8192, 8192, 24576, 192, 192, 3145728, 24576, 0],
            8,
            0b11000000,
            48,
            32,
            32,
            4,
        ),
        Operation::GdnOutNorm => (
            [24576, 24576, 512, 24576, 0, 0, 0, 0, 0],
            4,
            0b1000,
            48,
            1,
            256,
            1,
        ),
        _ => return None,
    };
    Some(Layout {
        bytes,
        align: [4; 9],
        count,
        outputs,
        rows: 128,
        columns: 48,
        grid,
        grid_z,
        grid_y: 1,
        shared_bytes: 0,
        integer: None,
        block,
        block_y,
        projection: false,
    })
}
