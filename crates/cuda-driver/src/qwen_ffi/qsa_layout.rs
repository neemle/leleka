//! Fixed launch layouts of the QSA kernels (extents set by position or selected width) and of the PLE, MoE, GDN ones.
//! Every size and grid is a closed constant or a bounded function of one scalar, never a caller-supplied geometry.

use super::{Error, Layout, Operation, QSA_OPERATIONS, Result};

/// bytes, count, outputs, grid, grid_y and the integer scalar of a QSA launch.
type QsaGeometry = ([usize; 9], usize, u16, u32, u32, Option<(u32, usize)>);
/// Closed source-defined QSA extents. Position and selected width are the only
/// semantic scalars; native index/launch calculations never come from callers.
pub(in super::super) fn qsa_layout(operation: Operation, value: u32) -> Result<Layout> {
    check_qsa_value(operation, value)?;
    let (bytes, count, outputs, grid, grid_y, integer) = qsa_geometry(operation, value)?;
    let flat = Layout::flat(bytes, qsa_align(operation), (count, outputs), (24, 256), (grid, 256));
    let shared_bytes = if operation == Operation::QsaAttend { 8332 } else { 0 };
    Ok(Layout { grid_y, integer, shared_bytes, ..flat })
}
fn check_qsa_value(operation: Operation, value: u32) -> Result<()> {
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
    Ok(())
}
fn qsa_geometry(operation: Operation, value: u32) -> Result<QsaGeometry> {
    match qsa_plain_geometry(operation, value) {
        Some(geometry) => Ok(geometry),
        None => qsa_sized_geometry(operation, value),
    }
}
/// The QSA launches whose extents are fixed.
fn qsa_plain_geometry(operation: Operation, value: u32) -> Option<QsaGeometry> {
    Some(match operation {
        Operation::QsaSplit => ([49152, 24576, 24576, 0, 0, 0, 0, 0, 0], 3, 6, 24, 1, None),
        Operation::QsaNormQ => ([24576, 1024, 24576, 0, 0, 0, 0, 0, 0], 3, 4, 24, 1, None),
        Operation::QsaNormK => ([2048, 1024, 2048, 0, 0, 0, 0, 0, 0], 3, 4, 2, 1, None),
        Operation::QsaNormIndexQ => ([2048, 512, 2048, 0, 0, 0, 0, 0, 0], 3, 4, 4, 1, None),
        Operation::QsaRopeQ => ([24576, 24576, 0, 0, 0, 0, 0, 0, 0], 2, 2, 1, 24, Some((value, 1))),
        Operation::QsaRopeK => ([2048, 2048, 0, 0, 0, 0, 0, 0, 0], 2, 2, 1, 2, Some((value, 1))),
        Operation::QsaRopeIndexQ => ([2048, 2048, 0, 0, 0, 0, 0, 0, 0], 2, 2, 1, 4, Some((value, 1))),
        Operation::QsaPackKv => ([2048, 2048, 1024, 1024, 0, 0, 0, 0, 0], 4, 12, 2, 1, None),
        Operation::QsaGate => ([24576, 24576, 24576, 0, 0, 0, 0, 0, 0], 3, 4, 24, 1, None),
        _ => return None,
    })
}
/// The QSA launches whose extents follow the position or the selected width.
fn qsa_sized_geometry(operation: Operation, value: u32) -> Result<QsaGeometry> {
    let rows = value.checked_add(1).ok_or(Error::InvalidQwenShape)? / 4 + 1;
    let pooled = usize::try_from(rows).ok().and_then(|n| n.checked_mul(512)).ok_or(Error::InvalidQwenShape)?;
    let scores = usize::try_from(rows).ok().and_then(|n| n.checked_mul(4)).ok_or(Error::InvalidQwenShape)?;
    let packed = usize::try_from(value).ok().and_then(|n| n.checked_mul(1024)).ok_or(Error::InvalidQwenShape)?;
    Ok(match operation {
        Operation::QsaIndexAppend => ([512, 512, 2048, 2560, 0, 0, 0, 0, 0], 4, 8, 1, 1, Some((value, 4))),
        Operation::QsaBlockScores => ([pooled, 512, 2048, scores, 0, 0, 0, 0, 0], 4, 8, 256, 1, Some((value, 4))),
        Operation::QsaBlockTopk => ([scores, 8204, 0, 0, 0, 0, 0, 0, 0], 2, 2, 1, 1, Some((value, 2))),
        Operation::QsaAttend => ([24576, packed, packed, 24576, 0, 0, 0, 0, 0], 4, 8, 24, 1, Some((value, 4))),
        _ => return Err(Error::InvalidQwenShape),
    })
}
fn qsa_align(operation: Operation) -> [u64; 9] {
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
    align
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
    Some(Layout::flat(bytes, align, (count, outputs), (4, 2560), (grid, 256)))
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
        Operation::GdnConv => ([122880, 40960, 163840, 122880, 40960, 40960, 0, 0, 0], 6, 0b111000, 40, 1, 256, 1),
        Operation::GdnQk => ([40960, 40960, 0, 0, 0, 0, 0, 0, 0], 2, 0b10, 32, 1, 256, 1),
        Operation::GdnBeta => ([192, 192, 0, 0, 0, 0, 0, 0, 0], 2, 0b10, 1, 1, 256, 1),
        Operation::GdnGate => ([192, 192, 192, 192, 0, 0, 0, 0, 0], 4, 0b1000, 1, 1, 256, 1),
        Operation::GdnStep => ([3145728, 8192, 8192, 24576, 192, 192, 3145728, 24576, 0], 8, 0b11000000, 48, 32, 32, 4),
        Operation::GdnOutNorm => ([24576, 24576, 512, 24576, 0, 0, 0, 0, 0], 4, 0b1000, 48, 1, 256, 1),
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
