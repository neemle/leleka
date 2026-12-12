//! Reads the rows of one MTP expert matrix from the pinned pack: range arithmetic, positional reads on the frozen copy,
//! the interleave of the Q2 codes and scales, and the finiteness check of what was read.

#[cfg(not(target_os = "linux"))]
use super::backing;
use super::{
    File, InputBindingError, InputResult, MAX_READ, MAX_ROWS, MtpExpertMatrix, MtpExpertRef, MtpKind, MtpRows,
};
use leleka_cuda_driver::DraftShape;

pub(super) fn read_expert_rows(
    experts: &File,
    shape: &DraftShape,
    which: MtpExpertRef,
    first: usize,
    count: usize,
) -> InputResult<MtpRows> {
    if which.expert as usize >= shape.experts {
        return Err(InputBindingError::Range);
    }
    let (rows, columns) = match which.matrix {
        MtpExpertMatrix::Gate | MtpExpertMatrix::Up => (shape.ff, shape.n),
        MtpExpertMatrix::Down => (shape.n, shape.ff),
    };
    let blocks = columns / 64;
    let (_, bytes) = row_range(rows, blocks * 18, first, count)?;
    let mut out = allocate(bytes)?;
    let blob = shape.expert_blob_bytes() as u64;
    let base = u64::from(which.expert).checked_mul(blob).ok_or(InputBindingError::Range)?;
    for r in 0..count {
        let planes = planes_of(shape, which.matrix, first + r);
        let (codes, scales) = read_expert_row(experts, planes, blocks, base)?;
        interleave_q2(&codes, &scales, &mut out[r * blocks * 18..(r + 1) * blocks * 18])?;
    }
    Ok(MtpRows { kind: MtpKind::Q2_0, rows: count, columns, bytes: out })
}

/// Which stored row holds `row` of a matrix, and where its code and scale planes start inside a blob. The gate and up
/// rows are stored interleaved.
fn planes_of(shape: &DraftShape, matrix: MtpExpertMatrix, row: usize) -> (usize, u64, u64) {
    let gate_up_scales = shape.expert_scales_at() as u64;
    match matrix {
        MtpExpertMatrix::Gate => (row * 2, 0, gate_up_scales),
        MtpExpertMatrix::Up => (row * 2 + 1, 0, gate_up_scales),
        MtpExpertMatrix::Down => (row, shape.expert_down_codes_at() as u64, shape.expert_down_scales_at() as u64),
    }
}

fn read_expert_row(
    experts: &File,
    (packed_row, code_base, scale_base): (usize, u64, u64),
    blocks: usize,
    base: u64,
) -> InputResult<(Vec<u8>, Vec<u8>)> {
    let block_start = packed_row.checked_mul(blocks).ok_or(InputBindingError::Range)?;
    let code_offset = base
        .checked_add(code_base)
        .and_then(|x| x.checked_add((block_start * 16) as u64))
        .ok_or(InputBindingError::Range)?;
    let scale_offset = base
        .checked_add(scale_base)
        .and_then(|x| x.checked_add((block_start * 2) as u64))
        .ok_or(InputBindingError::Range)?;
    let codes = read_exact_range(experts, code_offset, blocks * 16)?;
    let scales = read_exact_range(experts, scale_offset, blocks * 2)?;
    Ok((codes, scales))
}

pub(super) fn row_range(rows: usize, row_bytes: usize, first: usize, count: usize) -> InputResult<(u64, usize)> {
    if count == 0 || count > MAX_ROWS || first.checked_add(count).is_none_or(|end| end > rows) {
        return Err(InputBindingError::Range);
    }
    let start = first.checked_mul(row_bytes).ok_or(InputBindingError::Range)?;
    let bytes = count.checked_mul(row_bytes).ok_or(InputBindingError::Range)?;
    if bytes > MAX_READ {
        return Err(InputBindingError::Range);
    }
    Ok((u64::try_from(start).map_err(|_| InputBindingError::Range)?, bytes))
}
pub(super) fn allocate(bytes: usize) -> InputResult<Vec<u8>> {
    if bytes > MAX_READ {
        return Err(InputBindingError::Range);
    }
    let mut data = Vec::new();
    data.try_reserve_exact(bytes).map_err(|_| InputBindingError::Allocation)?;
    data.resize(bytes, 0);
    Ok(data)
}
pub(super) fn read_exact_range(file: &File, offset: u64, count: usize) -> InputResult<Vec<u8>> {
    let end = offset.checked_add(count as u64).ok_or(InputBindingError::Range)?;
    if end > file.metadata().map_err(|_| InputBindingError::Read)?.len() {
        return Err(InputBindingError::Range);
    }
    let mut data = allocate(count)?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::FileExt;
        file.read_exact_at(&mut data, offset).map_err(|_| InputBindingError::Read)?;
    }
    #[cfg(windows)]
    backing::read_exact_at(file, &mut data, offset).map_err(|_| InputBindingError::Read)?;
    #[cfg(not(any(unix, windows)))]
    {
        let _ = (file, offset);
        return Err(InputBindingError::UnsupportedKind);
    }
    Ok(data)
}
pub(super) fn interleave_q2(codes: &[u8], scales: &[u8], out: &mut [u8]) -> InputResult<()> {
    if !codes.len().is_multiple_of(16) || scales.len() != codes.len() / 8 || out.len() != codes.len() / 16 * 18 {
        return Err(InputBindingError::Range);
    }
    for (i, block) in out.as_chunks_mut::<18>().0.iter_mut().enumerate() {
        let half = u16::from_le_bytes([scales[i * 2], scales[i * 2 + 1]]);
        if half & 0x7c00 == 0x7c00 {
            return Err(InputBindingError::NonFinite);
        }
        block[..2].copy_from_slice(&scales[i * 2..i * 2 + 2]);
        block[2..].copy_from_slice(&codes[i * 16..i * 16 + 16]);
    }
    Ok(())
}
pub(super) fn validate_numeric(kind: MtpKind, bytes: &[u8]) -> InputResult<()> {
    let finite = match kind {
        MtpKind::Bf16 => {
            bytes.len().is_multiple_of(2)
                && bytes.as_chunks::<2>().0.iter().all(|b| u16::from_le_bytes([b[0], b[1]]) & 0x7f80 != 0x7f80)
        }
        MtpKind::F32 => {
            bytes.len().is_multiple_of(4)
                && bytes.as_chunks::<4>().0.iter().all(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]).is_finite())
        }
        MtpKind::Q8_0 => {
            bytes.len().is_multiple_of(34)
                && bytes.as_chunks::<34>().0.iter().all(|b| u16::from_le_bytes([b[0], b[1]]) & 0x7c00 != 0x7c00)
        }
        MtpKind::Q2_0 => {
            bytes.len().is_multiple_of(18)
                && bytes.as_chunks::<18>().0.iter().all(|b| u16::from_le_bytes([b[0], b[1]]) & 0x7c00 != 0x7c00)
        }
    };
    if finite { Ok(()) } else { Err(InputBindingError::NonFinite) }
}
