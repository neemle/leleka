//! CPU quality-oracle decoder of a KAR tensor record: decodes a bounded element range of a RAW F32 tensor or of a
//! nested multi-level tensor, reading only the group scales, level book and bit planes that cover the range.

use super::{DecodeSource, ElementRange, File, RECORD_BYTES, ScalarDecoder, read_region, u16_at, u32_at, u64_at};

pub(super) fn decode_record_range(
    file: &mut File,
    record: &[u8; RECORD_BYTES],
    level: u8,
    range: ElementRange,
    decoder: ScalarDecoder,
) -> Result<Vec<f32>, String> {
    let ElementRange { start, count } = range;
    let elements = usize::try_from(u64_at(record, 48)).map_err(|_| "KAR tensor is too large")?;
    let end = start.checked_add(count).ok_or("KAR decode range overflow")?;
    if count == 0 || count > 1_000_000 || end > elements {
        return Err("CPU KAR decoder requires 1..=1,000,000 values within tensor bounds".into());
    }
    if record[7] == 1 {
        return decode_raw(file, record, start, count);
    }
    decode_nested(file, record, level, (start, end), decoder)
}

/// A RAW F32 tensor: `count` little-endian floats from element `start`.
fn decode_raw(file: &mut File, record: &[u8], start: usize, count: usize) -> Result<Vec<f32>, String> {
    if record[41] != 0 {
        return Err("CPU quality oracle only supports RAW F32 tensors".into());
    }
    let offset = u64_at(record, 112)
        .checked_add((start as u64).checked_mul(4).ok_or("KAR raw offset overflow")?)
        .ok_or("KAR raw offset overflow")?;
    let bytes = read_region(file, offset, count.checked_mul(4).ok_or("KAR raw byte count overflow")?)?;
    Ok(bytes.as_chunks::<4>().0.iter().map(|word| f32::from_le_bytes(*word)).collect())
}

/// The groups of a nested tensor that cover the requested range.
struct Window {
    group: u16,
    base_group: usize,
    end_group: usize,
    base_element: usize,
    local_padded: usize,
}

fn decode_window(record: &[u8], level: u8, start: usize, end: usize) -> Result<Window, String> {
    let stored = record[42];
    if level == 0 || level > stored {
        return Err(format!("KAR tensor stores 1..={stored} levels"));
    }
    let group = u16_at(record, 46);
    let group_size = usize::from(group);
    if group_size == 0 {
        return Err("KAR group is zero".into());
    }
    let padded = usize::try_from(u64_at(record, 56)).map_err(|_| "KAR tensor is too large")?;
    let base_group = start / group_size;
    let end_group = end.div_ceil(group_size);
    let base_element = base_group.checked_mul(group_size).ok_or("KAR decode base overflow")?;
    let local_padded = (end_group - base_group).checked_mul(group_size).ok_or("KAR decode padded size overflow")?;
    if base_element.checked_add(local_padded).is_none_or(|end| end > padded) {
        return Err("KAR decode range exceeds padded tensor".into());
    }
    Ok(Window { group, base_group, end_group, base_element, local_padded })
}

fn decode_nested(
    file: &mut File,
    record: &[u8],
    level: u8,
    (start, end): (usize, usize),
    decoder: ScalarDecoder,
) -> Result<Vec<f32>, String> {
    let window = decode_window(record, level, start, end)?;
    let scales = read_scales(file, record, &window)?;
    let book = read_level_book(file, record, level)?;
    let planes = read_planes(file, record, &window, level)?;
    let plane_refs = planes.iter().map(Vec::as_slice).collect::<Vec<_>>();
    let count = end - start;
    let mut output = Vec::new();
    output.try_reserve_exact(count).map_err(|_| "KAR allocation failed")?;
    output.resize(count, 0.0);
    let source = DecodeSource { scales: &scales, book: &book, planes: &plane_refs, group: window.group };
    decoder(&source, start - window.base_element, &mut output)?;
    Ok(output)
}

fn read_scales(file: &mut File, record: &[u8], window: &Window) -> Result<Vec<u16>, String> {
    let groups = window.end_group - window.base_group;
    let offset = u64_at(record, 64)
        .checked_add((window.base_group as u64).checked_mul(2).ok_or("KAR scale offset overflow")?)
        .ok_or("KAR scale offset overflow")?;
    let bytes = read_region(file, offset, groups.checked_mul(2).ok_or("KAR scale byte count overflow")?)?;
    Ok(bytes.as_chunks::<2>().0.iter().map(|pair| u16::from_le_bytes([pair[0], pair[1]])).collect())
}

fn read_level_book(file: &mut File, record: &[u8], level: u8) -> Result<Vec<u16>, String> {
    let offset =
        u64_at(record, 80).checked_add((1u64 << (u32::from(level) + 1)) - 4).ok_or("KAR book offset overflow")?;
    let bytes = read_region(file, offset, (1usize << level) * 2)?;
    Ok(bytes.as_chunks::<2>().0.iter().map(|pair| u16::from_le_bytes([pair[0], pair[1]])).collect())
}

fn read_planes(file: &mut File, record: &[u8], window: &Window, level: u8) -> Result<Vec<Vec<u32>>, String> {
    let plane_stride = u64::from(u32_at(record, 104));
    let plane_bytes = window.local_padded / 32 * 4;
    let plane_base = u64::try_from((window.base_element / 32).checked_mul(4).ok_or("KAR plane offset overflow")?)
        .map_err(|_| "KAR plane offset overflow")?;
    let mut planes = Vec::with_capacity(usize::from(level));
    for plane in 0..u64::from(level) {
        let offset = u64_at(record, 96)
            .checked_add(plane.checked_mul(plane_stride).ok_or("KAR plane offset overflow")?)
            .and_then(|offset| offset.checked_add(plane_base))
            .ok_or("KAR plane offset overflow")?;
        let bytes = read_region(file, offset, plane_bytes)?;
        planes.push(
            bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|word| u32::from_le_bytes([word[0], word[1], word[2], word[3]]))
                .collect::<Vec<_>>(),
        );
    }
    Ok(planes)
}
