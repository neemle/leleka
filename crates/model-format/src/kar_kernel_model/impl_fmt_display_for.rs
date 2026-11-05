//! Moved out of the parent module by STRA-338: impl fmt_Display_for, impl std_error_Error, fn reject, fn round_up, impl WindowPlan, fn plan_window ....

#[allow(unused_imports)]
use super::*;

impl fmt::Display for KernelModelError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let Self::Rejected(message) = self;
        f.write_str(message)
    }
}
impl std::error::Error for KernelModelError {}
pub(super) fn reject<T>(message: &'static str) -> Result<T> {
    Err(KernelModelError::Rejected(message))
}

pub(super) fn round_up(value: u64, alignment: u64) -> u64 {
    value.div_ceil(alignment) * alignment
}

impl WindowPlan {
    pub fn packet_bytes(&self) -> u64 {
        u64::from(self.params.packet_bytes)
    }
    pub fn output_bytes(&self) -> u64 {
        u64::from(self.count) * 4
    }
    pub fn grid_blocks(&self) -> u32 {
        self.count.div_ceil(BLOCK_THREADS)
    }
    /// Every archive range the stager must read, in packet order.
    pub fn ranges(&self) -> impl Iterator<Item = &ByteRange> {
        [&self.book, &self.scales]
            .into_iter()
            .chain(self.planes.iter())
    }
    /// Total archive bytes copied into the packet (excludes padding).
    pub fn staged_source_bytes(&self) -> u64 {
        self.ranges().map(|r| r.len).sum()
    }
}

/// Plan one bounded window of a NESTED record at `level`.
pub fn plan_window(
    record: &KarNestedRecord,
    level: u8,
    start: u64,
    count: u64,
) -> Result<WindowPlan> {
    if record.validate().is_err() {
        return reject("KAR nested record layout is invalid");
    }
    if record.nesting != NESTING_TOPDOWN {
        return reject("KAR GPU decode supports top-down nesting only");
    }
    if !(MIN_LEVEL..=MAX_LEVEL).contains(&level) {
        return reject("KAR GPU level must be 2..=5");
    }
    if level > record.planes_stored {
        return reject("KAR level exceeds the planes stored in the record");
    }
    if level < record.planes_min || level > record.planes_max {
        return reject("KAR level is outside the record's certified dial");
    }
    if count == 0 || count > MAX_RANGE_ELEMENTS {
        return reject("KAR decode count must be 1..=16,777,216");
    }
    let end = start
        .checked_add(count)
        .filter(|end| *end <= record.n_elements);
    let Some(end) = end else {
        return reject("KAR decode range exceeds the tensor");
    };
    let group = u64::from(record.group);
    let first_word = start / 32;
    let window_words = end.div_ceil(32) - first_word;
    let first_group = start / group;
    let window_groups = end.div_ceil(group) - first_group;
    let head32 = start % 32;
    let head_group = start % group;
    let level_u64 = u64::from(level);
    // Book for level L sits after the tables for levels 1..L-1: (2^L - 2) f16.
    let book_skip = ((1u64 << level) - 2) * 2;
    let book_len = (1u64 << level) * 2;
    if book_skip + book_len > record.books_bytes {
        return reject("KAR book range exceeds the record");
    }
    let scales_len = window_groups * 2;
    if (first_group + window_groups) * 2 > record.scales_bytes {
        return reject("KAR scale range exceeds the record");
    }
    let stride = u64::from(record.plane_stride_bytes);
    let words_len = window_words * 4;
    if (first_word + window_words) * 4 > stride {
        return reject("KAR plane word range exceeds the plane stride");
    }
    let scales_packet = BOOK_REGION_BYTES;
    let planes_packet = round_up(scales_packet + scales_len, PACKET_ALIGN);
    let plane_stride_words = round_up(window_words, 4);
    let packet_bytes = planes_packet + level_u64 * plane_stride_words * 4;
    if packet_bytes > u64::from(u32::MAX >> 1) {
        return reject("KAR packet exceeds 2 GiB");
    }
    let planes = (0..level_u64)
        .map(|plane| ByteRange {
            archive_offset: record.planes_offset + plane * stride + first_word * 4,
            len: words_len,
            packet_offset: planes_packet + plane * plane_stride_words * 4,
        })
        .collect();
    // All values below were bounded above (count <= 2^24, packet < 2^31).
    let to_u32 = |v: u64| v as u32;
    Ok(WindowPlan {
        level,
        group: record.group,
        start,
        count: to_u32(count),
        first_word,
        first_group,
        book: ByteRange {
            archive_offset: record.books_offset + book_skip,
            len: book_len,
            packet_offset: 0,
        },
        scales: ByteRange {
            archive_offset: record.scales_offset + first_group * 2,
            len: scales_len,
            packet_offset: scales_packet,
        },
        planes,
        params: DecodeParams {
            level: u32::from(level),
            staged_planes: u32::from(level),
            count: to_u32(count),
            head32: to_u32(head32),
            head_group: to_u32(head_group),
            group: record.group,
            scales_offset: to_u32(scales_packet),
            planes_offset: to_u32(planes_packet),
            plane_stride_words: to_u32(plane_stride_words),
            window_words: to_u32(window_words),
            window_groups: to_u32(window_groups),
            packet_bytes: to_u32(packet_bytes),
        },
    })
}

/// Plan `rows` complete rows starting at `first_row`. A row is `dims[0]`
/// consecutive weights; rows of higher dimensions are flattened in order, so
/// expert `e` of a `[cols, rows, experts]` tensor starts at row `e * rows`.
pub fn plan_rows(
    record: &KarNestedRecord,
    level: u8,
    first_row: u64,
    rows: u64,
) -> Result<RowPlan> {
    let Some(&columns) = record.dimensions.first() else {
        return reject("KAR record has no dimensions");
    };
    if columns == 0 || columns > MAX_COLUMNS || rows == 0 {
        return reject("KAR row length or row count is out of range");
    }
    let total_rows = record.n_elements / columns;
    if first_row
        .checked_add(rows)
        .is_none_or(|end| end > total_rows)
    {
        return reject("KAR row range exceeds the tensor");
    }
    let (Some(start), Some(count)) = (first_row.checked_mul(columns), rows.checked_mul(columns))
    else {
        return reject("KAR row range overflows");
    };
    let window = plan_window(record, level, start, count)?;
    Ok(RowPlan {
        window,
        columns: columns as u32,
        rows: rows as u32,
    })
}

/// Row range of one expert in a `[cols, rows, experts]` record.
pub fn expert_rows(record: &KarNestedRecord, expert: u64) -> Result<(u64, u64)> {
    if record.dimensions.len() != 3 {
        return reject("KAR expert tensor must have three dimensions");
    }
    let (rows, experts) = (record.dimensions[1], record.dimensions[2]);
    if expert >= experts {
        return reject("KAR expert index is outside the tensor");
    }
    Ok((expert * rows, rows))
}

// ---------------------------------------------------------------- f16 -> f32

/// Exact binary16 -> binary32 widening (the device uses `__half2float`).
pub fn f16_to_f32(bits: u16) -> f32 {
    let sign = u32::from(bits & 0x8000) << 16;
    let exponent = u32::from((bits >> 10) & 0x1f);
    let mantissa = u32::from(bits & 0x3ff);
    let out = match exponent {
        0 if mantissa == 0 => sign,
        0 => {
            let shift = mantissa.leading_zeros() - 21;
            sign | ((113 - shift) << 23) | (((mantissa << shift) & 0x3ff) << 13)
        }
        31 => sign | 0x7f80_0000 | (mantissa << 13),
        _ => sign | ((exponent + 112) << 23) | (mantissa << 13),
    };
    f32::from_bits(out)
}
pub(super) fn nonfinite_f16(bits: u16) -> bool {
    bits & 0x7c00 == 0x7c00
}

pub(super) fn le16(bytes: &[u8], at: usize) -> u16 {
    u16::from_le_bytes([bytes[at], bytes[at + 1]])
}
pub(super) fn le32(bytes: &[u8], at: usize) -> u32 {
    u32::from_le_bytes([bytes[at], bytes[at + 1], bytes[at + 2], bytes[at + 3]])
}
