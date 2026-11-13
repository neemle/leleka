//! The nested (storage class 0) record of the KAR directory: parameters, section layout and coded bits.

use super::{round_up, u16_at, u32_at, u64_at};

/// The group, plane count and padded element count of one nested tensor.
pub(super) struct Nested {
    group: u64,
    planes: u8,
    n_padded: u64,
}

/// The offsets and sizes a nested record states for the pieces of its section.
#[derive(PartialEq)]
struct Spans {
    scales_offset: u64,
    scales_bytes: u64,
    books_offset: u64,
    books_bytes: u64,
    planes_offset: u64,
    stride: u64,
}

impl Spans {
    fn read(record: &[u8]) -> Self {
        Self {
            scales_offset: u64_at(record, 64),
            scales_bytes: u64_at(record, 72),
            books_offset: u64_at(record, 80),
            books_bytes: u64_at(record, 88),
            planes_offset: u64_at(record, 96),
            stride: u32_at(record, 104) as u64,
        }
    }

    /// Where the pieces must lie for a section that starts at `section_offset`, given the sizes this record states.
    fn expected(&self, nested: &Nested, section_offset: u64) -> Result<Self, String> {
        let scales_bytes = (nested.n_padded / nested.group).checked_mul(2).ok_or("KAR scale count overflow")?;
        let books_bytes = (1u64 << (nested.planes as u32 + 2)) - 4;
        let stride = nested.plane_stride()?;
        let books_offset = self
            .scales_offset
            .checked_add(self.scales_bytes)
            .and_then(|value| round_up(value, 16))
            .ok_or("KAR books offset overflow")?;
        let planes_offset = self
            .books_offset
            .checked_add(self.books_bytes)
            .and_then(|value| round_up(value, 16))
            .ok_or("KAR planes offset overflow")?;
        Ok(Self { scales_offset: section_offset, scales_bytes, books_offset, books_bytes, planes_offset, stride })
    }

    fn planes_fit(&self, planes: u8, section_end: u64) -> bool {
        self.planes_offset.checked_add(planes as u64 * self.stride).is_some_and(|end| end <= section_end)
    }
}

impl Nested {
    pub(super) fn read(record: &[u8], n_elements: u64) -> Result<Self, String> {
        let group = u16_at(record, 46) as u64;
        let planes = record[42];
        let n_padded = u64_at(record, 56);
        if !valid_parameters(record, group, planes) {
            return Err("invalid KAR nested tensor parameters".into());
        }
        let rounded = n_elements.div_ceil(group).checked_mul(group).ok_or("KAR padded count overflow")?;
        if n_padded != rounded {
            return Err("KAR padded tensor count mismatch".into());
        }
        Ok(Self { group, planes, n_padded })
    }

    fn plane_stride(&self) -> Result<u64, String> {
        let plane_words_bytes = (self.n_padded / 32).checked_mul(4).ok_or("KAR plane size overflow")?;
        round_up(plane_words_bytes, 16).ok_or_else(|| "KAR plane stride overflow".to_owned())
    }

    pub(super) fn check_layout(&self, record: &[u8], section_offset: u64, section_end: u64) -> Result<(), String> {
        let actual = Spans::read(record);
        let expected = actual.expected(self, section_offset)?;
        if actual != expected || !actual.planes_fit(self.planes, section_end) {
            return Err("invalid KAR nested tensor section layout".into());
        }
        Ok(())
    }

    pub(super) fn coded_bits(&self) -> Result<u64, String> {
        let scale_bits = (self.n_padded / self.group).checked_mul(16);
        (self.planes as u64)
            .checked_mul(self.n_padded)
            .and_then(|bits| scale_bits.and_then(|scale_bits| bits.checked_add(scale_bits)))
            .ok_or_else(|| "KAR tensor bit count overflow".to_owned())
    }
}

fn valid_parameters(record: &[u8], group: u64, planes: u8) -> bool {
    group != 0
        && group <= 1024
        && group.is_multiple_of(32)
        && (1..=16).contains(&planes)
        && record[43] != 0
        && record[43] <= record[44]
        && record[44] <= planes
        && record[45] <= 1
}

/// The checks of a raw (storage class 1) record.
pub(super) fn check_raw(record: &[u8], n_elements: u64) -> Result<(), String> {
    if record[42..48].iter().any(|value| *value != 0)
        || u64_at(record, 56) != n_elements
        || record[64..104].iter().any(|value| *value != 0)
        || u32_at(record, 104) != 0
    {
        return Err("invalid KAR raw tensor metadata".into());
    }
    let width = if record[41] == 0 { 4 } else { 2 };
    if u64_at(record, 120) < n_elements.checked_mul(width).ok_or("KAR raw tensor size overflow")? {
        return Err("KAR raw tensor section is too small".into());
    }
    Ok(())
}
