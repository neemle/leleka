//! Identity and index of the MTP pack: the digests that name it, the descriptor lookup, the RT-directory contract
//! (consumed roles, names, kinds, shapes) and the strict parser that turns `dense.txt` into a validated `MtpIndex`.

use super::{
    DENSE_BYTES, DESCRIPTORS, Dense, Descriptor, FILE_PINS, INDEX_LIMIT, InputBindingError, InputResult, MtpIndex,
    MtpKind, MtpRole, MtpRows,
};

pub(in super::super) fn pack_identity() -> [&'static str; 3] {
    FILE_PINS.map(|(_, _, digest)| digest)
}

pub(super) fn descriptor(role: MtpRole) -> &'static Descriptor {
    DESCRIPTORS.iter().find(|d| d.role == role).expect("closed MTP role")
}

/// RT-directory contract for a directory read by the Original-literal loader
/// (`original_mtp_rt`): the normalized tensor names of tools/mtp_rt.py, with the
/// kind and shape the retained MTP owners require. The pinned loader above
/// additionally fixes offsets and digests; the Original does not, so only
/// (kind, rows, columns) are part of this contract.
/// `dense.bin` length of the pinned pack (the shipped RT profile).
pub(crate) fn pinned_dense_bytes() -> u64 {
    DENSE_BYTES
}
pub(crate) fn rt_dense_roles() -> Vec<MtpRole> {
    DESCRIPTORS
        .iter()
        .filter(|d| {
            d.dense.is_some()
                && !matches!(d.role, MtpRole::IndexProjection | MtpRole::IndexKeyNorm | MtpRole::IndexQueryNorm)
        })
        .map(|d| d.role)
        .collect()
}
pub(crate) fn rt_dense_name(role: MtpRole) -> Option<&'static str> {
    DESCRIPTORS.iter().find(|d| d.role == role && d.dense.is_some()).map(|d| d.name)
}
pub(crate) fn rt_dense_shape(role: MtpRole) -> Option<(MtpKind, usize, usize)> {
    DESCRIPTORS.iter().find(|d| d.role == role).and_then(|d| d.dense).map(|d| (d.kind, d.rows, d.columns))
}
struct IndexLine<'a> {
    name: &'a str,
    kind: &'a str,
    rows: u64,
    columns: u64,
    offset: u64,
    bytes: u64,
}

fn parse_index_number(fields: &mut std::str::SplitAsciiWhitespace<'_>) -> InputResult<u64> {
    let s = fields.next().ok_or(InputBindingError::Metadata)?;
    if s.is_empty() || !s.bytes().all(|b| b.is_ascii_digit()) {
        return Err(InputBindingError::Metadata);
    }
    s.parse().map_err(|_| InputBindingError::Range)
}

fn parse_index_line(line: &str) -> InputResult<IndexLine<'_>> {
    let mut fields = line.split_ascii_whitespace();
    let name = fields.next().ok_or(InputBindingError::Metadata)?;
    let kind = fields.next().ok_or(InputBindingError::Metadata)?;
    let rows = parse_index_number(&mut fields)?;
    let columns = parse_index_number(&mut fields)?;
    let offset = parse_index_number(&mut fields)?;
    let bytes = parse_index_number(&mut fields)?;
    if fields.next().is_some() {
        return Err(InputBindingError::Metadata);
    }
    Ok(IndexLine { name, kind, rows, columns, offset, bytes })
}

fn index_kind_name(kind: MtpKind) -> InputResult<&'static str> {
    match kind {
        MtpKind::Q8_0 => Ok("q8_0"),
        MtpKind::Bf16 => Ok("bf16"),
        MtpKind::F32 => Ok("f32"),
        MtpKind::Q2_0 => Err(InputBindingError::Metadata),
    }
}

fn dense_line_matches(line: &IndexLine<'_>, dense: &Dense, expected_kind: &str) -> bool {
    line.kind == expected_kind
        && line.rows == dense.rows as u64
        && line.columns == dense.columns as u64
        && line.offset == dense.offset
        && line.bytes == dense.bytes
}

struct IndexScan {
    seen: [bool; 31],
    spans: [(u64, u64); 29],
    count: usize,
}

impl IndexScan {
    fn accept(&mut self, line: &IndexLine<'_>) -> InputResult<()> {
        let index = DESCRIPTORS.iter().position(|d| d.name == line.name).ok_or(InputBindingError::Metadata)?;
        let dense = DESCRIPTORS[index].dense.ok_or(InputBindingError::Metadata)?;
        let expected_kind = index_kind_name(dense.kind)?;
        let end = line.offset.checked_add(line.bytes).ok_or(InputBindingError::Range)?;
        if self.seen[index] || !dense_line_matches(line, &dense, expected_kind) || !self.fits(line.offset, end) {
            return Err(InputBindingError::Metadata);
        }
        self.spans[self.count] = (line.offset, end);
        self.count += 1;
        self.seen[index] = true;
        Ok(())
    }
    fn fits(&self, offset: u64, end: u64) -> bool {
        offset % 256 == 0
            && end <= DENSE_BYTES
            && self.count != self.spans.len()
            && !self.spans[..self.count].iter().any(|&(a, b)| offset < b && a < end)
    }
}

impl IndexScan {
    fn complete(&self) -> bool {
        self.count == 29
            && DESCRIPTORS.iter().enumerate().all(|(i, d)| d.dense.is_some() == self.seen[i])
            && self.spans.iter().map(|s| s.1).max() == Some(DENSE_BYTES)
    }
}

impl MtpIndex {
    pub(super) fn inspect(bytes: &[u8]) -> InputResult<Self> {
        if bytes.is_empty() || bytes.len() > INDEX_LIMIT || !bytes.is_ascii() {
            return Err(InputBindingError::Metadata);
        }
        let text = std::str::from_utf8(bytes).map_err(|_| InputBindingError::Metadata)?;
        let mut scan = IndexScan { seen: [false; 31], spans: [(0u64, 0u64); 29], count: 0 };
        for line in text.lines() {
            scan.accept(&parse_index_line(line)?)?;
        }
        if !scan.complete() {
            return Err(InputBindingError::Metadata);
        }
        Ok(Self)
    }
}
impl MtpRows {
    pub(crate) fn kind(&self) -> MtpKind {
        self.kind
    }
    pub(crate) fn rows(&self) -> usize {
        self.rows
    }
    pub(crate) fn columns(&self) -> usize {
        self.columns
    }
    pub(crate) fn bytes(&self) -> &[u8] {
        &self.bytes
    }
}
