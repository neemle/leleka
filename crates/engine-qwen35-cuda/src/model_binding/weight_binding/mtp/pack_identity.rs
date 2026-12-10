//! Names and index of an MTP pack: the descriptor lookup, the place of a role in a model's pack, the RT-directory
//! contract (consumed roles, names, kinds, shapes) and the strict parser that turns `dense.txt` into a validated
//! `MtpIndex`.

use super::{
    DESCRIPTORS, Dense, Descriptor, INDEX_LIMIT, InputBindingError, InputResult, MtpIndex, MtpKind, MtpPack, MtpRole,
    MtpRows,
};
use leleka_cuda_driver::{DraftKind, DraftShape, DraftTensor};

pub(super) fn descriptor(role: MtpRole) -> &'static Descriptor {
    DESCRIPTORS.iter().find(|d| d.role == role).expect("closed MTP role")
}

fn kind_of(kind: DraftKind) -> MtpKind {
    match kind {
        DraftKind::Q8_0 => MtpKind::Q8_0,
        DraftKind::Bf16 => MtpKind::Bf16,
        DraftKind::F32 => MtpKind::F32,
    }
}

fn dense_record(tensor: &DraftTensor) -> Dense {
    Dense {
        kind: kind_of(tensor.kind),
        rows: tensor.rows,
        columns: tensor.columns,
        offset: tensor.offset as u64,
        bytes: tensor.bytes() as u64,
    }
}

/// Where `role` sits in the `dense.bin` of `pack`; `None` for the expert roles and for tensors the pack leaves out.
pub(super) fn dense_of(pack: &MtpPack, role: MtpRole) -> Option<Dense> {
    let name = descriptor(role).name;
    pack.shape.dense_tensors(pack.indexer).iter().find(|tensor| tensor.name == name).map(dense_record)
}

/// RT-directory contract for a directory read by the Original-literal loader
/// (`original_mtp_rt`): the normalized tensor names of tools/mtp_rt.py, with the
/// kind and shape the retained MTP owners require. The pinned loader additionally
/// fixes offsets and digests; the Original does not, so only (kind, rows,
/// columns) are part of this contract.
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
pub(crate) fn rt_dense_shape(shape: DraftShape, role: MtpRole) -> Option<(MtpKind, usize, usize)> {
    let name = rt_dense_name(role)?;
    let tensors = shape.dense_tensors(true);
    tensors.iter().find(|tensor| tensor.name == name).map(|t| (kind_of(t.kind), t.rows, t.columns))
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

fn dense_line_matches(line: &IndexLine<'_>, tensor: &DraftTensor) -> bool {
    line.kind == tensor.kind.name()
        && line.rows == tensor.rows as u64
        && line.columns == tensor.columns as u64
        && line.offset == tensor.offset as u64
        && line.bytes == tensor.bytes() as u64
}

/// Marks the tensor one index line names as found; it must be a tensor of the pack, new, and at its place.
fn mark_line(tensors: &[DraftTensor], seen: &mut [bool], line: &str) -> InputResult<()> {
    let line = parse_index_line(line)?;
    let at = tensors.iter().position(|t| t.name == line.name).ok_or(InputBindingError::Metadata)?;
    if seen[at] || !dense_line_matches(&line, &tensors[at]) {
        return Err(InputBindingError::Metadata);
    }
    seen[at] = true;
    Ok(())
}

impl MtpIndex {
    /// Accepts exactly the index of `pack`: every tensor once, at its place, and nothing else.
    pub(super) fn inspect(pack: &MtpPack, bytes: &[u8]) -> InputResult<Self> {
        if bytes.is_empty() || bytes.len() > INDEX_LIMIT || !bytes.is_ascii() {
            return Err(InputBindingError::Metadata);
        }
        let text = std::str::from_utf8(bytes).map_err(|_| InputBindingError::Metadata)?;
        let tensors = pack.shape.dense_tensors(pack.indexer);
        let mut seen = vec![false; tensors.len()];
        for line in text.lines() {
            mark_line(&tensors, &mut seen, line)?;
        }
        if !seen.iter().all(|&found| found) {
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
