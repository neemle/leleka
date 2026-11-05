//! Moved out of the parent module by STRA-338: fn pack_identity, fn descriptor, fn pinned_dense_bytes, fn rt_dense_roles, fn rt_dense_name, fn rt_dense_shape ....

#[allow(unused_imports)]
use super::*;


pub(in super::super) fn pack_identity() -> [&'static str; 3] {
    FILE_PINS.map(|(_, _, digest)| digest)
}

pub(super) fn descriptor(role: MtpRole) -> &'static Descriptor {
    DESCRIPTORS
        .iter()
        .find(|d| d.role == role)
        .expect("closed MTP role")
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
                && !matches!(
                    d.role,
                    MtpRole::IndexProjection | MtpRole::IndexKeyNorm | MtpRole::IndexQueryNorm
                )
        })
        .map(|d| d.role)
        .collect()
}
pub(crate) fn rt_dense_name(role: MtpRole) -> Option<&'static str> {
    DESCRIPTORS
        .iter()
        .find(|d| d.role == role && d.dense.is_some())
        .map(|d| d.name)
}
pub(crate) fn rt_dense_shape(role: MtpRole) -> Option<(MtpKind, usize, usize)> {
    DESCRIPTORS
        .iter()
        .find(|d| d.role == role)
        .and_then(|d| d.dense)
        .map(|d| (d.kind, d.rows, d.columns))
}
impl MtpIndex {
    pub(super) fn inspect(bytes: &[u8]) -> InputResult<Self> {
        if bytes.is_empty() || bytes.len() > INDEX_LIMIT || !bytes.is_ascii() {
            return Err(InputBindingError::Metadata);
        }
        let text = std::str::from_utf8(bytes).map_err(|_| InputBindingError::Metadata)?;
        let mut seen = [false; 31];
        let mut spans = [(0u64, 0u64); 29];
        let mut count = 0;
        for line in text.lines() {
            let mut fields = line.split_ascii_whitespace();
            let name = fields.next().ok_or(InputBindingError::Metadata)?;
            let kind = fields.next().ok_or(InputBindingError::Metadata)?;
            let mut number = || -> InputResult<u64> {
                let s = fields.next().ok_or(InputBindingError::Metadata)?;
                if s.is_empty() || !s.bytes().all(|b| b.is_ascii_digit()) {
                    return Err(InputBindingError::Metadata);
                }
                s.parse().map_err(|_| InputBindingError::Range)
            };
            let rows = number()?;
            let columns = number()?;
            let offset = number()?;
            let bytes = number()?;
            if fields.next().is_some() {
                return Err(InputBindingError::Metadata);
            }
            let index = DESCRIPTORS
                .iter()
                .position(|d| d.name == name)
                .ok_or(InputBindingError::Metadata)?;
            let dense = DESCRIPTORS[index]
                .dense
                .ok_or(InputBindingError::Metadata)?;
            let expected_kind = match dense.kind {
                MtpKind::Q8_0 => "q8_0",
                MtpKind::Bf16 => "bf16",
                MtpKind::F32 => "f32",
                MtpKind::Q2_0 => return Err(InputBindingError::Metadata),
            };
            let end = offset.checked_add(bytes).ok_or(InputBindingError::Range)?;
            if seen[index]
                || kind != expected_kind
                || rows != dense.rows as u64
                || columns != dense.columns as u64
                || offset != dense.offset
                || bytes != dense.bytes
                || offset % 256 != 0
                || end > DENSE_BYTES
                || count == spans.len()
                || spans[..count].iter().any(|&(a, b)| offset < b && a < end)
            {
                return Err(InputBindingError::Metadata);
            }
            spans[count] = (offset, end);
            count += 1;
            seen[index] = true;
        }
        if count != 29
            || DESCRIPTORS
                .iter()
                .enumerate()
                .any(|(i, d)| d.dense.is_some() != seen[i])
            || spans.iter().map(|s| s.1).max() != Some(DENSE_BYTES)
        {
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
