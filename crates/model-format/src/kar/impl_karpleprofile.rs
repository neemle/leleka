//! Moved out of the parent module by STRA-338: impl KarPleProfile, impl KarPleRowPacket, fn is_unlinked, fn is_unlinked, impl KarTrust, impl KarStartupRead.

#[allow(unused_imports)]
use super::*;

impl KarPleProfile {
    /// Bounds validation does not authenticate the manifest's origin. Only the
    /// admitted model-binding loader may supply its trusted pinned expectations.
    pub fn new(spec: KarPleProfileSpec) -> Result<Self, KarError> {
        Self::with_total_rows(spec, PLE_ROWS)
    }
    /// `new` for a table of `total_rows` rows: the pinned table has `PLE_ROWS`; tests build miniature archives.
    pub(super) fn with_total_rows(spec: KarPleProfileSpec, total_rows: u64) -> Result<Self, KarError> {
        if spec.archive_bytes < 256
            || spec.virtual_f32_bytes == 0
            || spec.parts.is_empty()
            || spec.parts.len() > 65535
            || spec.archive_sha256 == [0; 32]
            || spec.provenance_sha256 == [0; 32]
            || spec.virtual_f32_sha256 == [0; 32]
            || spec.native_shard_sha256.contains(&[0; 32])
        {
            return Err(KarError::Profile("invalid KAR PLE profile"));
        }
        let mut next = 0u64;
        let mut names = HashSet::new();
        names
            .try_reserve(spec.parts.len())
            .map_err(|_| KarError::Allocation)?;
        for p in &spec.parts {
            if p.name.is_empty()
                || p.name.len() > 1024
                || p.name.bytes().any(|b| b < 32 || b == 127)
                || !names.insert(p.name.as_str())
                || p.row_base != next
                || p.row_count == 0
                || p.derived_f32_sha256 == [0; 32]
            {
                return Err(KarError::Profile("invalid KAR PLE partition provenance"));
            }
            next = next
                .checked_add(p.row_count)
                .filter(|n| *n <= total_rows)
                .ok_or(KarError::Range("KAR PLE row count overflow"))?;
            p.row_count
                .checked_mul(640)
                .and_then(|n| p.derived_f32_offset.checked_add(n))
                .filter(|n| *n <= spec.virtual_f32_bytes)
                .ok_or(KarError::Range("KAR PLE virtual source range"))?;
        }
        if next != total_rows {
            return Err(KarError::Profile("KAR PLE table extent mismatch"));
        }
        Ok(Self { spec })
    }
    pub fn native_shard_sha256(&self) -> &[[u8; 32]; 2] {
        &self.spec.native_shard_sha256
    }
}
impl KarPleRowPacket {
    pub fn payload(&self) -> &[u8; 50] {
        &self.payload
    }
    pub fn partition(&self) -> u16 {
        self.partition
    }
}
#[cfg(unix)]
pub(super) fn is_unlinked(file: &File) -> bool {
    use std::os::unix::fs::MetadataExt;
    file.metadata().is_ok_and(|m| m.is_file() && m.nlink() == 0)
}

#[cfg(not(unix))]
pub(super) fn is_unlinked(_file: &File) -> bool {
    false
}
impl KarTrust {
    pub fn as_str(self) -> &'static str {
        match self {
            KarTrust::FullPass => "full-pass",
            KarTrust::Stamp => "stamp",
            KarTrust::AttestedMemfd => "attested-memfd",
            KarTrust::SparseExtents => "sparse-extents",
        }
    }
}
impl KarStartupRead {
    pub fn total_bytes(&self) -> u64 {
        self.metadata_bytes + self.book_bytes + self.hashed_bytes
    }
}
