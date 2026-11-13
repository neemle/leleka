//! The 256-byte KAR header: its fields, and the bounded checks that run before any table is read.

use super::{HEADER_BYTES, KarSummary, MAX_NAMES, MAX_TENSORS, RECORD_BYTES, crc32, u32_at, u64_at};

/// The header fields `inspect_file` uses once the header checks passed.
pub(super) struct KarHeader {
    pub(super) directory_offset: u64,
    pub(super) tensor_count: u32,
    pub(super) string_offset: u64,
    pub(super) string_bytes: u64,
    pub(super) payload_offset: u64,
    pub(super) archive_bytes: u64,
    pub(super) total_elements: u64,
    pub(super) payload_bits: u64,
    pub(super) source_total_elements: u64,
    pub(super) source_bytes: u64,
    pub(super) accounted_bpw: f64,
    pub(super) source_digest: [u8; 32],
    /// `tensor_count * RECORD_BYTES`; a u32 count times 192 cannot overflow u64.
    pub(super) directory_bytes: u64,
}

impl KarHeader {
    pub(super) fn parse(header: &[u8], file_bytes: u64) -> Result<Self, String> {
        check_identity(header)?;
        let parsed = Self::read(header);
        parsed.check_sizes(header, file_bytes)?;
        parsed.check_offsets()?;
        Ok(parsed)
    }

    fn read(header: &[u8]) -> Self {
        let mut source_digest = [0; 32];
        source_digest.copy_from_slice(&header[128..160]);
        let tensor_count = u32_at(header, 32);
        Self {
            directory_offset: u64_at(header, 24),
            tensor_count,
            string_offset: u64_at(header, 40),
            string_bytes: u64_at(header, 48),
            payload_offset: u64_at(header, 56),
            archive_bytes: u64_at(header, 64),
            total_elements: u64_at(header, 72),
            payload_bits: u64_at(header, 80),
            source_total_elements: u64_at(header, 88),
            source_bytes: u64_at(header, 120),
            accounted_bpw: f64::from_le_bytes(header[96..104].try_into().unwrap()),
            source_digest,
            directory_bytes: tensor_count as u64 * RECORD_BYTES as u64,
        }
    }

    pub(super) fn summary(&self, max_planes: u8) -> KarSummary {
        KarSummary {
            archive_bytes: self.archive_bytes,
            tensor_count: self.tensor_count,
            total_elements: self.total_elements,
            source_total_elements: self.source_total_elements,
            accounted_bpw: self.accounted_bpw,
            source_digest: self.source_digest,
            source_bytes: self.source_bytes,
            max_planes,
        }
    }

    fn check_sizes(&self, header: &[u8], file_bytes: u64) -> Result<(), String> {
        if self.archive_bytes != file_bytes || self.archive_bytes < HEADER_BYTES as u64 {
            return Err("KAR archive length mismatch".into());
        }
        if self.tensor_count == 0 || self.tensor_count as usize > MAX_TENSORS || self.string_bytes > MAX_NAMES as u64 {
            return Err("KAR metadata exceeds bounded inspector limits".into());
        }
        self.check_flags(header)?;
        self.check_bits_per_weight()
    }

    fn check_flags(&self, header: &[u8]) -> Result<(), String> {
        if u32_at(header, 36) != 0
            || header[106] != 1
            || self.total_elements == 0
            || self.total_elements > self.source_total_elements
            || self.source_bytes == 0
        {
            return Err("invalid KAR flags, digest algorithm, or element counts".into());
        }
        Ok(())
    }

    fn check_bits_per_weight(&self) -> Result<(), String> {
        let expected = self.archive_bytes as f64 * 8.0 / self.total_elements as f64;
        if !self.accounted_bpw.is_finite() || ((self.accounted_bpw - expected) / expected).abs() > 2f64.powi(-40) {
            return Err("KAR accounted_bpw does not match archive size".into());
        }
        Ok(())
    }

    fn check_offsets(&self) -> Result<(), String> {
        let directory_end = self.directory_offset.checked_add(self.directory_bytes).ok_or("KAR directory overflow")?;
        let string_end = self.string_offset.checked_add(self.string_bytes).ok_or("KAR string table overflow")?;
        if !self.aligned()
            || self.directory_offset < HEADER_BYTES as u64
            || directory_end > self.string_offset
            || string_end > self.payload_offset
            || self.payload_offset > self.archive_bytes
        {
            return Err("invalid KAR metadata offsets or alignment".into());
        }
        Ok(())
    }

    fn aligned(&self) -> bool {
        self.directory_offset.is_multiple_of(64)
            && self.string_offset.is_multiple_of(64)
            && self.payload_offset.is_multiple_of(256)
    }
}

fn check_identity(header: &[u8]) -> Result<(), String> {
    if &header[0..8] != b"KARCHIV2" || u32_at(header, 8) != 2 {
        return Err("unsupported KAR archive magic or version".into());
    }
    if u32_at(header, 12) != 0x04030201
        || u32_at(header, 16) != HEADER_BYTES as u32
        || u32_at(header, 20) != RECORD_BYTES as u32
    {
        return Err("invalid KAR byte order or record size".into());
    }
    if crc32(&header[..192]) != u32_at(header, 192) {
        return Err("KAR header CRC-32 mismatch".into());
    }
    Ok(())
}
