//! Moved out of the parent module by STRA-338: impl std_fmt_Display, impl std_error_Error, fn typed, impl KarTensorSource, impl KarInspection.

#[allow(unused_imports)]
use super::*;

impl std::fmt::Display for KarError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Format(s) | Self::Range(s) | Self::Integrity(s) | Self::Profile(s) => {
                f.write_str(s)
            }
            Self::Allocation => f.write_str("KAR allocation failed"),
            Self::Io(e) => e.fmt(f),
        }
    }
}
impl std::error::Error for KarError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        if let Self::Io(e) = self {
            Some(e)
        } else {
            None
        }
    }
}
pub(super) fn typed(error: String) -> KarError {
    if error == "KAR allocation failed" {
        return KarError::Allocation;
    }
    if error.contains("payload CRC-32 mismatch") {
        return KarError::Integrity("KAR payload CRC-32 mismatch");
    }
    match error.as_str() {
        "CPU KAR decoder requires 1..=1,000,000 values within tensor bounds" => {
            KarError::Format("CPU KAR decoder requires 1..=1,000,000 values within tensor bounds")
        }
        "KAR accounted_bpw does not match archive size" => {
            KarError::Format("KAR accounted_bpw does not match archive size")
        }
        "KAR aggregate metadata mismatch" => KarError::Format("KAR aggregate metadata mismatch"),
        "KAR archive length mismatch" => KarError::Format("KAR archive length mismatch"),
        "KAR book offset overflow" => KarError::Format("KAR book offset overflow"),
        "KAR books offset overflow" => KarError::Format("KAR books offset overflow"),
        "KAR coded bit count overflow" => KarError::Format("KAR coded bit count overflow"),
        "KAR decode base overflow" => KarError::Format("KAR decode base overflow"),
        "KAR decode padded size overflow" => KarError::Format("KAR decode padded size overflow"),
        "KAR decode range exceeds padded tensor" => {
            KarError::Format("KAR decode range exceeds padded tensor")
        }
        "KAR decode range overflow" => KarError::Format("KAR decode range overflow"),
        "KAR directory digest mismatch" => KarError::Format("KAR directory digest mismatch"),
        "KAR directory length overflow" => KarError::Format("KAR directory length overflow"),
        "KAR directory overflow" => KarError::Format("KAR directory overflow"),
        "KAR group is zero" => KarError::Format("KAR group is zero"),
        "KAR header CRC-32 mismatch" => KarError::Format("KAR header CRC-32 mismatch"),
        "KAR metadata exceeds bounded inspector limits" => {
            KarError::Format("KAR metadata exceeds bounded inspector limits")
        }
        "KAR model element count overflow" => KarError::Format("KAR model element count overflow"),
        "KAR name offset overflow" => KarError::Format("KAR name offset overflow"),
        "KAR padded count overflow" => KarError::Format("KAR padded count overflow"),
        "KAR padded tensor count mismatch" => KarError::Format("KAR padded tensor count mismatch"),
        "KAR plane offset overflow" => KarError::Format("KAR plane offset overflow"),
        "KAR plane size overflow" => KarError::Format("KAR plane size overflow"),
        "KAR plane stride overflow" => KarError::Format("KAR plane stride overflow"),
        "KAR planes offset overflow" => KarError::Format("KAR planes offset overflow"),
        "KAR raw byte count overflow" => KarError::Format("KAR raw byte count overflow"),
        "KAR raw offset overflow" => KarError::Format("KAR raw offset overflow"),
        "KAR raw tensor section is too small" => {
            KarError::Format("KAR raw tensor section is too small")
        }
        "KAR raw tensor size overflow" => KarError::Format("KAR raw tensor size overflow"),
        "KAR scale byte count overflow" => KarError::Format("KAR scale byte count overflow"),
        "KAR scale count overflow" => KarError::Format("KAR scale count overflow"),
        "KAR scale offset overflow" => KarError::Format("KAR scale offset overflow"),
        "KAR source identity differs from verified manifest shards" => {
            KarError::Format("KAR source identity differs from verified manifest shards")
        }
        "KAR string table overflow" => KarError::Format("KAR string table overflow"),
        "KAR tensor bit count overflow" => KarError::Format("KAR tensor bit count overflow"),
        "KAR tensor element count mismatch" => {
            KarError::Format("KAR tensor element count mismatch")
        }
        "KAR tensor is too large" => KarError::Format("KAR tensor is too large"),
        "KAR tensor name is not UTF-8" => KarError::Format("KAR tensor name is not UTF-8"),
        "KAR tensor section overflow" => KarError::Format("KAR tensor section overflow"),
        "KAR tensor sections are not contiguous or bounded" => {
            KarError::Format("KAR tensor sections are not contiguous or bounded")
        }
        "KAR tensor shape overflow" => KarError::Format("KAR tensor shape overflow"),
        "KARCHIV2" => KarError::Format("KARCHIV2"),
        "duplicate KAR tensor name" => KarError::Format("duplicate KAR tensor name"),
        "invalid KAR byte order or record size" => {
            KarError::Format("invalid KAR byte order or record size")
        }
        "invalid KAR flags, digest algorithm, or element counts" => {
            KarError::Format("invalid KAR flags, digest algorithm, or element counts")
        }
        "invalid KAR metadata offsets or alignment" => {
            KarError::Format("invalid KAR metadata offsets or alignment")
        }
        "invalid KAR nested tensor parameters" => {
            KarError::Format("invalid KAR nested tensor parameters")
        }
        "invalid KAR nested tensor section layout" => {
            KarError::Format("invalid KAR nested tensor section layout")
        }
        "invalid KAR raw tensor metadata" => KarError::Format("invalid KAR raw tensor metadata"),
        "invalid KAR tensor name bounds" => KarError::Format("invalid KAR tensor name bounds"),
        "invalid KAR unused dimension" => KarError::Format("invalid KAR unused dimension"),
        "source manifest contains an invalid file name" => {
            KarError::Format("source manifest contains an invalid file name")
        }
        "unsupported KAR archive magic or version" => {
            KarError::Format("unsupported KAR archive magic or version")
        }
        "unsupported KAR tensor layout" => KarError::Format("unsupported KAR tensor layout"),
        _ => KarError::Io(std::io::Error::other(error)),
    }
}

impl KarTensorSource {
    /// The bytes libkar::kar_reserve stages for this record at the requested
    /// level. RAW records have no precision dial and always stage in full.
    pub fn gpu_resident_bytes(&self, level: u8) -> Result<u64, KarError> {
        if self.storage_class == 1 {
            return Ok(self.section_bytes);
        }
        if !(1..=8).contains(&level) || level < self.planes_min || level > self.planes_max {
            return Err(KarError::Profile("KAR level is outside its supported dial"));
        }
        self.planes_offset
            .checked_sub(self.section_offset)
            .and_then(|prefix| {
                prefix.checked_add(u64::from(level) * u64::from(self.plane_stride_bytes))
            })
            .filter(|bytes| *bytes <= self.section_bytes)
            .ok_or(KarError::Range("invalid KAR GPU prefix size"))
    }

    pub fn gpu_decode_bytes(&self) -> Result<u64, KarError> {
        self.n_elements
            .checked_mul(4)
            .ok_or(KarError::Range("KAR F32 decode size overflow"))
    }

    /// One-row output size for a geometrically addressable NESTED table.
    /// Whether the model can consume only selected rows is a separate question.
    pub fn gpu_one_row_decode_bytes(&self) -> Option<u64> {
        let row_len = *self.dimensions.first()?;
        if self.storage_class == 0
            && self.dimensions.len() >= 2
            && row_len.is_multiple_of(32)
            && row_len <= u32::MAX as u64
            && self.n_elements > row_len
            && self.n_elements.is_multiple_of(row_len)
        {
            row_len.checked_mul(4)
        } else {
            None
        }
    }
}
impl KarInspection {
    pub fn inspect(file: File) -> Result<Self, KarError> {
        let Parsed {
            summary,
            file,
            sections,
            sources,
            directory,
            payload_offset,
            metadata_bytes,
        } = inspect_file(file).map_err(typed)?;
        Ok(Self {
            summary,
            file,
            sections,
            sources,
            directory,
            payload_offset,
            metadata_bytes,
        })
    }
    pub fn summary(&self) -> &KarSummary {
        &self.summary
    }
    pub fn tensor_sources(&self) -> &[KarTensorSource] {
        &self.sources
    }
    pub fn verify_payloads(&mut self) -> Result<(), KarError> {
        let mut buffer = Vec::new();
        buffer
            .try_reserve_exact(8 * 1024 * 1024)
            .map_err(|_| KarError::Allocation)?;
        buffer.resize(8 * 1024 * 1024, 0);
        for section in &self.sections {
            self.file
                .seek(SeekFrom::Start(section.offset))
                .map_err(KarError::Io)?;
            let mut remaining = section.bytes;
            let mut crc = !0u32;
            while remaining > 0 {
                let n = remaining.min(buffer.len() as u64) as usize;
                self.file
                    .read_exact(&mut buffer[..n])
                    .map_err(KarError::Io)?;
                crc = crc32_step(crc, &buffer[..n]);
                remaining -= n as u64;
            }
            if !crc != section.crc32 {
                return Err(KarError::Integrity("KAR payload CRC-32 mismatch"));
            }
        }
        Ok(())
    }
    pub(super) fn verify_integrity(&mut self, bytes: u64, pin: &[u8; 32]) -> Result<(), KarError> {
        verify_integrity_pipelined(&self.file, &self.sections, bytes, pin)
    }
    pub fn decode_range(
        &mut self,
        name: &str,
        level: u8,
        start: usize,
        count: usize,
        decoder: ScalarDecoder,
    ) -> Result<Vec<f32>, KarError> {
        let index = self
            .sources
            .iter()
            .position(|s| s.name == name)
            .ok_or(KarError::Range("KAR tensor not found"))?;
        let record: [u8; RECORD_BYTES] = self.directory
            [index * RECORD_BYTES..(index + 1) * RECORD_BYTES]
            .try_into()
            .expect("validated directory");
        decode_record_range(&mut self.file, &record, level, start, count, decoder).map_err(typed)
    }
    /// Trusted-owner contract, not an OS/stat check: the caller establishes that
    /// the retained inode has been immutable since inspection and remains so
    /// for the entire binding lifetime. A read-only descriptor alone is insufficient.
    pub fn into_owner_controlled(self) -> KarImmutableSource {
        KarImmutableSource { inspection: self }
    }
}
