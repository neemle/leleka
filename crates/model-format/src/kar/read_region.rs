//! Low-level KAR reads and integrity: bounded region reads, little-endian field readers, CRC-32, the per-section
//! SectionCrc, and the pipelined and reference SHA-256 plus CRC verification of a whole archive.

use super::{CRC32_SLICES, CRC32_TABLE, Digest, File, KarError, Read, Section, Seek, SeekFrom, Sha256};

pub(super) fn read_region(file: &mut File, offset: u64, length: usize) -> Result<Vec<u8>, String> {
    file.seek(SeekFrom::Start(offset)).map_err(|error| error.to_string())?;
    let mut bytes = Vec::new();
    bytes.try_reserve_exact(length).map_err(|_| "KAR allocation failed")?;
    bytes.resize(length, 0);
    file.read_exact(&mut bytes).map_err(|error| error.to_string())?;
    Ok(bytes)
}

pub(super) fn u16_at(bytes: &[u8], offset: usize) -> u16 {
    u16::from_le_bytes(bytes[offset..offset + 2].try_into().unwrap())
}

pub(super) fn u32_at(bytes: &[u8], offset: usize) -> u32 {
    u32::from_le_bytes(bytes[offset..offset + 4].try_into().unwrap())
}

pub(super) fn u64_at(bytes: &[u8], offset: usize) -> u64 {
    u64::from_le_bytes(bytes[offset..offset + 8].try_into().unwrap())
}

pub fn crc32(bytes: &[u8]) -> u32 {
    !crc32_step(!0u32, bytes)
}
pub fn crc32_step(mut crc: u32, bytes: &[u8]) -> u32 {
    let (blocks, tail) = bytes.as_chunks::<8>();
    for block in blocks {
        let first = u32::from_le_bytes([block[0], block[1], block[2], block[3]]) ^ crc;
        crc = CRC32_SLICES[6][(first & 255) as usize]
            ^ CRC32_SLICES[5][((first >> 8) & 255) as usize]
            ^ CRC32_SLICES[4][((first >> 16) & 255) as usize]
            ^ CRC32_SLICES[3][(first >> 24) as usize]
            ^ CRC32_SLICES[2][usize::from(block[4])]
            ^ CRC32_SLICES[1][usize::from(block[5])]
            ^ CRC32_SLICES[0][usize::from(block[6])]
            ^ CRC32_TABLE[usize::from(block[7])];
    }
    // Preserve the original scalar transition for all remaining zero to seven bytes.
    for &byte in tail {
        crc = (crc >> 8) ^ CRC32_TABLE[((crc ^ u32::from(byte)) & 255) as usize];
    }
    crc
}

/// Inspect has already admitted contiguous sections. Recheck their bounds here
/// before consuming bytes, including in the small streaming regression seam.
pub(super) fn integrity_sections(sections: &[Section], bytes: u64) -> Result<(), KarError> {
    let mut end = sections.first().map_or(bytes, |s| s.offset);
    for section in sections {
        if section.offset != end || section.bytes == 0 {
            return Err(KarError::Range("KAR integrity section bounds"));
        }
        end = end
            .checked_add(section.bytes)
            .filter(|end| *end <= bytes)
            .ok_or(KarError::Range("KAR integrity section bounds"))?;
    }
    if sections.is_empty() || end != bytes {
        return Err(KarError::Range("KAR integrity section bounds"));
    }
    Ok(())
}

/// The per-section CRC-32 state of an archive that is fed chunk by chunk, in order.
pub(super) struct SectionCrc<'a> {
    sections: &'a [Section],
    index: usize,
    total: u64,
    crc: u32,
    failed: bool,
}

impl<'a> SectionCrc<'a> {
    fn new(sections: &'a [Section]) -> Self {
        Self { sections, index: 0, total: 0, crc: !0u32, failed: false }
    }

    fn feed(&mut self, chunk: &[u8]) {
        let end = self.total + chunk.len() as u64;
        while let Some(section) = self.sections.get(self.index) {
            if section.offset >= end {
                break;
            }
            let section_end = section.offset + section.bytes; // Checked by integrity_sections.
            let start = self.total.max(section.offset);
            let stop = end.min(section_end);
            self.crc = crc32_step(self.crc, &chunk[(start - self.total) as usize..(stop - self.total) as usize]);
            if stop != section_end {
                break;
            }
            self.failed |= !self.crc != section.crc32;
            self.crc = !0u32;
            self.index += 1;
        }
        self.total = end;
    }
}

/// SHA first, then CRC: a CRC failure never shortcuts the full hash or changes SHA-first precedence.
fn integrity_verdict(total: u64, digest: Sha256, crc: &SectionCrc, bytes: u64, pin: &[u8; 32]) -> Result<(), KarError> {
    if total != bytes || digest.finalize().as_slice() != pin {
        return Err(KarError::Integrity("KAR full archive SHA-256 mismatch"));
    }
    if crc.failed || crc.index != crc.sections.len() {
        return Err(KarError::Integrity("KAR payload CRC-32 mismatch"));
    }
    Ok(())
}

type ChunkReceiver = std::sync::mpsc::Receiver<std::io::Result<std::sync::Arc<crate::readahead::Chunk>>>;

/// The production form of [`verify_integrity_stream`]: one reader thread keeps chunks coming, SHA-256 of the
/// whole archive runs on the calling thread and the per-section CRC-32 on a second one, so the pass costs the
/// slower of the two instead of the read plus both. Same verdicts, same precedence: a SHA mismatch (or a short
/// archive) is reported before a CRC failure, and a CRC failure never shortcuts the full hash.
pub(super) fn verify_integrity_pipelined(
    file: &File,
    sections: &[Section],
    bytes: u64,
    pin: &[u8; 32],
) -> Result<(), KarError> {
    integrity_sections(sections, bytes)?;
    let (digest, total, crc) =
        crate::readahead::with_read_ahead(file, 0, bytes, 2, |receivers| hash_and_crc(receivers, sections))?;
    integrity_verdict(total, digest, &crc, bytes, pin)
}

/// SHA-256 on this thread and the section CRCs on a second one, over the two receivers of one read-ahead.
fn hash_and_crc<'a>(
    mut receivers: Vec<ChunkReceiver>,
    sections: &'a [Section],
) -> Result<(Sha256, u64, SectionCrc<'a>), KarError> {
    let crc_rx = receivers.pop().expect("two receivers");
    let sha_rx = receivers.pop().expect("two receivers");
    std::thread::scope(|scope| {
        let crc_thread = scope.spawn(move || -> std::io::Result<SectionCrc<'a>> {
            let mut crc = SectionCrc::new(sections);
            for item in crc_rx {
                crc.feed(&item?[..]);
            }
            Ok(crc)
        });
        let (digest, total, read_error) = hash_chunks(sha_rx);
        let crc = crc_thread.join().expect("the CRC thread does not panic");
        match read_error {
            Some(error) => Err(KarError::Io(error)),
            None => crc.map(|c| (digest, total, c)).map_err(KarError::Io),
        }
    })
}

/// SHA-256 and byte count of the chunks up to the first read error (returned with them).
fn hash_chunks(receiver: ChunkReceiver) -> (Sha256, u64, Option<std::io::Error>) {
    let mut digest = Sha256::new();
    let mut total = 0u64;
    for item in receiver {
        match item {
            Ok(chunk) => {
                digest.update(&chunk[..]);
                total += chunk.len() as u64;
            }
            Err(error) => return (digest, total, Some(error)),
        }
    }
    (digest, total, None)
}

/// The reference scan (kept for the tests that pin its verdicts; production uses the pipelined form above).
#[cfg_attr(not(test), allow(dead_code))]
pub(super) fn verify_integrity_stream(
    file: &mut impl Read,
    sections: &[Section],
    bytes: u64,
    pin: &[u8; 32],
    buffer: &mut [u8],
) -> Result<(), KarError> {
    integrity_sections(sections, bytes)?;
    if buffer.is_empty() {
        return Err(KarError::Range("KAR integrity buffer is empty"));
    }
    let mut digest = Sha256::new();
    let mut crc = SectionCrc::new(sections);
    loop {
        let n = file.read(buffer).map_err(KarError::Io)?;
        if n == 0 {
            break;
        }
        if crc.total.checked_add(n as u64).is_none() {
            return Err(KarError::Range("KAR hash length overflow"));
        }
        digest.update(&buffer[..n]); // Metadata and padding belong to the SHA too.
        crc.feed(&buffer[..n]);
    }
    integrity_verdict(crc.total, digest, &crc, bytes, pin)
}

pub(super) fn round_up(value: u64, alignment: u64) -> Option<u64> {
    value.div_ceil(alignment).checked_mul(alignment)
}
