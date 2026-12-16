//! Extent arithmetic of the serve read set: page-align and merge, cover and overlap tests, the pinned sparse-copy
//! SHA-256 over an extent list, and the exact byte ranges the serve path reads per PLE partition.

use super::{
    DOMAIN, Digest, EXTENT_ALIGN, Extent, HASH_CHUNK, KarError, KarNestedRecord, PLE_ROW_PLANE_BYTES,
    PLE_ROW_SCALE_BYTES, ServeReads, Sha256, VerifiedPart, read_at, round_up,
};

impl Extent {
    pub fn new(offset: u64, len: u64) -> Self {
        Self { offset, len }
    }
    pub fn end(&self) -> u64 {
        self.offset + self.len
    }
}

/// Total bytes of a list of extents.
pub fn extents_bytes(extents: &[Extent]) -> u64 {
    extents.iter().map(|e| e.len).sum()
}

/// Page-align (outwards) and merge. The result is sorted, disjoint and non-adjacent; the last extent is clamped to
/// `archive_bytes`. A range beyond the archive is an error; empty ranges are dropped.
pub fn normalize_extents(raw: &[Extent], archive_bytes: u64) -> Result<Vec<Extent>, KarError> {
    let mut ranges = Vec::new();
    ranges.try_reserve_exact(raw.len()).map_err(|_| KarError::Allocation)?;
    for e in raw.iter().filter(|e| e.len > 0) {
        let end = e
            .offset
            .checked_add(e.len)
            .filter(|end| *end <= archive_bytes)
            .ok_or(KarError::Range("KAR extent outside the archive"))?;
        let start = e.offset / EXTENT_ALIGN * EXTENT_ALIGN;
        let end = round_up(end, EXTENT_ALIGN).ok_or(KarError::Range("KAR extent overflow"))?.min(archive_bytes);
        ranges.push((start, end));
    }
    ranges.sort_unstable();
    let mut out: Vec<Extent> = Vec::with_capacity(ranges.len());
    for (start, end) in ranges {
        match out.last_mut() {
            Some(last) if start <= last.end() => {
                if end > last.end() {
                    last.len = end - last.offset;
                }
            }
            _ => out.push(Extent::new(start, end - start)),
        }
    }
    Ok(out)
}

/// Is `[offset, offset + len)` inside one extent of the sorted, disjoint list?
pub fn extents_cover(extents: &[Extent], offset: u64, len: u64) -> bool {
    if len == 0 {
        return true;
    }
    let Some(end) = offset.checked_add(len) else { return false };
    let index = extents.partition_point(|e| e.offset <= offset);
    index > 0 && extents[index - 1].end() >= end
}

/// Bytes of `extents` that fall inside `[offset, offset + len)`.
pub fn extents_overlap(extents: &[Extent], offset: u64, len: u64) -> u64 {
    let end = offset.saturating_add(len);
    extents.iter().map(|e| e.end().min(end).saturating_sub(e.offset.max(offset))).sum()
}

/// The pinned hash of a sparse copy: SHA-256 over the domain tag, the number of extents, `(offset, len)` of each, and
/// then the bytes of each extent in order. `read(offset, buffer)` must fill the buffer from the archive (or its sparse
/// copy); `progress(bytes)` is called after each chunk and may sleep to throttle the pass.
/// The SHA-256 state [digest_extents_with] hashes from before any extent byte: the domain tag, the number of
/// extents, and the (offset, len) of each. A caller already streaming the archive in increasing offset order can
/// feed the bytes of each extent itself, in that same order, and finalize the same digest without reading the extents
/// a second time.
pub fn extents_digest_state(extents: &[Extent]) -> Sha256 {
    let mut hash = Sha256::new();
    hash.update(DOMAIN);
    hash.update((extents.len() as u64).to_le_bytes());
    for e in extents {
        hash.update(e.offset.to_le_bytes());
        hash.update(e.len.to_le_bytes());
    }
    hash
}

/// [extents_digest_state] followed by the bytes of every extent, in list order.
pub fn digest_extents_with(
    extents: &[Extent],
    mut read: impl FnMut(u64, &mut [u8]) -> Result<(), KarError>,
    mut progress: impl FnMut(u64),
) -> Result<[u8; 32], KarError> {
    let mut hash = extents_digest_state(extents);
    let mut buffer = Vec::new();
    buffer.try_reserve_exact(HASH_CHUNK).map_err(|_| KarError::Allocation)?;
    buffer.resize(HASH_CHUNK, 0);
    for e in extents {
        let mut done = 0u64;
        while done < e.len {
            let n = (e.len - done).min(HASH_CHUNK as u64) as usize;
            read(e.offset + done, &mut buffer[..n])?;
            hash.update(&buffer[..n]);
            done += n as u64;
            progress(n as u64);
        }
    }
    Ok(hash.finalize().into())
}

/// [`digest_extents_with`] over a file (positional reads).
pub fn digest_extents(
    file: &std::fs::File,
    extents: &[Extent],
    progress: impl FnMut(u64),
) -> Result<[u8; 32], KarError> {
    digest_extents_with(extents, |offset, buffer| read_at(file, offset, buffer), progress)
}

impl VerifiedPart {
    /// The bytes `read_rows_chunk` reads for this partition: the scales, and the first [`PLE_PLANES`] planes.
    pub(in super::super) fn reads(&self) -> Result<[Extent; 3], KarError> {
        let rows = self.row_count;
        let plane_bytes = rows.checked_mul(PLE_ROW_PLANE_BYTES).ok_or(KarError::Range("KAR PLE plane overflow"))?;
        let scale_bytes = rows.checked_mul(PLE_ROW_SCALE_BYTES).ok_or(KarError::Range("KAR PLE scale overflow"))?;
        let plane = |k: u64| -> Result<Extent, KarError> {
            let at = k
                .checked_mul(self.stride)
                .and_then(|n| self.planes.checked_add(n))
                .ok_or(KarError::Range("KAR PLE plane overflow"))?;
            Ok(Extent::new(at, plane_bytes))
        };
        Ok([Extent::new(self.scales, scale_bytes), plane(0)?, plane(1)?])
    }
}

/// Every range the serve path reads, exactly (not page-aligned): the metadata `[0, payload_offset)`, the two-word
/// books the verifier reads, and the rows of the PLE partitions.
pub(in super::super) fn exact_reads(
    payload_offset: u64,
    parts: &[VerifiedPart],
    book_at: &[u64],
) -> Result<Vec<Extent>, KarError> {
    let mut out = vec![Extent::new(0, payload_offset)];
    for (part, book) in parts.iter().zip(book_at) {
        out.extend(part.reads()?);
        out.push(Extent::new(*book, 8));
    }
    Ok(out)
}

impl ServeReads {
    pub fn exact_bytes(&self) -> u64 {
        extents_bytes(&self.exact)
    }
    pub fn extent_bytes(&self) -> u64 {
        extents_bytes(&self.extents)
    }
}

pub(super) fn merge_exact(mut raw: Vec<Extent>) -> Vec<Extent> {
    raw.retain(|e| e.len > 0);
    raw.sort_unstable();
    let mut out: Vec<Extent> = Vec::with_capacity(raw.len());
    for e in raw {
        match out.last_mut() {
            Some(last) if e.offset <= last.end() => {
                if e.end() > last.end() {
                    last.len = e.end() - last.offset;
                }
            }
            _ => out.push(e),
        }
    }
    out
}

/// The `VerifiedPart` a PLE partition record yields (the same fields `VerifiedKarPleArtifact::verify` derives from the
/// raw directory bytes), plus the position of its first book.
pub(in super::super) fn part_from_record(
    record: &KarNestedRecord,
    row_base: u64,
) -> Result<(VerifiedPart, u64), KarError> {
    if record.dimensions.len() != 2
        || record.dimensions[0] != 160
        || record.group != 32
        || record.nesting != 0
        || record.planes_min > 2
        || record.planes_max < 2
        || record.planes_stored < 2
    {
        return Err(KarError::Profile("KAR PLE partition/source mapping mismatch"));
    }
    let part = VerifiedPart {
        row_base,
        row_count: record.dimensions[1],
        scales: record.scales_offset,
        planes: record.planes_offset,
        stride: u64::from(record.plane_stride_bytes),
    };
    let book = record.books_offset.checked_add(4).ok_or(KarError::Range("KAR PLE book overflow"))?;
    Ok((part, book))
}
