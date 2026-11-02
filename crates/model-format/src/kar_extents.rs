//! Which bytes of the pinned KAR archive the serve path reads, as a list of extents.
//!
//! Child module of `kar`. The Original serve path reads exactly one thing from the 55.3 GB archive: the rows of the
//! PLE n-gram table (`read_rows_chunk`: 10 bytes of scales and two 20-byte plane rows per row), plus the header, the
//! directory and the two small books it needs at load. Everything else (the level-2 re-encoding of the other shard-0
//! tensors) is never read. This module names the read bytes:
//!
//! * [`KarInspection::serve_reads`] derives them from the directory alone (header, names and directory are read; no
//!   payload byte is), from the same [`VerifiedPart`] geometry the row reader uses, so the list cannot drift from
//!   what `read_rows_chunk` touches (a test reads every row of a synthetic archive through a copy that holds *only*
//!   the extents);
//! * [`normalize_extents`] widens them to whole 4 KiB pages (a sparse memfd allocates pages, never bytes) and merges;
//! * [`digest_extents_with`] is the pinned hash of a sparse copy: SHA-256 over a domain tag, the extent list and the
//!   bytes of the extents, in order;
//! * [`KarCensus`] is the read-only report `examples/kar_census.rs` prints.

use super::{
    KarError, KarInspection, KarNestedRecord, PLE_ROWS, Sha256, VerifiedPart, read_at, round_up,
};
use sha2::Digest;
use std::fmt::Write as _;

/// Granularity of a sparse copy: the page size of the memfd (and of `mlock`).
pub const EXTENT_ALIGN: u64 = 4096;

/// The two partitions of the pinned `per_layer_token_embd.weight` (order = row order).
pub const PLE_PART_NAMES: [&str; 2] = [
    "per_layer_token_embd.weight#strata-part-001-of-002",
    "per_layer_token_embd.weight#strata-part-002-of-002",
];

/// Bytes the serve path reads per PLE row: scales (5 f16 words) and two bit-plane rows (5 words each).
pub const PLE_ROW_SCALE_BYTES: u64 = 10;
pub const PLE_ROW_PLANE_BYTES: u64 = 20;
/// Planes the serve path reads (level 2).
pub const PLE_PLANES: u64 = 2;

/// SHA-256 of the extents of the pinned archive (see [`digest_extents_with`]): 2 extents, 16,000,348,672 bytes, measured on the
/// real archive file on the 5090 server (2026-11-02, `kar_census ARCHIVE --hash-extents`, 161.9 s at <= 300 MiB/s) -- the file
/// that every holder job copies and whose full SHA-256 the engine checks on each of those copies. Hex:
/// 7568b1211419a7c10a9b39a86230f75b7fa9c02839e36c9b5f2494ec7af72143. While it is all zero a sparse copy is refused unless the
/// operator supplies the digest explicitly.
pub const PLE_EXTENTS_SHA256: [u8; 32] = [
    117, 104, 177, 33, 20, 25, 167, 193, 10, 155, 57, 168, 98, 48, 247, 91, 127, 169, 192, 40, 57, 227, 108, 155, 95, 36, 148, 236, 122,
    247, 33, 67,
];

const DOMAIN: &[u8] = b"leleka-kar-extents-v1\0";
const HASH_CHUNK: usize = 8 << 20;

/// A byte range of the archive.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct Extent {
    pub offset: u64,
    pub len: u64,
}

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
    ranges
        .try_reserve_exact(raw.len())
        .map_err(|_| KarError::Allocation)?;
    for e in raw.iter().filter(|e| e.len > 0) {
        let end = e
            .offset
            .checked_add(e.len)
            .filter(|end| *end <= archive_bytes)
            .ok_or(KarError::Range("KAR extent outside the archive"))?;
        let start = e.offset / EXTENT_ALIGN * EXTENT_ALIGN;
        let end = round_up(end, EXTENT_ALIGN)
            .ok_or(KarError::Range("KAR extent overflow"))?
            .min(archive_bytes);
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
    extents
        .iter()
        .map(|e| e.end().min(end).saturating_sub(e.offset.max(offset)))
        .sum()
}

/// The pinned hash of a sparse copy: SHA-256 over the domain tag, the number of extents, `(offset, len)` of each, and
/// then the bytes of each extent in order. `read(offset, buffer)` must fill the buffer from the archive (or its sparse
/// copy); `progress(bytes)` is called after each chunk and may sleep to throttle the pass.
pub fn digest_extents_with(
    extents: &[Extent],
    mut read: impl FnMut(u64, &mut [u8]) -> Result<(), KarError>,
    mut progress: impl FnMut(u64),
) -> Result<[u8; 32], KarError> {
    let mut hash = Sha256::new();
    hash.update(DOMAIN);
    hash.update((extents.len() as u64).to_le_bytes());
    for e in extents {
        hash.update(e.offset.to_le_bytes());
        hash.update(e.len.to_le_bytes());
    }
    let mut buffer = Vec::new();
    buffer
        .try_reserve_exact(HASH_CHUNK)
        .map_err(|_| KarError::Allocation)?;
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
    pub(super) fn reads(&self) -> Result<[Extent; 3], KarError> {
        let rows = self.row_count;
        let plane_bytes = rows
            .checked_mul(PLE_ROW_PLANE_BYTES)
            .ok_or(KarError::Range("KAR PLE plane overflow"))?;
        let scale_bytes = rows
            .checked_mul(PLE_ROW_SCALE_BYTES)
            .ok_or(KarError::Range("KAR PLE scale overflow"))?;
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
pub(super) fn exact_reads(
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

/// One partition of the PLE table as the census sees it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PartReads {
    pub name: String,
    pub rows: u64,
    pub scales: Extent,
    pub planes: [Extent; 2],
    pub book: Extent,
}

/// What the serve path reads of an archive.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ServeReads {
    /// `[0, payload_offset)`: header, directory, names.
    pub metadata: Extent,
    pub parts: Vec<PartReads>,
    /// Exactly the bytes read, sorted and merged where they touch.
    pub exact: Vec<Extent>,
    /// The page-aligned form a sparse copy holds.
    pub extents: Vec<Extent>,
}

impl ServeReads {
    pub fn exact_bytes(&self) -> u64 {
        extents_bytes(&self.exact)
    }
    pub fn extent_bytes(&self) -> u64 {
        extents_bytes(&self.extents)
    }
}

fn merge_exact(mut raw: Vec<Extent>) -> Vec<Extent> {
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
pub(super) fn part_from_record(record: &KarNestedRecord, row_base: u64) -> Result<(VerifiedPart, u64), KarError> {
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
    let book = record
        .books_offset
        .checked_add(4)
        .ok_or(KarError::Range("KAR PLE book overflow"))?;
    Ok((part, book))
}

impl KarInspection {
    /// Offset of the first tensor section; everything before it is header, directory and names.
    pub fn payload_offset(&self) -> u64 {
        self.payload_offset
    }

    /// What the serve path reads of this archive, derived from the directory alone. `part_names` are the PLE
    /// partitions in row order ([`PLE_PART_NAMES`] for the pinned archive).
    pub fn serve_reads(&self, part_names: &[&str]) -> Result<ServeReads, KarError> {
        let mut parts = Vec::new();
        let mut verified = Vec::new();
        let mut books = Vec::new();
        let mut row_base = 0u64;
        for name in part_names {
            let record = self.nested_record(name)?;
            let (part, book) = part_from_record(&record, row_base)?;
            row_base = row_base
                .checked_add(part.row_count)
                .ok_or(KarError::Range("KAR PLE row count overflow"))?;
            let [scales, p0, p1] = part.reads()?;
            parts.push(PartReads {
                name: record.name.clone(),
                rows: part.row_count,
                scales,
                planes: [p0, p1],
                book: Extent::new(book, 8),
            });
            verified.push(part);
            books.push(book);
        }
        let archive_bytes = self.summary.archive_bytes;
        let raw = exact_reads(self.payload_offset, &verified, &books)?;
        let exact = merge_exact(raw.clone());
        let extents = normalize_extents(&raw, archive_bytes)?;
        Ok(ServeReads {
            metadata: Extent::new(0, self.payload_offset),
            parts,
            exact,
            extents,
        })
    }

    /// The read-only report of the directory: every record, the class of each, what the serve path reads of it.
    pub fn census(&self, part_names: &[&str]) -> Result<KarCensus, KarError> {
        let serve = self.serve_reads(part_names)?;
        let nested = self.nested_records()?;
        let mut records = Vec::with_capacity(self.sources.len());
        for source in &self.sources {
            let ple = serve.parts.iter().find(|p| p.name == source.name);
            let stored = nested
                .iter()
                .find(|n| n.name == source.name)
                .map(|n| n.planes_stored);
            let class = match (ple.is_some(), source.storage_class) {
                (true, _) => RecordClass::PleRows,
                (false, 0) => RecordClass::NestedUnread,
                (false, _) => RecordClass::RawUnread,
            };
            let section = Extent::new(source.section_offset, source.section_bytes);
            records.push(CensusRecord {
                name: source.name.clone(),
                class,
                dimensions: source.dimensions.clone(),
                dtype: source.dtype,
                n_elements: source.n_elements,
                planes_stored: stored,
                section,
                exact_read_bytes: extents_overlap(&serve.exact, section.offset, section.len),
                extent_bytes: extents_overlap(&serve.extents, section.offset, section.len),
            });
        }
        Ok(KarCensus {
            archive_bytes: self.summary.archive_bytes,
            payload_offset: self.payload_offset,
            records,
            metadata_extent_bytes: extents_overlap(&serve.extents, 0, serve.metadata.len),
            serve,
        })
    }
}

/// What the serve path does with a record.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RecordClass {
    /// A PLE partition: `read_rows_chunk` reads its scales and two planes.
    PleRows,
    /// A nested (bit-plane) record the serve path never reads from the archive.
    NestedUnread,
    /// A raw record the serve path never reads from the archive.
    RawUnread,
}

impl RecordClass {
    pub fn label(self) -> &'static str {
        match self {
            Self::PleRows => "ple-rows (read)",
            Self::NestedUnread => "nested (never read)",
            Self::RawUnread => "raw (never read)",
        }
    }
}

#[derive(Clone, Debug)]
pub struct CensusRecord {
    pub name: String,
    pub class: RecordClass,
    pub dimensions: Vec<u64>,
    pub dtype: u8,
    pub n_elements: u64,
    /// Bit-planes physically stored (nested records).
    pub planes_stored: Option<u8>,
    pub section: Extent,
    /// Bytes of this section the serve path reads (exact).
    pub exact_read_bytes: u64,
    /// Bytes of this section a page-aligned sparse copy holds.
    pub extent_bytes: u64,
}

#[derive(Clone, Debug)]
pub struct KarCensus {
    pub archive_bytes: u64,
    pub payload_offset: u64,
    pub records: Vec<CensusRecord>,
    pub serve: ServeReads,
    /// Page-aligned bytes the sparse copy holds inside `[0, payload_offset)`.
    pub metadata_extent_bytes: u64,
}

/// Totals of one class.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ClassTotals {
    pub records: u64,
    pub elements: u64,
    pub section_bytes: u64,
    pub exact_read_bytes: u64,
    pub extent_bytes: u64,
}

impl KarCensus {
    pub fn totals(&self, class: RecordClass) -> ClassTotals {
        let mut t = ClassTotals::default();
        for r in self.records.iter().filter(|r| r.class == class) {
            t.records += 1;
            t.elements += r.n_elements;
            t.section_bytes += r.section.len;
            t.exact_read_bytes += r.exact_read_bytes;
            t.extent_bytes += r.extent_bytes;
        }
        t
    }

    /// Bytes of the archive that no sparse copy needs.
    pub fn unread_extent_bytes(&self) -> u64 {
        self.archive_bytes - self.serve.extent_bytes()
    }

    /// Render the report. `all_records` lists every record (otherwise only the totals and the PLE partitions).
    pub fn render(&self, all_records: bool) -> String {
        let gib = |b: u64| b as f64 / (1u64 << 30) as f64;
        let pct = |part: u64, whole: u64| 100.0 * part as f64 / whole.max(1) as f64;
        let mut out = String::new();
        let _ = writeln!(out, "archive_bytes={}", self.archive_bytes);
        let _ = writeln!(out, "tensor_records={}", self.records.len());
        let _ = writeln!(
            out,
            "metadata: header+directory+names = [0, {}) = {} bytes (page-aligned copy: {} bytes)",
            self.payload_offset, self.payload_offset, self.metadata_extent_bytes
        );
        if all_records {
            let _ = writeln!(out, "\n# index  class                section_offset   section_bytes  elements  planes  read_exact  in_sparse_copy  name  dims");
            for (i, r) in self.records.iter().enumerate() {
                let _ = writeln!(
                    out,
                    "{i:>5}  {:<20} {:>16} {:>15} {:>14} {:>6} {:>12} {:>14}  {}  {:?}",
                    r.class.label(),
                    r.section.offset,
                    r.section.len,
                    r.n_elements,
                    r.planes_stored.map_or("raw".to_owned(), |p| p.to_string()),
                    r.exact_read_bytes,
                    r.extent_bytes,
                    r.name,
                    r.dimensions
                );
            }
        } else {
            for (i, r) in self.records.iter().enumerate().filter(|(_, r)| r.class == RecordClass::PleRows) {
                let _ = writeln!(
                    out,
                    "ple record {i}: {} section [{}, +{}) read_exact={} in_sparse_copy={}",
                    r.name, r.section.offset, r.section.len, r.exact_read_bytes, r.extent_bytes
                );
            }
        }
        let _ = writeln!(out, "\n# totals per kind");
        let _ = writeln!(out, "kind                  records       elements    section_bytes  read_exact_bytes  sparse_copy_bytes");
        for class in [RecordClass::PleRows, RecordClass::NestedUnread, RecordClass::RawUnread] {
            let t = self.totals(class);
            let _ = writeln!(
                out,
                "{:<20} {:>8} {:>14} {:>16} {:>17} {:>18}",
                class.label(),
                t.records,
                t.elements,
                t.section_bytes,
                t.exact_read_bytes,
                t.extent_bytes
            );
        }
        let _ = writeln!(out, "\n# serve path reads (derived from the same geometry as read_rows_chunk)");
        for p in &self.serve.parts {
            let _ = writeln!(
                out,
                "part {}: rows={} scales=[{}, +{}) plane0=[{}, +{}) plane1=[{}, +{}) book=[{}, +8)",
                p.name,
                p.rows,
                p.scales.offset,
                p.scales.len,
                p.planes[0].offset,
                p.planes[0].len,
                p.planes[1].offset,
                p.planes[1].len,
                p.book.offset
            );
        }
        let exact = self.serve.exact_bytes();
        let ext = self.serve.extent_bytes();
        let _ = writeln!(out, "serve_read_exact_bytes={exact} ({:.3} GiB, {:.2} % of the archive)", gib(exact), pct(exact, self.archive_bytes));
        let _ = writeln!(out, "sparse_copy_bytes={ext} ({:.3} GiB, {:.2} % of the archive) in {} extents", gib(ext), pct(ext, self.archive_bytes), self.serve.extents.len());
        let unread = self.unread_extent_bytes();
        let _ = writeln!(out, "never_read_bytes={unread} ({:.3} GiB, {:.2} % of the archive; archive minus the sparse copy)", gib(unread), pct(unread, self.archive_bytes));
        let nested = self.totals(RecordClass::NestedUnread);
        let raw = self.totals(RecordClass::RawUnread);
        let _ = writeln!(
            out,
            "unread_records_section_bytes={} (nested {} + raw {})",
            nested.section_bytes + raw.section_bytes,
            nested.section_bytes,
            raw.section_bytes
        );
        if let Some(first) = self.records.iter().find(|r| r.class == RecordClass::PleRows) {
            let _ = writeln!(
                out,
                "bytes_before_first_ple_section={} ({:.2} % of the archive)",
                first.section.offset,
                pct(first.section.offset, self.archive_bytes)
            );
        }
        let _ = writeln!(out, "ple_rows_expected={PLE_ROWS}");
        let _ = writeln!(out, "ple_rows_found={}", self.serve.parts.iter().map(|p| p.rows).sum::<u64>());
        out
    }
}
