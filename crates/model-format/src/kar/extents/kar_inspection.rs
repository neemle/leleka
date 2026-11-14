//! Read-only reports on a KAR archive directory: what the serve path reads (serve_reads), and the census that
//! classifies every record, totals the read and unread bytes and renders the text report.

use std::fmt::Write as _;
use super::{
    CensusRecord, ClassTotals, Extent, KarCensus, KarError, KarInspection, KarNestedRecord, KarTensorSource, PLE_ROWS,
    PartReads, RecordClass, ServeReads, exact_reads, extents_overlap, merge_exact, normalize_extents, part_from_record,
};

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
            row_base = row_base.checked_add(part.row_count).ok_or(KarError::Range("KAR PLE row count overflow"))?;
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
        Ok(ServeReads { metadata: Extent::new(0, self.payload_offset), parts, exact, extents })
    }

    /// The read-only report of the directory: every record, the class of each, what the serve path reads of it.
    pub fn census(&self, part_names: &[&str]) -> Result<KarCensus, KarError> {
        let serve = self.serve_reads(part_names)?;
        let nested = self.nested_records()?;
        let records = self.sources.iter().map(|source| census_record(source, &serve, &nested)).collect();
        Ok(KarCensus {
            archive_bytes: self.summary.archive_bytes,
            payload_offset: self.payload_offset,
            records,
            metadata_extent_bytes: extents_overlap(&serve.extents, 0, serve.metadata.len),
            serve,
        })
    }
}

/// The census line of one directory record.
fn census_record(source: &KarTensorSource, serve: &ServeReads, nested: &[KarNestedRecord]) -> CensusRecord {
    let ple = serve.parts.iter().find(|p| p.name == source.name);
    let stored = nested.iter().find(|n| n.name == source.name).map(|n| n.planes_stored);
    let class = match (ple.is_some(), source.storage_class) {
        (true, _) => RecordClass::PleRows,
        (false, 0) => RecordClass::NestedUnread,
        (false, _) => RecordClass::RawUnread,
    };
    let section = Extent::new(source.section_offset, source.section_bytes);
    CensusRecord {
        name: source.name.clone(),
        class,
        dimensions: source.dimensions.clone(),
        dtype: source.dtype,
        n_elements: source.n_elements,
        planes_stored: stored,
        section,
        exact_read_bytes: extents_overlap(&serve.exact, section.offset, section.len),
        extent_bytes: extents_overlap(&serve.extents, section.offset, section.len),
    }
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
        let mut out = String::new();
        let _ = writeln!(out, "archive_bytes={}", self.archive_bytes);
        let _ = writeln!(out, "tensor_records={}", self.records.len());
        let _ = writeln!(
            out,
            "metadata: header+directory+names = [0, {}) = {} bytes (page-aligned copy: {} bytes)",
            self.payload_offset, self.payload_offset, self.metadata_extent_bytes
        );
        if all_records {
            self.render_all_records(&mut out);
        } else {
            self.render_ple_records(&mut out);
        }
        self.render_totals(&mut out);
        self.render_serve_reads(&mut out);
        self.render_unread(&mut out);
        let _ = writeln!(out, "ple_rows_expected={PLE_ROWS}");
        let _ = writeln!(out, "ple_rows_found={}", self.serve.parts.iter().map(|p| p.rows).sum::<u64>());
        out
    }

    fn render_all_records(&self, out: &mut String) {
        let _ = writeln!(
            out,
            concat!(
                "\n# index  class                section_offset   section_bytes  elements  planes  read_exact  ",
                "in_sparse_copy  name  dims"
            )
        );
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
    }

    fn render_ple_records(&self, out: &mut String) {
        for (i, r) in self.records.iter().enumerate().filter(|(_, r)| r.class == RecordClass::PleRows) {
            let _ = writeln!(
                out,
                "ple record {i}: {} section [{}, +{}) read_exact={} in_sparse_copy={}",
                r.name, r.section.offset, r.section.len, r.exact_read_bytes, r.extent_bytes
            );
        }
    }

    fn render_totals(&self, out: &mut String) {
        let _ = writeln!(out, "\n# totals per kind");
        let _ = writeln!(
            out,
            "kind                  records       elements    section_bytes  read_exact_bytes  sparse_copy_bytes"
        );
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
    }

    fn render_serve_reads(&self, out: &mut String) {
        let _ = writeln!(out, "\n# serve path reads (derived from the same geometry as read_rows_chunk)");
        self.render_parts(out);
        let exact = self.serve.exact_bytes();
        let ext = self.serve.extent_bytes();
        let _ = writeln!(
            out,
            "serve_read_exact_bytes={exact} ({:.3} GiB, {:.2} % of the archive)",
            gib(exact),
            pct(exact, self.archive_bytes)
        );
        let _ = writeln!(
            out,
            "sparse_copy_bytes={ext} ({:.3} GiB, {:.2} % of the archive) in {} extents",
            gib(ext),
            pct(ext, self.archive_bytes),
            self.serve.extents.len()
        );
    }

    fn render_parts(&self, out: &mut String) {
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
    }

    fn render_unread(&self, out: &mut String) {
        let unread = self.unread_extent_bytes();
        let _ = writeln!(
            out,
            "never_read_bytes={unread} ({:.3} GiB, {:.2} % of the archive; archive minus the sparse copy)",
            gib(unread),
            pct(unread, self.archive_bytes)
        );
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
    }
}

fn gib(bytes: u64) -> f64 {
    bytes as f64 / (1u64 << 30) as f64
}

fn pct(part: u64, whole: u64) -> f64 {
    100.0 * part as f64 / whole.max(1) as f64
}
