//! Extents of the bytes the serve path reads, census and sparse verification over synthetic archives.
//! Miniature archives with the real layout rules (contiguous 256-aligned sections, nested bit-plane records, raw
//! records); no model bytes. They never qualify a serving capability.
use super::*;
use std::{
    io::{Seek, SeekFrom, Write},
    path::PathBuf,
    sync::atomic::{AtomicU64, Ordering},
};

const PAGE: u64 = 4096;

enum Kind {
    /// A PLE partition: dims `[160, rows]`, `stored` planes.
    Ple {
        rows: u64,
        stored: u8,
    },
    /// Another nested record (never read by the serve path).
    Nested {
        elements: u64,
        stored: u8,
    },
    Raw {
        elements: u64,
    },
}
struct Spec {
    name: &'static str,
    kind: Kind,
}

const PART0: &str = "ple.part0";
const PART1: &str = "ple.part1";

fn put16(b: &mut [u8], at: usize, v: u16) {
    b[at..at + 2].copy_from_slice(&v.to_le_bytes());
}
fn put32(b: &mut [u8], at: usize, v: u32) {
    b[at..at + 4].copy_from_slice(&v.to_le_bytes());
}
fn put64(b: &mut [u8], at: usize, v: u64) {
    b[at..at + 8].copy_from_slice(&v.to_le_bytes());
}

/// Where one record's section and sub-sections sit in the built archive.
struct SpecLayout {
    section: u64,
    bytes: u64,
    scales: u64,
    scales_bytes: u64,
    books: u64,
    books_bytes: u64,
    planes: u64,
    stride: u64,
    padded: u64,
    elements: u64,
    stored: u8,
    nested: bool,
}

fn nested_layout(cursor: u64, elements: u64, stored: u8) -> SpecLayout {
    let padded = round_up(elements, 32).unwrap();
    let scales_bytes = padded / 32 * 2;
    let books = round_up(cursor + scales_bytes, 16).unwrap();
    let books_bytes = (1u64 << (u32::from(stored) + 2)) - 4;
    let planes = round_up(books + books_bytes, 16).unwrap();
    let stride = round_up(padded / 32 * 4, 16).unwrap();
    let end = planes + u64::from(stored) * stride;
    SpecLayout {
        section: cursor,
        bytes: round_up(end - cursor, 256).unwrap(),
        scales: cursor,
        scales_bytes,
        books,
        books_bytes,
        planes,
        stride,
        padded,
        elements,
        stored,
        nested: true,
    }
}

fn raw_layout(cursor: u64, elements: u64) -> SpecLayout {
    SpecLayout {
        section: cursor,
        bytes: round_up(elements * 4, 256).unwrap(),
        scales: 0,
        scales_bytes: 0,
        books: 0,
        books_bytes: 0,
        planes: 0,
        stride: 0,
        padded: elements,
        elements,
        stored: 0,
        nested: false,
    }
}

fn spec_layouts(specs: &[Spec], payload_offset: u64) -> Vec<SpecLayout> {
    let mut layouts = Vec::new();
    let mut cursor = payload_offset;
    for s in specs {
        let l = match s.kind {
            Kind::Ple { rows, stored } => nested_layout(cursor, rows * 160, stored),
            Kind::Nested { elements, stored } => nested_layout(cursor, elements, stored),
            Kind::Raw { elements } => raw_layout(cursor, elements),
        };
        cursor += l.bytes;
        layouts.push(l);
    }
    layouts
}

/// The NUL-terminated record names and where each starts.
fn names_table(specs: &[Spec]) -> (Vec<u8>, Vec<usize>) {
    let mut names = Vec::new();
    let mut name_at = Vec::new();
    for s in specs {
        name_at.push(names.len());
        names.extend_from_slice(s.name.as_bytes());
        names.push(0);
    }
    (names, name_at)
}

/// The fixed offsets of the archive's header, directory, string table and payload.
struct Frame {
    count: usize,
    directory_offset: u64,
    string_offset: u64,
    names_len: u64,
    payload_offset: u64,
    archive_bytes: u64,
}

fn write_header(b: &mut [u8], f: &Frame) {
    b[..8].copy_from_slice(b"KARCHIV2");
    put32(b, 8, 2);
    put32(b, 12, 0x0403_0201);
    put32(b, 16, 256);
    put32(b, 20, 192);
    put64(b, 24, f.directory_offset);
    put32(b, 32, f.count as u32);
    put64(b, 40, f.string_offset);
    put64(b, 48, f.names_len);
    put64(b, 56, f.payload_offset);
    put64(b, 64, f.archive_bytes);
}

/// Sums over the records written so far.
struct Totals {
    total: u64,
    bits: u64,
    min_planes: u8,
    max_planes: u8,
    f32_offset: u64,
}

fn write_nested_fields(b: &mut [u8], r: usize, l: &SpecLayout, totals: &mut Totals) {
    b[r + 42] = l.stored;
    b[r + 43] = 1;
    b[r + 44] = l.stored;
    b[r + 45] = 0;
    put16(b, r + 46, 32);
    put64(b, r + 64, l.scales);
    put64(b, r + 72, l.scales_bytes);
    put64(b, r + 80, l.books);
    put64(b, r + 88, l.books_bytes);
    put64(b, r + 96, l.planes);
    put32(b, r + 104, l.stride as u32);
    totals.bits += u64::from(l.stored) * l.padded + l.padded / 32 * 16;
    totals.min_planes = totals.min_planes.min(1);
    totals.max_planes = totals.max_planes.max(l.stored);
}

/// One directory entry: the spec, its layout, the index and the offset of its name.
struct RecordAt<'a> {
    index: usize,
    spec: &'a Spec,
    layout: &'a SpecLayout,
    name_at: usize,
    directory_offset: u64,
}

fn write_record(b: &mut [u8], rec: &RecordAt<'_>, totals: &mut Totals) {
    let (i, s, l) = (rec.index, rec.spec, rec.layout);
    let r = (rec.directory_offset as usize) + i * 192;
    put32(b, r, rec.name_at as u32);
    put16(b, r + 4, s.name.len() as u16);
    let dims: Vec<u64> = match s.kind {
        Kind::Ple { rows, .. } => vec![160, rows],
        _ => vec![l.elements],
    };
    b[r + 6] = dims.len() as u8;
    b[r + 7] = u8::from(!l.nested);
    for d in 0..4 {
        put64(b, r + 8 + d * 8, dims.get(d).copied().unwrap_or(1));
    }
    put64(b, r + 48, l.elements);
    put64(b, r + 56, l.padded);
    put32(b, r + 108, 0);
    put64(b, r + 112, l.section);
    put64(b, r + 120, l.bytes);
    b[r + 128..r + 160].fill(0x22 + i as u8);
    put64(b, r + 160, totals.f32_offset);
    totals.f32_offset += l.elements * 4;
    if l.nested {
        write_nested_fields(b, r, l, totals);
    }
    totals.total += l.elements;
    let crc = crc32(&b[l.section as usize..(l.section + l.bytes) as usize]);
    put32(b, r + 108, crc);
}

fn write_trailer(b: &mut [u8], f: &Frame, names: &[u8], totals: &Totals) {
    let (string_offset, n, archive_bytes) = (f.string_offset, f.count, f.archive_bytes);
    put64(b, 72, totals.total);
    put64(b, 80, totals.bits);
    put64(b, 88, totals.total);
    b[96..104].copy_from_slice(&(archive_bytes as f64 * 8.0 / totals.total as f64).to_le_bytes());
    b[104] = if totals.min_planes == u8::MAX { 0 } else { totals.min_planes };
    b[105] = totals.max_planes;
    b[106] = 1;
    put64(b, 120, totals.f32_offset);
    b[128..160].fill(0x11);
    let mut hash = Sha256::new();
    hash.update(&b[string_offset as usize..string_offset as usize + names.len()]);
    hash.update(&b[256..256 + 192 * n]);
    let digest = hash.finalize();
    b[160..192].copy_from_slice(&digest);
    let crc = crc32(&b[..192]);
    put32(b, 192, crc);
}

/// Pseudo-random payload bytes, all below 0x70.
fn fill_payload(payload: &mut [u8]) {
    let mut x = 0x9E37_79B9_7F4A_7C15u64;
    for byte in payload {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        *byte = (x % 0x70) as u8;
    }
}

/// Build an archive. Every payload byte is below 0x70, so no f16 word reads as non-finite whatever its alignment.
fn build(specs: &[Spec]) -> Vec<u8> {
    let (names, name_at) = names_table(specs);
    let directory_offset = 256u64;
    let string_offset = round_up(directory_offset + 192 * specs.len() as u64, 64).unwrap();
    let payload_offset = round_up(string_offset + names.len() as u64, 256).unwrap();
    // section sizes
    let layouts = spec_layouts(specs, payload_offset);
    let archive_bytes = payload_offset + layouts.iter().map(|l| l.bytes).sum::<u64>();
    let frame = Frame {
        count: specs.len(),
        directory_offset,
        string_offset,
        names_len: names.len() as u64,
        payload_offset,
        archive_bytes,
    };
    let mut b = vec![0u8; archive_bytes as usize];
    fill_payload(&mut b[payload_offset as usize..]);
    write_header(&mut b, &frame);
    b[string_offset as usize..string_offset as usize + names.len()].copy_from_slice(&names);
    let mut totals = Totals { total: 0, bits: 0, min_planes: u8::MAX, max_planes: 0, f32_offset: 0 };
    for (i, (spec, layout)) in specs.iter().zip(&layouts).enumerate() {
        let rec = RecordAt { index: i, spec, layout, name_at: name_at[i], directory_offset };
        write_record(&mut b, &rec, &mut totals);
    }
    write_trailer(&mut b, &frame, &names, &totals);
    b
}

fn standard() -> Vec<Spec> {
    vec![
        Spec { name: "dense.big", kind: Kind::Nested { elements: 60_000, stored: 2 } },
        Spec { name: "norm.raw", kind: Kind::Raw { elements: 5_000 } },
        Spec { name: PART0, kind: Kind::Ple { rows: 1000, stored: 3 } },
        Spec { name: PART1, kind: Kind::Ple { rows: 777, stored: 2 } },
        Spec { name: "tail.nested", kind: Kind::Nested { elements: 30_000, stored: 3 } },
    ]
}

struct Temp(PathBuf);
impl Temp {
    fn new(tag: &str) -> Self {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        Temp(std::env::temp_dir().join(format!(
            "leleka-extents-{tag}-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        )))
    }
    fn file(tag: &str, bytes: &[u8]) -> Self {
        let t = Self::new(tag);
        std::fs::write(&t.0, bytes).unwrap();
        t
    }
    fn open(&self) -> File {
        File::open(&self.0).unwrap()
    }
}
impl Drop for Temp {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

/// A sparse copy of `bytes`: the final length, and only the extents written.
fn sparse_copy(tag: &str, bytes: &[u8], extents: &[Extent]) -> Temp {
    let t = Temp::new(tag);
    let mut f = std::fs::OpenOptions::new().write(true).create_new(true).open(&t.0).unwrap();
    f.set_len(bytes.len() as u64).unwrap();
    for e in extents {
        f.seek(SeekFrom::Start(e.offset)).unwrap();
        f.write_all(&bytes[e.offset as usize..e.end() as usize]).unwrap();
    }
    t
}

fn inspect(t: &Temp) -> KarInspection {
    KarInspection::inspect(t.open()).unwrap()
}

fn spec_for(bytes: &[u8], parts: &[(&str, u64, u64)]) -> KarPleProfileSpec {
    let mut row_base = 0;
    let mut out = Vec::new();
    for (name, rows, f32_offset) in parts {
        out.push(KarPlePartProvenance {
            name: (*name).into(),
            row_base,
            row_count: *rows,
            derived_f32_offset: *f32_offset,
            derived_f32_sha256: [0; 32],
        });
        row_base += rows;
    }
    KarPleProfileSpec {
        archive_bytes: bytes.len() as u64,
        archive_sha256: Sha256::digest(bytes).into(),
        provenance_sha256: [0x33; 32],
        virtual_f32_bytes: u64::from_le_bytes(bytes[120..128].try_into().unwrap()),
        virtual_f32_sha256: [0x11; 32],
        native_shard_sha256: [[0x44; 32], [0x55; 32]],
        parts: out,
    }
}

/// Provenance of the standard archive: record i carries digest `0x22 + i` and the running F32 offset.
fn standard_profile(bytes: &[u8]) -> KarPleProfile {
    let mut spec = spec_for(bytes, &[(PART0, 1000, 0), (PART1, 777, 0)]);
    let elements = [60_000u64, 5_000, 160_000, 124_320, 30_000];
    let offset = |i: usize| elements[..i].iter().sum::<u64>() * 4;
    spec.parts[0].derived_f32_offset = offset(2);
    spec.parts[0].derived_f32_sha256 = [0x22 + 2; 32];
    spec.parts[1].derived_f32_offset = offset(3);
    spec.parts[1].derived_f32_sha256 = [0x22 + 3; 32];
    KarPleProfile::with_total_rows(spec, 1777).unwrap()
}

#[path = "kar_extents/builder_makes_archives.rs"]
mod builder_makes_archives;
