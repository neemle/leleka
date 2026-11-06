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

/// Build an archive. Every payload byte is below 0x70, so no f16 word reads as non-finite whatever its alignment.
fn build(specs: &[Spec]) -> Vec<u8> {
    let n = specs.len();
    let mut names = Vec::new();
    let mut name_at = Vec::new();
    for s in specs {
        name_at.push(names.len());
        names.extend_from_slice(s.name.as_bytes());
        names.push(0);
    }
    let directory_offset = 256u64;
    let string_offset = round_up(directory_offset + 192 * n as u64, 64).unwrap();
    let payload_offset = round_up(string_offset + names.len() as u64, 256).unwrap();
    // section sizes
    struct Layout {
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
    let mut layouts = Vec::new();
    let mut cursor = payload_offset;
    for s in specs {
        let (elements, stored, nested) = match s.kind {
            Kind::Ple { rows, stored } => (rows * 160, stored, true),
            Kind::Nested { elements, stored } => (elements, stored, true),
            Kind::Raw { elements } => (elements, 0, false),
        };
        let l = if nested {
            let padded = round_up(elements, 32).unwrap();
            let scales_bytes = padded / 32 * 2;
            let books = round_up(cursor + scales_bytes, 16).unwrap();
            let books_bytes = (1u64 << (u32::from(stored) + 2)) - 4;
            let planes = round_up(books + books_bytes, 16).unwrap();
            let stride = round_up(padded / 32 * 4, 16).unwrap();
            let end = planes + u64::from(stored) * stride;
            Layout {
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
                nested,
            }
        } else {
            Layout {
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
                nested,
            }
        };
        cursor += l.bytes;
        layouts.push(l);
    }
    let archive_bytes = cursor;
    let mut b = vec![0u8; archive_bytes as usize];
    let mut x = 0x9E37_79B9_7F4A_7C15u64;
    for byte in &mut b[payload_offset as usize..] {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        *byte = (x % 0x70) as u8;
    }
    b[..8].copy_from_slice(b"KARCHIV2");
    put32(&mut b, 8, 2);
    put32(&mut b, 12, 0x0403_0201);
    put32(&mut b, 16, 256);
    put32(&mut b, 20, 192);
    put64(&mut b, 24, directory_offset);
    put32(&mut b, 32, n as u32);
    put64(&mut b, 40, string_offset);
    put64(&mut b, 48, names.len() as u64);
    put64(&mut b, 56, payload_offset);
    put64(&mut b, 64, archive_bytes);
    b[string_offset as usize..string_offset as usize + names.len()].copy_from_slice(&names);
    let (mut total, mut bits) = (0u64, 0u64);
    let (mut min_planes, mut max_planes) = (u8::MAX, 0u8);
    let mut f32_offset = 0u64;
    for (i, (s, l)) in specs.iter().zip(&layouts).enumerate() {
        let r = (directory_offset as usize) + i * 192;
        put32(&mut b, r, name_at[i] as u32);
        put16(&mut b, r + 4, s.name.len() as u16);
        let dims: Vec<u64> = match s.kind {
            Kind::Ple { rows, .. } => vec![160, rows],
            _ => vec![l.elements],
        };
        b[r + 6] = dims.len() as u8;
        b[r + 7] = u8::from(!l.nested);
        for d in 0..4 {
            put64(&mut b, r + 8 + d * 8, dims.get(d).copied().unwrap_or(1));
        }
        put64(&mut b, r + 48, l.elements);
        put64(&mut b, r + 56, l.padded);
        put32(&mut b, r + 108, 0);
        put64(&mut b, r + 112, l.section);
        put64(&mut b, r + 120, l.bytes);
        b[r + 128..r + 160].fill(0x22 + i as u8);
        put64(&mut b, r + 160, f32_offset);
        f32_offset += l.elements * 4;
        if l.nested {
            b[r + 42] = l.stored;
            b[r + 43] = 1;
            b[r + 44] = l.stored;
            b[r + 45] = 0;
            put16(&mut b, r + 46, 32);
            put64(&mut b, r + 64, l.scales);
            put64(&mut b, r + 72, l.scales_bytes);
            put64(&mut b, r + 80, l.books);
            put64(&mut b, r + 88, l.books_bytes);
            put64(&mut b, r + 96, l.planes);
            put32(&mut b, r + 104, l.stride as u32);
            bits += u64::from(l.stored) * l.padded + l.padded / 32 * 16;
            min_planes = min_planes.min(1);
            max_planes = max_planes.max(l.stored);
        }
        total += l.elements;
        let crc = crc32(&b[l.section as usize..(l.section + l.bytes) as usize]);
        put32(&mut b, r + 108, crc);
    }
    put64(&mut b, 72, total);
    put64(&mut b, 80, bits);
    put64(&mut b, 88, total);
    b[96..104].copy_from_slice(&(archive_bytes as f64 * 8.0 / total as f64).to_le_bytes());
    b[104] = if min_planes == u8::MAX { 0 } else { min_planes };
    b[105] = max_planes;
    b[106] = 1;
    put64(&mut b, 120, f32_offset);
    b[128..160].fill(0x11);
    let mut hash = Sha256::new();
    hash.update(&b[string_offset as usize..string_offset as usize + names.len()]);
    hash.update(&b[256..256 + 192 * n]);
    let digest = hash.finalize();
    b[160..192].copy_from_slice(&digest);
    let crc = crc32(&b[..192]);
    put32(&mut b, 192, crc);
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
