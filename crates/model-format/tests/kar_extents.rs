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
    Ple { rows: u64, stored: u8 },
    /// Another nested record (never read by the serve path).
    Nested { elements: u64, stored: u8 },
    Raw { elements: u64 },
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
        Temp(std::env::temp_dir().join(format!("leleka-extents-{tag}-{}-{}", std::process::id(), NEXT.fetch_add(1, Ordering::Relaxed))))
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

#[test]
fn the_builder_makes_archives_the_inspector_admits() {
    let bytes = build(&standard());
    let t = Temp::file("admit", &bytes);
    let i = inspect(&t);
    assert_eq!(i.summary().tensor_count, 5);
    assert_eq!(i.summary().archive_bytes, bytes.len() as u64);
    assert!(i.payload_offset().is_multiple_of(256) && i.payload_offset() < bytes.len() as u64);
}

#[test]
fn normalization_aligns_outwards_merges_and_clamps_to_the_archive() {
    let e = |o, l| Extent::new(o, l);
    // unaligned both ways
    assert_eq!(normalize_extents(&[e(5000, 100)], 1 << 20).unwrap(), [e(4096, 4096)]);
    // adjacent after alignment merge, overlapping merge, order does not matter, empty dropped
    assert_eq!(
        normalize_extents(&[e(9000, 3000), e(0, 4097), e(4096, 10), e(100, 0)], 1 << 20).unwrap(),
        [e(0, 12288)]
    );
    // a hole of at least one page keeps two extents
    assert_eq!(
        normalize_extents(&[e(0, 10), e(2 * PAGE, 10)], 1 << 20).unwrap(),
        [e(0, PAGE), e(2 * PAGE, PAGE)]
    );
    // the last page is clamped to the archive length
    assert_eq!(normalize_extents(&[e(8192, 100)], 8192 + 512).unwrap(), [e(8192, 512)]);
    // beyond the archive is refused
    assert!(normalize_extents(&[e(8192, 1000)], 8192 + 512).is_err());
    assert!(normalize_extents(&[e(u64::MAX - 1, 10)], u64::MAX).is_err());
    // cover and overlap
    let list = normalize_extents(&[e(0, 10), e(2 * PAGE, 10)], 1 << 20).unwrap();
    assert!(extents_cover(&list, 0, PAGE) && extents_cover(&list, 2 * PAGE + 5, 100) && extents_cover(&list, 7, 0));
    assert!(!extents_cover(&list, PAGE - 1, 2), "a range that crosses into the hole");
    assert!(!extents_cover(&list, PAGE, 1) && !extents_cover(&list, 3 * PAGE, 1) && !extents_cover(&[], 0, 1));
    assert_eq!(extents_overlap(&list, 100, 3 * PAGE), PAGE - 100 + PAGE);
    assert_eq!(extents_bytes(&list), 2 * PAGE);
}

#[test]
fn serve_reads_are_the_scales_and_two_planes_of_the_partitions_and_nothing_else() {
    let bytes = build(&standard());
    let t = Temp::file("reads", &bytes);
    let i = inspect(&t);
    let reads = i.serve_reads(&[PART0, PART1]).unwrap();
    for (p, rows) in reads.parts.iter().zip([1000u64, 777]) {
        let rec = i.nested_record(&p.name).unwrap();
        assert_eq!(p.rows, rows);
        assert_eq!(p.scales, Extent::new(rec.scales_offset, rows * 10));
        let stride = u64::from(rec.plane_stride_bytes);
        assert_eq!(p.planes[0], Extent::new(rec.planes_offset, rows * 20));
        assert_eq!(p.planes[1], Extent::new(rec.planes_offset + stride, rows * 20));
        assert_eq!(p.book, Extent::new(rec.books_offset + 4, 8));
    }
    // page aligned, sorted, disjoint
    assert!(reads.extents.iter().all(|e| e.offset % PAGE == 0 && (e.len % PAGE == 0 || e.end() == bytes.len() as u64)));
    assert!(reads.extents.windows(2).all(|w| w[0].end() < w[1].offset));
    // the metadata is in, the unread records are out (a page of slack at the edges is allowed)
    assert!(extents_cover(&reads.extents, 0, i.payload_offset()));
    let dense = i.nested_record("dense.big").unwrap();
    let tail = i.nested_record("tail.nested").unwrap();
    assert!(extents_overlap(&reads.extents, dense.section_offset, dense.section_bytes) <= PAGE);
    assert!(extents_overlap(&reads.extents, tail.section_offset, tail.section_bytes) <= PAGE);
    // the third stored plane of part 0 is a hole
    let p0 = i.nested_record(PART0).unwrap();
    let third = p0.planes_offset + 2 * u64::from(p0.plane_stride_bytes);
    assert!(!extents_cover(&reads.extents, third + PAGE, 100));
    // exact is no larger than the aligned form, and what is read is covered by it
    assert!(reads.exact_bytes() <= reads.extent_bytes());
    for e in &reads.exact {
        assert!(extents_cover(&reads.extents, e.offset, e.len));
    }
    // a missing partition or a non-PLE geometry is refused
    assert!(i.serve_reads(&[PART0, "nope"]).is_err());
    assert!(i.serve_reads(&["dense.big"]).is_err(), "dense.big is not [160, rows]");
}

#[test]
fn every_row_reads_the_same_bytes_through_a_copy_that_holds_only_the_extents() {
    let bytes = build(&standard());
    let full = Temp::file("full", &bytes);
    let reads = inspect(&full).serve_reads(&[PART0, PART1]).unwrap();
    let sparse = sparse_copy("sparse", &bytes, &reads.extents);
    // the copy really differs from the file in the holes
    let (a, b) = (std::fs::read(&full.0).unwrap(), std::fs::read(&sparse.0).unwrap());
    assert_ne!(a, b);
    let in_holes = (0..a.len() as u64).filter(|o| !extents_cover(&reads.extents, *o, 1)).count();
    assert!(in_holes > 50_000, "{in_holes}");
    assert!(a.iter().zip(&b).enumerate().all(|(o, (x, y))| x == y || !extents_cover(&reads.extents, o as u64, 1)));
    // the partitions as the row reader sees them
    let i = inspect(&full);
    let mut parts = Vec::new();
    let mut base = 0;
    for name in [PART0, PART1] {
        let (p, _) = extents::part_from_record(&i.nested_record(name).unwrap(), base).unwrap();
        base += p.row_count;
        parts.push(p);
    }
    let rows: Vec<u64> = (0..1777).collect();
    let mut want = vec![KarPleRowPacket { payload: [0; 50], partition: 0 }; rows.len()];
    let mut got = want.clone();
    read_rows_chunk(&full.open(), &parts, &rows, &mut want).unwrap();
    read_rows_chunk(&sparse.open(), &parts, &rows, &mut got).unwrap();
    assert!(want.iter().zip(&got).all(|(x, y)| x.payload == y.payload && x.partition == y.partition));
    assert_eq!((want[0].partition, want[1000].partition, want[999].partition, want[1776].partition), (0, 1, 0, 1), "the seam");
    assert!(want.iter().any(|p| p.payload.iter().any(|b| *b != 0)));
}

#[test]
fn the_census_totals_every_record_once_and_matches_the_reads() {
    let bytes = build(&standard());
    let t = Temp::file("census", &bytes);
    let c = inspect(&t).census(&[PART0, PART1]).unwrap();
    assert_eq!(c.records.len(), 5);
    let ple = c.totals(RecordClass::PleRows);
    let nested = c.totals(RecordClass::NestedUnread);
    let raw = c.totals(RecordClass::RawUnread);
    assert_eq!((ple.records, nested.records, raw.records), (2, 2, 1));
    assert_eq!(ple.elements, 1777 * 160);
    // sections tile the payload exactly
    assert_eq!(
        ple.section_bytes + nested.section_bytes + raw.section_bytes + c.payload_offset,
        c.archive_bytes
    );
    // exact bytes read: metadata + the rows of both partitions + two 8-byte books
    let rows: u64 = 1777 * (10 + 40);
    assert_eq!(ple.exact_read_bytes, rows + 16);
    assert_eq!(c.serve.exact_bytes(), c.payload_offset + rows + 16);
    assert_eq!(nested.exact_read_bytes + raw.exact_read_bytes, 0);
    // the aligned copy holds the whole of both partitions' read ranges and a little slack, never a whole unread record
    assert!(ple.extent_bytes >= ple.exact_read_bytes);
    assert!(c.serve.extent_bytes() < c.archive_bytes);
    assert_eq!(c.unread_extent_bytes(), c.archive_bytes - c.serve.extent_bytes());
    let text = c.render(true);
    for needle in ["archive_bytes=", "ple-rows (read)", "nested (never read)", "raw (never read)", "serve_read_exact_bytes=", "sparse_copy_bytes=", "never_read_bytes=", "dense.big", "bytes_before_first_ple_section="] {
        assert!(text.contains(needle), "{needle} missing in\n{text}");
    }
    assert!(!c.render(false).contains("dense.big"), "the summary lists only the PLE records");
}

#[test]
fn a_sparse_copy_has_the_same_pinned_digest_as_the_archive_and_verifies() {
    let bytes = build(&standard());
    let full = Temp::file("dfull", &bytes);
    let i = inspect(&full);
    let reads = i.serve_reads(&[PART0, PART1]).unwrap();
    let sparse = sparse_copy("dsparse", &bytes, &reads.extents);
    let pin = digest_extents(&full.open(), &reads.extents, |_| {}).unwrap();
    assert_eq!(digest_extents(&sparse.open(), &reads.extents, |_| {}).unwrap(), pin, "holes are never hashed");
    // the digest binds the extent list, not only the bytes
    let mut shorter = reads.extents.clone();
    shorter.pop();
    assert_ne!(digest_extents(&full.open(), &shorter, |_| {}).unwrap(), pin);
    // progress reports every byte
    let mut seen = 0;
    digest_extents(&sparse.open(), &reads.extents, |n| seen += n).unwrap();
    assert_eq!(seen, reads.extent_bytes());

    let ok = VerifiedKarPleArtifact::verify_sparse(inspect(&sparse).into_owner_controlled(), standard_profile(&bytes), &pin).unwrap();
    assert!(ok.is_sparse());
    assert_eq!(ok.serve_extents(), &reads.extents[..], "the artifact reads exactly the extents the census lists");
    // the full-archive verifier does not accept a sparse copy (its SHA-256 is different)
    let refused = VerifiedKarPleArtifact::verify(inspect(&sparse).into_owner_controlled(), standard_profile(&bytes)).err().unwrap();
    assert!(refused.to_string().contains("full archive SHA"), "{refused}");
    // ... and it still accepts the full file
    let full_ok = VerifiedKarPleArtifact::verify(inspect(&full).into_owner_controlled(), standard_profile(&bytes)).unwrap();
    assert!(!full_ok.is_sparse());
    assert_eq!(full_ok.serve_extents(), ok.serve_extents());
}

#[test]
fn a_sparse_copy_is_refused_for_a_wrong_pin_a_changed_extent_byte_or_a_changed_length() {
    let bytes = build(&standard());
    let full = Temp::file("rfull", &bytes);
    let i = inspect(&full);
    let reads = i.serve_reads(&[PART0, PART1]).unwrap();
    let pin = digest_extents(&full.open(), &reads.extents, |_| {}).unwrap();
    let verify = |t: &Temp, pin: &[u8; 32]| VerifiedKarPleArtifact::verify_sparse(inspect(t).into_owner_controlled(), standard_profile(&bytes), pin);
    // wrong pin
    let sparse = sparse_copy("rs0", &bytes, &reads.extents);
    let mut wrong = pin;
    wrong[0] ^= 1;
    assert!(matches!(verify(&sparse, &wrong).err().unwrap(), KarError::Integrity("KAR sparse extents SHA-256 mismatch")));
    assert!(verify(&sparse, &[0; 32]).is_err(), "the unpinned (all zero) digest never matches");
    // one flipped byte in each kind of extent: a scale, a plane of part 0, a plane of part 1, a book
    let p0 = i.nested_record(PART0).unwrap();
    let p1 = i.nested_record(PART1).unwrap();
    for at in [
        p0.scales_offset + 7,
        p0.planes_offset + 3,
        p1.planes_offset + u64::from(p1.plane_stride_bytes) + 11,
        p1.books_offset + 5,
        p1.scales_offset + p1.scales_bytes - 1,
    ] {
        let mut changed = bytes.clone();
        changed[at as usize] ^= 0x01;
        let t = sparse_copy("rs1", &changed, &reads.extents);
        let e = verify(&t, &pin).err().unwrap_or_else(|| panic!("a change at {at} was accepted"));
        assert!(matches!(e, KarError::Integrity(_)), "{at}: {e}");
    }
    // a changed header byte is caught by the header CRC or the digest, never accepted
    let mut changed = bytes.clone();
    changed[100] ^= 0x01;
    let t = sparse_copy("rs2", &changed, &reads.extents);
    assert!(KarInspection::inspect(t.open()).is_err());
    // a byte in a hole is by design not covered (nothing reads it): the copy is accepted
    let hole = (0..bytes.len() as u64).rev().find(|o| !extents_cover(&reads.extents, *o, 1)).unwrap();
    let mut changed = bytes.clone();
    changed[hole as usize] ^= 0xff;
    let t = sparse_copy("rs3", &changed, &reads.extents);
    assert!(verify(&t, &pin).is_ok());
    // a longer or shorter copy is refused by the inspector (the length is part of the header)
    for delta in [PAGE as i64, -(PAGE as i64)] {
        let t = sparse_copy("rs4", &bytes, &reads.extents);
        std::fs::OpenOptions::new()
            .write(true)
            .open(&t.0)
            .unwrap()
            .set_len((bytes.len() as i64 + delta) as u64)
            .unwrap();
        assert!(KarInspection::inspect(t.open()).is_err(), "{delta}");
    }
}

#[test]
fn an_extent_list_that_misses_a_read_range_is_refused_at_verification() {
    // Cutting the last plane of part 1 out of the extents (as a buggy sparse writer would) must not verify, even when
    // the pin was computed over that same short list: the artifact derives its own list and hashes that one.
    let bytes = build(&standard());
    let full = Temp::file("mfull", &bytes);
    let reads = inspect(&full).serve_reads(&[PART0, PART1]).unwrap();
    let mut short = reads.extents.clone();
    let last = short.pop().unwrap();
    let pin_short = digest_extents(&full.open(), &short, |_| {}).unwrap();
    let sparse = sparse_copy("mshort", &bytes, &short);
    assert!(last.len > 0);
    let e = VerifiedKarPleArtifact::verify_sparse(inspect(&sparse).into_owner_controlled(), standard_profile(&bytes), &pin_short).err().unwrap();
    assert!(matches!(e, KarError::Integrity(_)), "{e}");
}

/// `LELEKA_SYNTH_KAR=/path cargo test -- --ignored write_a_synthetic_archive`: a miniature archive for trying
/// `examples/kar_census.rs` (the PLE partition names are the pinned ones).
#[test]
#[ignore]
fn write_a_synthetic_archive_for_the_census_example() {
    let path = std::env::var_os("LELEKA_SYNTH_KAR").expect("LELEKA_SYNTH_KAR");
    let mut specs = standard();
    specs[2].name = PLE_PART_NAMES[0];
    specs[3].name = PLE_PART_NAMES[1];
    std::fs::write(path, build(&specs)).unwrap();
}
