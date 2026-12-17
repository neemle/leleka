//! Renaming the PLE partition names of a synthetic archive: the reader admits the result, the rename back is byte
//! identical, the predicted digests are the real ones, every refusal leaves the file untouched, and an interrupted
//! apply can be finished or undone.
//!
//! Miniature archives with the real layout rules (contiguous 256-aligned sections, nested bit-plane records, one raw
//! record), built here so the rename is tested against archives the format's own reader admits. They never qualify a
//! serving capability.

use super::*;
use crate::kar::{
    KarInspection, KarPlePartProvenance, KarPleProfile, KarPleProfileSpec, PLE_PART_NAMES, VerifiedKarPleArtifact,
    digest_extents, round_up,
};
use sha2::{Digest, Sha256};
use std::{
    fs::{File, OpenOptions},
    io::{Seek, SeekFrom, Write},
    path::PathBuf,
    sync::atomic::{AtomicU64, Ordering},
};

const PART0: &str = "per_layer_token_embd.weight#strata-part-001-of-002";
const PART1: &str = "per_layer_token_embd.weight#strata-part-002-of-002";
const ROWS0: u64 = 400;
const ROWS1: u64 = 260;

enum Kind {
    /// A PLE partition: dims `[160, rows]`, `stored` planes.
    Ple {
        rows: u64,
        stored: u8,
    },
    /// Another nested record.
    Nested {
        elements: u64,
        stored: u8,
    },
    Raw {
        elements: u64,
    },
}
struct Spec {
    name: String,
    kind: Kind,
}

fn specs(part0: &str, part1: &str) -> Vec<Spec> {
    vec![
        Spec { name: "norm.raw".into(), kind: Kind::Raw { elements: 5_000 } },
        Spec { name: part0.into(), kind: Kind::Ple { rows: ROWS0, stored: 3 } },
        Spec { name: "dense.nested".into(), kind: Kind::Nested { elements: 20_000, stored: 2 } },
        Spec { name: part1.into(), kind: Kind::Ple { rows: ROWS1, stored: 2 } },
    ]
}

fn put16(b: &mut [u8], at: usize, v: u16) {
    b[at..at + 2].copy_from_slice(&v.to_le_bytes());
}
fn put32(b: &mut [u8], at: usize, v: u32) {
    b[at..at + 4].copy_from_slice(&v.to_le_bytes());
}
fn put64(b: &mut [u8], at: usize, v: u64) {
    b[at..at + 8].copy_from_slice(&v.to_le_bytes());
}

/// Where one record's section and its pieces lie in the archive being built.
struct Lay {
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

fn nested_layout(cursor: u64, elements: u64, stored: u8) -> Lay {
    let padded = round_up(elements, 32).expect("padded");
    let scales_bytes = padded / 32 * 2;
    let books = round_up(cursor + scales_bytes, 16).expect("books");
    let books_bytes = (1u64 << (u32::from(stored) + 2)) - 4;
    let planes = round_up(books + books_bytes, 16).expect("planes");
    let stride = round_up(padded / 32 * 4, 16).expect("stride");
    let end = planes + u64::from(stored) * stride;
    Lay {
        section: cursor,
        bytes: round_up(end - cursor, 256).expect("section"),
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

fn raw_layout(cursor: u64, elements: u64) -> Lay {
    Lay {
        section: cursor,
        bytes: round_up(elements * 4, 256).expect("raw section"),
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

fn layouts(specs: &[Spec], payload_offset: u64) -> Vec<Lay> {
    let mut cursor = payload_offset;
    let mut out = Vec::new();
    for spec in specs {
        let lay = match spec.kind {
            Kind::Ple { rows, stored } => nested_layout(cursor, rows * 160, stored),
            Kind::Nested { elements, stored } => nested_layout(cursor, elements, stored),
            Kind::Raw { elements } => raw_layout(cursor, elements),
        };
        cursor += lay.bytes;
        out.push(lay);
    }
    out
}

/// The NUL-terminated names and where each starts.
fn names_table(specs: &[Spec]) -> (Vec<u8>, Vec<usize>) {
    let mut names = Vec::new();
    let mut at = Vec::new();
    for spec in specs {
        at.push(names.len());
        names.extend_from_slice(spec.name.as_bytes());
        names.push(0);
    }
    (names, at)
}

struct Totals {
    total: u64,
    bits: u64,
    min_planes: u8,
    max_planes: u8,
    f32_offset: u64,
}

fn write_record(
    b: &mut [u8],
    i: usize,
    spec: &Spec,
    lay: &Lay,
    name_at: usize,
    directory_offset: u64,
    totals: &mut Totals,
) {
    let r = directory_offset as usize + i * 192;
    put32(b, r, name_at as u32);
    put16(b, r + 4, spec.name.len() as u16);
    let dims: Vec<u64> = match spec.kind {
        Kind::Ple { rows, .. } => vec![160, rows],
        _ => vec![lay.elements],
    };
    b[r + 6] = dims.len() as u8;
    b[r + 7] = u8::from(!lay.nested);
    for d in 0..4 {
        put64(b, r + 8 + d * 8, dims.get(d).copied().unwrap_or(1));
    }
    put64(b, r + 48, lay.elements);
    put64(b, r + 56, lay.padded);
    if lay.nested {
        b[r + 42] = lay.stored;
        b[r + 43] = 1;
        b[r + 44] = lay.stored;
        b[r + 45] = 0;
        put16(b, r + 46, 32);
        put64(b, r + 64, lay.scales);
        put64(b, r + 72, lay.scales_bytes);
        put64(b, r + 80, lay.books);
        put64(b, r + 88, lay.books_bytes);
        put64(b, r + 96, lay.planes);
        put32(b, r + 104, lay.stride as u32);
        totals.bits += u64::from(lay.stored) * lay.padded + lay.padded / 32 * 16;
        totals.min_planes = totals.min_planes.min(1);
        totals.max_planes = totals.max_planes.max(lay.stored);
    }
    put64(b, r + 112, lay.section);
    put64(b, r + 120, lay.bytes);
    b[r + 128..r + 160].fill(0x22 + i as u8);
    put64(b, r + 160, totals.f32_offset);
    totals.f32_offset += lay.elements * 4;
    totals.total += lay.elements;
    let crc = crc32(&b[lay.section as usize..(lay.section + lay.bytes) as usize]);
    put32(b, r + 108, crc);
}

/// The header totals, the digest over the name table and the directory, and the CRC-32 over the header.
fn write_trailer(b: &mut [u8], string_offset: u64, count: usize, archive_bytes: u64, names: &[u8], totals: &Totals) {
    put64(b, 72, totals.total);
    put64(b, 80, totals.bits);
    put64(b, 88, totals.total);
    b[96..104].copy_from_slice(&((archive_bytes as f64 * 8.0) / totals.total as f64).to_le_bytes());
    b[104] = if totals.min_planes == u8::MAX { 0 } else { totals.min_planes };
    b[105] = totals.max_planes;
    b[106] = 1;
    put64(b, 120, totals.f32_offset);
    b[128..160].fill(0x11);
    let mut hash = Sha256::new();
    hash.update(&b[string_offset as usize..string_offset as usize + names.len()]);
    hash.update(&b[256..256 + 192 * count]);
    b[160..192].copy_from_slice(&hash.finalize());
    put32(b, 192, crc32(&b[..192]));
}

/// Pseudo-random payload bytes, all below 0x70, so no f16 word reads as non-finite whatever its alignment.
fn fill_payload(payload: &mut [u8]) {
    let mut x = 0x9E37_79B9_7F4A_7C15u64;
    for byte in payload {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        *byte = (x % 0x70) as u8;
    }
}

/// Build an archive with these records and names.
fn build(specs: &[Spec]) -> Vec<u8> {
    let (names, name_at) = names_table(specs);
    let directory_offset = 256u64;
    let string_offset = round_up(directory_offset + 192 * specs.len() as u64, 64).expect("string offset");
    let payload_offset = round_up(string_offset + names.len() as u64, 256).expect("payload offset");
    let lays = layouts(specs, payload_offset);
    let archive_bytes = payload_offset + lays.iter().map(|lay| lay.bytes).sum::<u64>();
    let mut b = vec![0u8; archive_bytes as usize];
    fill_payload(&mut b[payload_offset as usize..]);
    b[..8].copy_from_slice(b"KARCHIV2");
    put32(&mut b, 8, 2);
    put32(&mut b, 12, 0x0403_0201);
    put32(&mut b, 16, 256);
    put32(&mut b, 20, 192);
    put64(&mut b, 24, directory_offset);
    put32(&mut b, 32, specs.len() as u32);
    put64(&mut b, 40, string_offset);
    put64(&mut b, 48, names.len() as u64);
    put64(&mut b, 56, payload_offset);
    put64(&mut b, 64, archive_bytes);
    b[string_offset as usize..string_offset as usize + names.len()].copy_from_slice(&names);
    let mut totals = Totals { total: 0, bits: 0, min_planes: u8::MAX, max_planes: 0, f32_offset: 0 };
    for (i, spec) in specs.iter().enumerate() {
        write_record(&mut b, i, spec, &lays[i], name_at[i], directory_offset, &mut totals);
    }
    write_trailer(&mut b, string_offset, specs.len(), archive_bytes, &names, &totals);
    b
}

/// Where a name sits in the name table of a built archive.
fn name_at(bytes: &[u8], name: &str) -> Option<usize> {
    let string_offset = usize::try_from(u64::from_le_bytes(bytes[40..48].try_into().unwrap())).ok()?;
    bytes[string_offset..].windows(name.len()).position(|window| window == name.as_bytes()).map(|at| string_offset + at)
}

/// The pinned profile shape for a miniature archive: the record digests and source offsets the builder wrote.
fn profile_for(bytes: &[u8], total_rows: u64) -> KarPleProfile {
    let mut parts = Vec::new();
    for (name, rows) in [(PLE_PART_NAMES[0], ROWS0), (PLE_PART_NAMES[1], ROWS1)] {
        let record = 256 + 192 * (if name == PLE_PART_NAMES[0] { 1 } else { 3 });
        let mut digest = [0u8; 32];
        digest.copy_from_slice(&bytes[record + 128..record + 160]);
        parts.push(KarPlePartProvenance {
            name: name.into(),
            row_base: if name == PLE_PART_NAMES[0] { 0 } else { ROWS0 },
            row_count: rows,
            derived_f32_offset: u64::from_le_bytes(bytes[record + 160..record + 168].try_into().unwrap()),
            derived_f32_sha256: digest,
        });
    }
    KarPleProfile::with_total_rows(
        KarPleProfileSpec {
            archive_bytes: bytes.len() as u64,
            archive_sha256: sha256(bytes),
            provenance_sha256: [0x33; 32],
            virtual_f32_bytes: u64::from_le_bytes(bytes[120..128].try_into().unwrap()),
            virtual_f32_sha256: bytes[128..160].try_into().unwrap(),
            native_shard_sha256: [[0x44; 32], [0x55; 32]],
            parts,
        },
        total_rows,
    )
    .expect("profile")
}

fn sha256(bytes: &[u8]) -> [u8; 32] {
    Sha256::digest(bytes).into()
}

struct Temp(PathBuf);
impl Temp {
    fn new(tag: &str) -> Self {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        Temp(std::env::temp_dir().join(format!(
            "leleka-rename-{tag}-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        )))
    }
    fn file(tag: &str, bytes: &[u8]) -> Self {
        let temp = Self::new(tag);
        std::fs::write(&temp.0, bytes).expect("write");
        temp
    }
    fn open(&self) -> File {
        File::open(&self.0).expect("open")
    }
    fn open_write(&self) -> File {
        OpenOptions::new().read(true).write(true).open(&self.0).expect("open for write")
    }
    fn bytes(&self) -> Vec<u8> {
        std::fs::read(&self.0).expect("read")
    }
    /// Patch bytes as an outside process would: this is how an interrupted apply is simulated.
    fn patch(&self, offset: u64, bytes: &[u8]) {
        let mut file = self.open_write();
        file.seek(SeekFrom::Start(offset)).expect("seek");
        file.write_all(bytes).expect("write");
        file.sync_all().expect("sync");
    }
}
impl Drop for Temp {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}
/// The premise of an in-place rename: the two spellings are the same length.
#[test]
fn both_spellings_are_the_same_byte_length() {
    for part in 0..2 {
        assert_eq!(PLE_PART_NAMES_LEGACY[part].len(), PLE_PART_NAMES[part].len());
        assert_ne!(PLE_PART_NAMES_LEGACY[part], PLE_PART_NAMES[part]);
    }
}

#[test]
fn the_reader_admits_the_renamed_archive() {
    let bytes = build(&specs(PART0, PART1));
    let temp = Temp::file("admit", &bytes);
    let before = plan(&temp.open(), Direction::OldToNew).expect("plan");
    assert_eq!(before.state, ArchiveState::Ready);
    assert_eq!(before.names[0].current, PART0.as_bytes());
    assert_eq!(before.names[0].target, PLE_PART_NAMES[0].as_bytes());
    assert_eq!(before.names[1].part, 1);
    apply(&temp.open_write(), &before).expect("apply");
    assert_ne!(temp.bytes(), bytes, "the file really changed");

    let inspection = KarInspection::inspect(temp.open()).expect("the reader admits it");
    let reads = inspection.serve_reads(&PLE_PART_NAMES).expect("the pinned partition names are found");
    assert_eq!(reads.parts.len(), 2);
    assert_eq!(reads.parts[0].name, PLE_PART_NAMES[0]);
    assert_eq!(reads.parts[1].name, PLE_PART_NAMES[1]);
    assert_eq!(reads.parts[0].rows, ROWS0);
    assert_eq!(reads.parts[1].rows, ROWS1);
    assert_eq!(reads.extents, before.extents, "a rename does not move the bytes the serve path reads");
    assert!(inspection.serve_reads(&[PART0, PART1]).is_err(), "the old names are gone");

    // the full verification path: identity, the pinned partition names, the whole-archive SHA-256 and every CRC
    let after = temp.bytes();
    let source = KarInspection::inspect(temp.open()).expect("inspect").into_owner_controlled();
    let verified = VerifiedKarPleArtifact::verify(source, profile_for(&after, ROWS0 + ROWS1)).expect("verify");
    assert_eq!(verified.archive_sha256(), &sha256(&after));
    assert_eq!(verified.serve_extents(), reads.extents.as_slice());
}

#[test]
fn renaming_back_restores_the_file_byte_for_byte() {
    let bytes = build(&specs(PART0, PART1));
    let temp = Temp::file("round", &bytes);
    apply(&temp.open_write(), &plan(&temp.open(), Direction::OldToNew).expect("forward plan")).expect("forward apply");
    let renamed = temp.bytes();
    assert_ne!(renamed, bytes);
    let back = plan(&temp.open(), Direction::NewToOld).expect("back plan");
    assert_eq!(back.state, ArchiveState::Ready);
    apply(&temp.open_write(), &back).expect("back apply");
    assert_eq!(temp.bytes(), bytes, "the round trip is the identity");
    // and a second pass in one direction has nothing left to do
    assert_eq!(plan(&temp.open(), Direction::OldToNew).expect("re-plan").state, ArchiveState::Ready);
    apply(&temp.open_write(), &plan(&temp.open(), Direction::OldToNew).expect("again")).expect("apply again");
    assert_eq!(plan(&temp.open(), Direction::OldToNew).expect("third").state, ArchiveState::AlreadyRenamed);
}

#[test]
fn the_predicted_digests_are_the_real_ones() {
    let bytes = build(&specs(PART0, PART1));
    let temp = Temp::file("digest", &bytes);
    let before = plan(&temp.open(), Direction::OldToNew).expect("plan");
    let predicted = digests(&temp.open(), &before, |_| {}).expect("digests");
    assert_eq!(temp.bytes(), bytes, "the dry run wrote nothing");
    assert_eq!(predicted.archive_now, sha256(&bytes));

    // the extents digest of the archive as it is, measured by the format's own function
    let reads_before =
        KarInspection::inspect(temp.open()).expect("inspect").serve_reads(&[PART0, PART1]).expect("reads");
    assert_eq!(
        predicted.extents_now,
        Some(digest_extents(&temp.open(), &reads_before.extents, |_| {}).expect("extents"))
    );
    apply(&temp.open_write(), &before).expect("apply");
    let after = temp.bytes();
    assert_eq!(predicted.archive_after, sha256(&after), "the predicted whole-archive SHA-256 is the real one");
    let back = plan(&temp.open(), Direction::NewToOld).expect("back plan");
    assert_eq!(back.header_digest_now, before.header_digest_after, "the header now holds the digest the plan wrote");
    assert_eq!(back.header_crc_now, before.header_crc_after);
    let reads_after =
        KarInspection::inspect(temp.open()).expect("inspect").serve_reads(&PLE_PART_NAMES).expect("reads");
    assert_eq!(
        predicted.extents_after,
        Some(digest_extents(&temp.open(), &reads_after.extents, |_| {}).expect("extents")),
        "the predicted extents digest is the real one"
    );
    assert_ne!(predicted.extents_now, predicted.extents_after, "the metadata extent holds the names, so it moves too");
}

#[test]
fn every_refusal_leaves_the_file_untouched() {
    let bytes = build(&specs(PART0, PART1));

    // a partition name that is not there
    let missing = Temp::file("missing", &build(&specs(PART0, "some.other.record")));
    assert!(plan(&missing.open(), Direction::OldToNew).is_err());
    assert_eq!(missing.bytes(), build(&specs(PART0, "some.other.record")));

    // a partition name carried twice
    let mut doubled = specs(PART0, PART1);
    doubled[2].name = PART0.to_owned();
    let doubled_bytes = build(&doubled);
    let doubled = Temp::file("doubled", &doubled_bytes);
    assert!(plan(&doubled.open(), Direction::OldToNew).is_err(), "the same partition name twice");
    assert_eq!(doubled.bytes(), doubled_bytes);

    // the wrong size: the header says one thing and the file another
    let short_bytes = {
        let mut truncated = bytes.clone();
        truncated.truncate(bytes.len() - 256);
        truncated
    };
    let short = Temp::file("short", &short_bytes);
    assert!(plan(&short.open(), Direction::OldToNew).is_err(), "a wrong length is refused");
    assert_eq!(short.bytes(), short_bytes);

    // a byte changed in another name: the header still covers the file it was built for, and the difference is not
    // inside either partition span, so no interrupted rename explains it
    let corrupt_bytes = {
        let mut corrupted = bytes.clone();
        let at = name_at(&corrupted, "dense.nested").expect("the other name");
        corrupted[at] = b'x';
        corrupted
    };
    let corrupt = Temp::file("corrupt", &corrupt_bytes);
    assert!(plan(&corrupt.open(), Direction::OldToNew).is_err(), "a name table the header does not explain is refused");
    assert_eq!(corrupt.bytes(), corrupt_bytes);

    // already renamed: nothing to write in this direction
    let done = Temp::file("done", &bytes);
    apply(&done.open_write(), &plan(&done.open(), Direction::OldToNew).expect("plan")).expect("apply");
    let renamed = done.bytes();
    assert_eq!(plan(&done.open(), Direction::OldToNew).expect("again").state, ArchiveState::AlreadyRenamed);
    assert_eq!(done.bytes(), renamed, "the second pass wrote nothing");
}

#[test]
fn a_payload_crc_that_no_longer_matches_is_reported() {
    let bytes = build(&specs(PART0, PART1));
    let temp = Temp::file("crc", &bytes);
    let plan = plan(&temp.open(), Direction::OldToNew).expect("plan");
    apply(&temp.open_write(), &plan).expect("apply");
    verify_after(&temp.open(), &plan, true).expect("the renamed archive still matches every payload CRC");
    let at = usize::try_from(plan.payload_offset + 1_000).expect("in range");
    let changed = temp.bytes()[at] ^ 0x5c;
    temp.patch(at as u64, &[changed]);
    assert!(verify_after(&temp.open(), &plan, true).is_err(), "a payload byte changed under the CRC");
    assert!(verify_after(&temp.open(), &plan, false).is_ok(), "the metadata itself is still consistent");
}

#[test]
fn an_interrupted_apply_is_finished() {
    let bytes = build(&specs(PART0, PART1));
    let clean = Temp::file("clean", &bytes);
    apply(&clean.open_write(), &plan(&clean.open(), Direction::OldToNew).expect("plan")).expect("apply");
    let wanted = clean.bytes();

    // stopped after the name spans, before the header
    let torn = Temp::file("torn", &bytes);
    let forward = plan(&torn.open(), Direction::OldToNew).expect("plan");
    for patch in &forward.names {
        torn.patch(patch.offset, &patch.target);
    }
    let resume = plan(&torn.open(), Direction::OldToNew).expect("plan of a torn archive");
    assert_eq!(resume.state, ArchiveState::TornHeader);
    assert!(resume.extents.is_empty(), "the reader cannot derive the extents of an archive it refuses");
    apply(&torn.open_write(), &resume).expect("finish it");
    assert_eq!(torn.bytes(), wanted, "finishing an interrupted apply is the same file a clean apply writes");
    KarInspection::inspect(torn.open()).expect("the reader admits it");
}

#[test]
fn an_interrupted_apply_is_undone() {
    let bytes = build(&specs(PART0, PART1));
    let torn = Temp::file("undo", &bytes);
    let forward = plan(&torn.open(), Direction::OldToNew).expect("plan");
    for patch in &forward.names {
        torn.patch(patch.offset, &patch.target);
    }
    let back = plan(&torn.open(), Direction::NewToOld).expect("plan of the torn archive");
    assert_eq!(back.state, ArchiveState::TornHeader);
    apply(&torn.open_write(), &back).expect("undo it");
    assert_eq!(torn.bytes(), bytes, "undoing an interrupted apply restores the original bytes exactly");
}

#[test]
fn a_name_span_stopped_mid_write_is_still_finished() {
    let bytes = build(&specs(PART0, PART1));
    let clean = Temp::file("clean2", &bytes);
    apply(&clean.open_write(), &plan(&clean.open(), Direction::OldToNew).expect("plan")).expect("apply");
    let wanted = clean.bytes();

    // one span written part way into the tag, the other untouched
    let torn = Temp::file("span", &bytes);
    let forward = plan(&torn.open(), Direction::OldToNew).expect("plan");
    let first = &forward.names[0];
    let tag = PLE_PART_NAMES[0].find('#').expect("tag") + 1;
    let half_written = &PLE_PART_NAMES[0].as_bytes()[tag..tag + 2];
    torn.patch(first.offset + tag as u64, half_written);
    let resume = plan(&torn.open(), Direction::OldToNew).expect("plan of the half-written span");
    assert_eq!(resume.state, ArchiveState::TornName);
    assert_eq!(resume.names[0].part, 0, "the intact span says which partition the torn one is");
    assert_eq!(resume.names[1].part, 1);
    apply(&torn.open_write(), &resume).expect("finish it");
    assert_eq!(torn.bytes(), wanted);
}

#[test]
fn a_direction_that_names_the_same_spelling_on_both_sides_is_refused() {
    assert!(Direction::parse("old-to-new").is_some() && Direction::parse("new-to-old").is_some());
    assert!(Direction::parse("sideways").is_none());
}
