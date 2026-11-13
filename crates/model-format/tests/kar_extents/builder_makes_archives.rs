//! Tests of kar_extents by topic (moved out of the test file by STRA-338):
//! the_builder_makes_archives_the_inspector_admits, normalization_aligns_outwards_merges_and_clamps_to_the_archive,
//! serve_reads_are_the_scales_and_two_planes_of_the_partitions_and_nothing_else,
//! every_row_reads_the_same_bytes_through_a_copy_that_holds_only_the_extents ....

use super::{
    Extent, KarCensus, KarError, KarInspection, KarPleRowPacket, PAGE, PART0, PART1, PLE_PART_NAMES, RecordClass,
    ServeReads, Temp, VerifiedKarPleArtifact, build, digest_extents, extents, extents_bytes, extents_cover,
    extents_overlap, inspect, normalize_extents, read_rows_chunk, sparse_copy, standard, standard_profile,
};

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
    assert_eq!(normalize_extents(&[e(0, 10), e(2 * PAGE, 10)], 1 << 20).unwrap(), [e(0, PAGE), e(2 * PAGE, PAGE)]);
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

fn assert_partition_reads_are_scales_books_and_two_planes(i: &KarInspection, reads: &ServeReads) {
    for (p, rows) in reads.parts.iter().zip([1000u64, 777]) {
        let rec = i.nested_record(&p.name).unwrap();
        assert_eq!(p.rows, rows);
        assert_eq!(p.scales, Extent::new(rec.scales_offset, rows * 10));
        let stride = u64::from(rec.plane_stride_bytes);
        assert_eq!(p.planes[0], Extent::new(rec.planes_offset, rows * 20));
        assert_eq!(p.planes[1], Extent::new(rec.planes_offset + stride, rows * 20));
        assert_eq!(p.book, Extent::new(rec.books_offset + 4, 8));
    }
}

fn assert_extents_keep_the_metadata_and_skip_unread_records(i: &KarInspection, reads: &ServeReads, archive: u64) {
    // page aligned, sorted, disjoint
    assert!(reads.extents.iter().all(|e| e.offset % PAGE == 0 && (e.len % PAGE == 0 || e.end() == archive)));
    assert!(reads.extents.windows(2).all(|w| w[0].end() < w[1].offset));
    // the metadata is in, the unread records are out (a page of slack at the edges is allowed)
    assert!(extents_cover(&reads.extents, 0, i.payload_offset()));
    let dense = i.nested_record("dense.big").unwrap();
    let tail = i.nested_record("tail.nested").unwrap();
    assert!(extents_overlap(&reads.extents, dense.section_offset, dense.section_bytes) <= PAGE);
    assert!(extents_overlap(&reads.extents, tail.section_offset, tail.section_bytes) <= PAGE);
}

fn assert_unread_plane_is_a_hole_and_exact_is_covered(i: &KarInspection, reads: &ServeReads) {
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
fn serve_reads_are_the_scales_and_two_planes_of_the_partitions_and_nothing_else() {
    let bytes = build(&standard());
    let t = Temp::file("reads", &bytes);
    let i = inspect(&t);
    let reads = i.serve_reads(&[PART0, PART1]).unwrap();
    assert_partition_reads_are_scales_books_and_two_planes(&i, &reads);
    assert_extents_keep_the_metadata_and_skip_unread_records(&i, &reads, bytes.len() as u64);
    assert_unread_plane_is_a_hole_and_exact_is_covered(&i, &reads);
}

fn assert_sparse_copy_differs_only_in_the_holes(full: &Temp, sparse: &Temp, reads: &ServeReads) {
    // the copy really differs from the file in the holes
    let (a, b) = (std::fs::read(&full.0).unwrap(), std::fs::read(&sparse.0).unwrap());
    assert_ne!(a, b);
    let in_holes = (0..a.len() as u64).filter(|o| !extents_cover(&reads.extents, *o, 1)).count();
    assert!(in_holes > 50_000, "{in_holes}");
    assert!(a.iter().zip(&b).enumerate().all(|(o, (x, y))| x == y || !extents_cover(&reads.extents, o as u64, 1)));
}

fn assert_row_reader_sees_the_same_rows_through_the_sparse_copy(full: &Temp, sparse: &Temp) {
    // the partitions as the row reader sees them
    let i = inspect(full);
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
    assert_eq!(
        (want[0].partition, want[1000].partition, want[999].partition, want[1776].partition),
        (0, 1, 0, 1),
        "the seam"
    );
    assert!(want.iter().any(|p| p.payload.iter().any(|b| *b != 0)));
}

#[test]
fn every_row_reads_the_same_bytes_through_a_copy_that_holds_only_the_extents() {
    let bytes = build(&standard());
    let full = Temp::file("full", &bytes);
    let reads = inspect(&full).serve_reads(&[PART0, PART1]).unwrap();
    let sparse = sparse_copy("sparse", &bytes, &reads.extents);
    assert_sparse_copy_differs_only_in_the_holes(&full, &sparse, &reads);
    assert_row_reader_sees_the_same_rows_through_the_sparse_copy(&full, &sparse);
}

fn assert_census_totals_match_the_reads(c: &KarCensus) {
    assert_eq!(c.records.len(), 5);
    let ple = c.totals(RecordClass::PleRows);
    let nested = c.totals(RecordClass::NestedUnread);
    let raw = c.totals(RecordClass::RawUnread);
    assert_eq!((ple.records, nested.records, raw.records), (2, 2, 1));
    assert_eq!(ple.elements, 1777 * 160);
    // sections tile the payload exactly
    assert_eq!(ple.section_bytes + nested.section_bytes + raw.section_bytes + c.payload_offset, c.archive_bytes);
    // exact bytes read: metadata + the rows of both partitions + two 8-byte books
    let rows: u64 = 1777 * (10 + 40);
    assert_eq!(ple.exact_read_bytes, rows + 16);
    assert_eq!(c.serve.exact_bytes(), c.payload_offset + rows + 16);
    assert_eq!(nested.exact_read_bytes + raw.exact_read_bytes, 0);
    // the aligned copy holds the whole of both partitions' read ranges and a little slack, never a whole unread record
    assert!(ple.extent_bytes >= ple.exact_read_bytes);
    assert!(c.serve.extent_bytes() < c.archive_bytes);
    assert_eq!(c.unread_extent_bytes(), c.archive_bytes - c.serve.extent_bytes());
}

fn assert_census_renders_every_total(c: &KarCensus) {
    let text = c.render(true);
    for needle in [
        "archive_bytes=",
        "ple-rows (read)",
        "nested (never read)",
        "raw (never read)",
        "serve_read_exact_bytes=",
        "sparse_copy_bytes=",
        "never_read_bytes=",
        "dense.big",
        "bytes_before_first_ple_section=",
    ] {
        assert!(text.contains(needle), "{needle} missing in\n{text}");
    }
    assert!(!c.render(false).contains("dense.big"), "the summary lists only the PLE records");
}

#[test]
fn the_census_totals_every_record_once_and_matches_the_reads() {
    let bytes = build(&standard());
    let t = Temp::file("census", &bytes);
    let c = inspect(&t).census(&[PART0, PART1]).unwrap();
    assert_census_totals_match_the_reads(&c);
    assert_census_renders_every_total(&c);
}

/// The digest over the extents of the full archive; the holes of the sparse copy are ignored, the list is bound.
fn pinned_extents_digest(full: &Temp, sparse: &Temp, reads: &ServeReads) -> [u8; 32] {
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
    pin
}

fn assert_sparse_verifies_and_full_verifies_too(full: &Temp, sparse: &Temp, bytes: &[u8]) {
    let i = inspect(full);
    let reads = i.serve_reads(&[PART0, PART1]).unwrap();
    let pin = pinned_extents_digest(full, sparse, &reads);
    let ok =
        VerifiedKarPleArtifact::verify_sparse(inspect(sparse).into_owner_controlled(), standard_profile(bytes), &pin)
            .unwrap();
    assert!(ok.is_sparse());
    assert_eq!(ok.serve_extents(), &reads.extents[..], "the artifact reads exactly the extents the census lists");
    // the full-archive verifier does not accept a sparse copy (its SHA-256 is different)
    let refused =
        VerifiedKarPleArtifact::verify(inspect(sparse).into_owner_controlled(), standard_profile(bytes)).err().unwrap();
    assert!(refused.to_string().contains("full archive SHA"), "{refused}");
    // ... and it still accepts the full file
    let full_ok =
        VerifiedKarPleArtifact::verify(inspect(full).into_owner_controlled(), standard_profile(bytes)).unwrap();
    assert!(!full_ok.is_sparse());
    assert_eq!(full_ok.serve_extents(), ok.serve_extents());
}

#[test]
fn a_sparse_copy_has_the_same_pinned_digest_as_the_archive_and_verifies() {
    let bytes = build(&standard());
    let full = Temp::file("dfull", &bytes);
    let i = inspect(&full);
    let reads = i.serve_reads(&[PART0, PART1]).unwrap();
    let sparse = sparse_copy("dsparse", &bytes, &reads.extents);
    assert_sparse_verifies_and_full_verifies_too(&full, &sparse, &bytes);
}

fn verify_sparse_copy(t: &Temp, bytes: &[u8], pin: &[u8; 32]) -> Result<VerifiedKarPleArtifact, KarError> {
    VerifiedKarPleArtifact::verify_sparse(inspect(t).into_owner_controlled(), standard_profile(bytes), pin)
}

fn assert_wrong_pin_is_refused(bytes: &[u8], reads: &ServeReads, pin: [u8; 32]) {
    let sparse = sparse_copy("rs0", bytes, &reads.extents);
    let mut wrong = pin;
    wrong[0] ^= 1;
    assert!(matches!(
        verify_sparse_copy(&sparse, bytes, &wrong).err().unwrap(),
        KarError::Integrity("KAR sparse extents SHA-256 mismatch")
    ));
    assert!(verify_sparse_copy(&sparse, bytes, &[0; 32]).is_err(), "the unpinned (all zero) digest never matches");
}

fn assert_changed_extent_bytes_are_refused(i: &KarInspection, bytes: &[u8], reads: &ServeReads, pin: &[u8; 32]) {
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
        let mut changed = bytes.to_vec();
        changed[at as usize] ^= 0x01;
        let t = sparse_copy("rs1", &changed, &reads.extents);
        let e = verify_sparse_copy(&t, bytes, pin).err().unwrap_or_else(|| panic!("a change at {at} was accepted"));
        assert!(matches!(e, KarError::Integrity(_)), "{at}: {e}");
    }
}

fn assert_header_hole_and_length_changes(bytes: &[u8], reads: &ServeReads, pin: &[u8; 32]) {
    // a changed header byte is caught by the header CRC or the digest, never accepted
    let mut changed = bytes.to_vec();
    changed[100] ^= 0x01;
    let t = sparse_copy("rs2", &changed, &reads.extents);
    assert!(KarInspection::inspect(t.open()).is_err());
    // a byte in a hole is by design not covered (nothing reads it): the copy is accepted
    let hole = (0..bytes.len() as u64).rev().find(|o| !extents_cover(&reads.extents, *o, 1)).unwrap();
    let mut changed = bytes.to_vec();
    changed[hole as usize] ^= 0xff;
    let t = sparse_copy("rs3", &changed, &reads.extents);
    assert!(verify_sparse_copy(&t, bytes, pin).is_ok());
    // a longer or shorter copy is refused by the inspector (the length is part of the header)
    for delta in [PAGE as i64, -(PAGE as i64)] {
        let t = sparse_copy("rs4", bytes, &reads.extents);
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
fn a_sparse_copy_is_refused_for_a_wrong_pin_a_changed_extent_byte_or_a_changed_length() {
    let bytes = build(&standard());
    let full = Temp::file("rfull", &bytes);
    let i = inspect(&full);
    let reads = i.serve_reads(&[PART0, PART1]).unwrap();
    let pin = digest_extents(&full.open(), &reads.extents, |_| {}).unwrap();
    assert_wrong_pin_is_refused(&bytes, &reads, pin);
    assert_changed_extent_bytes_are_refused(&i, &bytes, &reads, &pin);
    assert_header_hole_and_length_changes(&bytes, &reads, &pin);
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
    let e = VerifiedKarPleArtifact::verify_sparse(
        inspect(&sparse).into_owner_controlled(),
        standard_profile(&bytes),
        &pin_short,
    )
    .err()
    .unwrap();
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
