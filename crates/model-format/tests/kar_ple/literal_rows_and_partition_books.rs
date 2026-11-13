//! Tests of mod by topic (moved out of the test file by STRA-338):
//! literal_rows_and_partition_books_decode_exactly_in_requested_order,
//! literal_scale_plane_packet_fields_and_cross_group_range_are_preserved,
//! asymmetric_plane_bytes_low_high_bits_and_negative_zero_scale_are_exact,
//! range_overflow_empty_huge_unknown_and_unstored_level_refuse_before_decoder ....

use super::{
    BOOKS, DecodeSource, EXPECTED, ElementRange, Fixture, KarError, KarPlePartProvenance, KarPleProfile, SCALES,
    VerifiedKarPleArtifact, directory_digest, header_crc, oracle_crc, payload_integrity, profile, put16, put32, put64,
    refused, scalar, tiny_archive, unexpected_decoder,
};

#[test]
fn literal_rows_and_partition_books_decode_exactly_in_requested_order() {
    assert_eq!(oracle_crc(b"123456789"), 0xcbf4_3926);
    let f = Fixture::new(&tiny_archive());
    let mut inspected = f.inspect();
    inspected.verify_payloads().unwrap();
    assert_eq!(inspected.summary().archive_bytes, 1280);
    assert_eq!(inspected.tensor_sources()[0].dimensions, [160, 2]);
    for part in [1, 0, 1, 0, 0, 1, 0, 1, 1, 0, 1, 0, 0, 0, 1, 1] {
        let row = inspected
            .decode_range(&format!("fixture.part{part}"), 2, ElementRange { start: 0, count: 160 }, scalar)
            .unwrap();
        let expected: Vec<u32> = (0..160)
            .map(|i| {
                let bits = EXPECTED[i / 32][i % 4];
                if part == 0 { bits } else { (f32::from_bits(bits) * 2.0).to_bits() }
            })
            .collect();
        assert_eq!(row.iter().map(|x| x.to_bits()).collect::<Vec<_>>(), expected);
    }
}
#[test]
fn literal_scale_plane_packet_fields_and_cross_group_range_are_preserved() {
    fn fields(source: &DecodeSource<'_>, start: usize, o: &mut [f32]) -> Result<(), String> {
        assert_eq!(source.scales, SCALES);
        assert_eq!(source.book, BOOKS[0]);
        assert_eq!(source.planes[0], [0xcccc_cccc; 5]);
        assert_eq!(source.planes[1], [0xaaaa_aaaa; 5]);
        scalar(source, start, o)
    }
    let f = Fixture::new(&tiny_archive());
    let mut reader = f.inspect();
    reader.decode_range("fixture.part0", 2, ElementRange { start: 0, count: 160 }, fields).unwrap();
    let got = reader.decode_range("fixture.part0", 2, ElementRange { start: 31, count: 3 }, scalar).unwrap();
    assert_eq!(got.iter().map(|v| v.to_bits()).collect::<Vec<_>>(), [0x40000000, 0xc0800000, 0xbf800000]);
}

#[test]
fn asymmetric_plane_bytes_low_high_bits_and_negative_zero_scale_are_exact() {
    let mut b = tiny_archive();
    put32(&mut b, 816, 0x8000_0001);
    put32(&mut b, 864, 0x0000_8000);
    put16(&mut b, 770, 0x8000);
    payload_integrity(&mut b);
    let fixture = Fixture::new(&b);
    let got = fixture.inspect().decode_range("fixture.part0", 2, ElementRange { start: 0, count: 64 }, scalar).unwrap();
    let mut wanted = [0xc000_0000u32; 64];
    wanted[0] = 0x3f00_0000;
    wanted[15] = 0xbf00_0000;
    wanted[31] = 0x3f00_0000;
    for i in 32..64 {
        wanted[i] = [0, 0, 0x8000_0000, 0x8000_0000][i % 4];
    }
    assert_eq!(got.iter().map(|v| v.to_bits()).collect::<Vec<_>>(), wanted);
}
#[test]
fn range_overflow_empty_huge_unknown_and_unstored_level_refuse_before_decoder() {
    let f = Fixture::new(&tiny_archive());
    let mut r = f.inspect();
    for (name, level, start, count) in [
        ("fixture.part0", 2, usize::MAX, 2),
        ("fixture.part0", 2, 320, 1),
        ("fixture.part0", 2, 0, 0),
        ("fixture.part0", 2, 0, 1_000_001),
        ("absent", 2, 0, 1),
        ("fixture.part0", 0, 0, 1),
        ("fixture.part0", 3, 0, 1),
    ] {
        assert!(r.decode_range(name, level, ElementRange { start, count }, unexpected_decoder).is_err());
    }
}
#[test]
fn retained_descriptor_reads_original_after_path_replacement() {
    let original = tiny_archive();
    let f = Fixture::new(&original);
    let mut r = f.inspect();
    std::fs::rename(&f.path, f.directory.join("retained.kar")).unwrap();
    std::fs::write(&f.path, b"different object").unwrap();
    r.verify_payloads().unwrap();
    let got = r.decode_range("fixture.part0", 2, ElementRange { start: 0, count: 4 }, scalar).unwrap();
    assert_eq!(got.iter().map(|v| v.to_bits()).collect::<Vec<_>>(), EXPECTED[0]);
    // This proves same-descriptor reads, not protection against same-inode writes.
}
#[test]
fn inspect_is_not_payload_verification() {
    let mut bytes = tiny_archive();
    bytes[816] ^= 1;
    let f = Fixture::new(&bytes);
    let mut r = f.inspect();
    assert!(matches!(r.verify_payloads(), Err(KarError::Integrity(_))));
}
/// `base` after `mutate` must be refused by the inspector, with a message containing `needle`.
fn assert_mutation_refused(base: &[u8], mutate: impl FnOnce(&mut Vec<u8>), needle: &str) {
    let mut b = base.to_vec();
    mutate(&mut b);
    assert!(refused(&b).contains(needle));
}

fn assert_malformed_headers_refuse(base: &[u8]) {
    assert_mutation_refused(
        base,
        |b| {
            put32(b, 8, 3);
            header_crc(b);
        },
        "version",
    );
    assert_mutation_refused(base, |b| b[120] ^= 1, "header CRC");
    assert_mutation_refused(base, |b| b[640] ^= 1, "directory digest");
    assert_mutation_refused(
        base,
        |b| {
            put64(b, 24, u64::MAX - 127);
            header_crc(b);
        },
        "overflow",
    );
}

fn assert_malformed_directories_refuse(base: &[u8]) {
    assert_mutation_refused(
        base,
        |b| {
            put32(b, 448, 0);
            directory_digest(b);
        },
        "duplicate",
    );
    assert_mutation_refused(
        base,
        |b| {
            put16(b, 256 + 4, 100);
            directory_digest(b);
        },
        "name bounds",
    );
}

fn assert_malformed_layouts_refuse(base: &[u8]) {
    assert_mutation_refused(
        base,
        |b| {
            put64(b, 256 + 96, u64::MAX);
            directory_digest(b);
        },
        "layout",
    );
    assert_mutation_refused(
        base,
        |b| {
            put64(b, 256 + 8, u64::MAX);
            directory_digest(b);
        },
        "shape overflow",
    );
}

#[test]
fn malformed_header_directory_names_and_checked_offsets_refuse() {
    let base = tiny_archive();
    assert_malformed_headers_refuse(&base);
    assert_malformed_directories_refuse(&base);
    assert_malformed_layouts_refuse(&base);
}
#[test]
fn selected_nonfinite_scale_and_any_book_entry_refuse_scalar_publication() {
    for at in [768, 804, 810] {
        for word in [0x7c00, 0xfc00, 0x7e01] {
            let mut b = tiny_archive();
            put16(&mut b, at, word);
            payload_integrity(&mut b);
            let f = Fixture::new(&b);
            let mut r = f.inspect();
            r.verify_payloads().unwrap();
            assert!(r.decode_range("fixture.part0", 2, ElementRange { start: 0, count: 160 }, scalar).is_err());
        }
    }
}
#[test]
fn genuine_profile_bounds_reject_zero_identity_gaps_overflow_and_wrong_extent() {
    let b = tiny_archive();
    let mut p = profile(&b);
    p.archive_sha256 = [0; 32];
    assert!(KarPleProfile::new(p).is_err());
    let mut p = profile(&b);
    p.provenance_sha256 = [0; 32];
    assert!(KarPleProfile::new(p).is_err());
    let mut p = profile(&b);
    p.native_shard_sha256[1] = [0; 32];
    assert!(KarPleProfile::new(p).is_err());
    let mut p = profile(&b);
    p.parts[0].row_base = 1;
    assert!(KarPleProfile::new(p).is_err());
    let mut p = profile(&b);
    p.parts[0].row_count = 320_001_535;
    assert!(KarPleProfile::new(p).is_err());
    let mut p = profile(&b);
    p.parts[0].derived_f32_offset = u64::MAX;
    assert!(KarPleProfile::new(p).is_err());
    let p = KarPleProfile::new(profile(&b)).unwrap();
    assert_eq!(p.native_shard_sha256(), &[[0x44; 32], [0x55; 32]]);
}
#[test]
fn verifier_rejects_full_archive_digest_virtual_provenance_and_tiny_mapping() {
    let b = tiny_archive();
    let f = Fixture::new(&b);
    let mut p = profile(&b);
    p.archive_sha256 = [0x66; 32];
    let error = VerifiedKarPleArtifact::verify(f.inspect().into_owner_controlled(), KarPleProfile::new(p).unwrap())
        .err()
        .unwrap();
    assert!(error.to_string().contains("full archive SHA"));
    let mut p = profile(&b);
    p.virtual_f32_sha256 = [0x77; 32];
    let error = VerifiedKarPleArtifact::verify(f.inspect().into_owner_controlled(), KarPleProfile::new(p).unwrap())
        .err()
        .unwrap();
    assert!(error.to_string().contains("provenance identity"));
    let error =
        VerifiedKarPleArtifact::verify(f.inspect().into_owner_controlled(), KarPleProfile::new(profile(&b)).unwrap())
            .err()
            .unwrap();
    assert!(error.to_string().contains("partition/source mapping"));
    // Full serving geometry deliberately remains impossible for this tiny file.
}

#[test]
fn serving_verifier_refuses_nonfinite_partition_book_before_later_mapping() {
    let mut bytes = tiny_archive();
    put16(&mut bytes, 804, 0x7e01);
    payload_integrity(&mut bytes);
    let fixture = Fixture::new(&bytes);
    let mut spec = profile(&bytes);
    spec.parts[0].row_count = 2;
    spec.parts.push(KarPlePartProvenance {
        name: "fixture.part1".into(),
        row_base: 2,
        row_count: 320_001_534,
        derived_f32_offset: 1280,
        derived_f32_sha256: [0x23; 32],
    });
    let result =
        VerifiedKarPleArtifact::verify(fixture.inspect().into_owner_controlled(), KarPleProfile::new(spec).unwrap());
    assert!(result.err().unwrap().to_string().contains("nonfinite book"));
    // There is still no successful tiny serving verification or fake capability.
}
