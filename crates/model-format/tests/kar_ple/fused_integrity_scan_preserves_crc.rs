//! Tests of mod by topic (moved out of the test file by STRA-338):
//! fused_integrity_scan_preserves_crc_bits_boundaries_and_sha_precedence,
//! recomputed_integrity_fuzz_admits_only_gpu_consistent_records.

use super::{
    Digest, EXPECTED, ElementRange, File, Fixture, KarError, KarInspection, KarNestedRecord, KarPleProfile, Read,
    Section, Sha256, VerifiedKarPleArtifact, crc32, crc32_step, directory_digest, profile, put32, scalar, tiny_archive,
    verify_integrity_stream,
};

fn bit_step(mut crc: u32, bytes: &[u8]) -> u32 {
    for &byte in bytes {
        crc ^= u32::from(byte);
        for _ in 0..8 {
            crc = (crc >> 1) ^ if crc & 1 == 0 { 0 } else { 0xedb8_8320 };
        }
    }
    crc
}

struct Counted<'a> {
    bytes: &'a [u8],
    read: usize,
    eof: usize,
}

impl Read for Counted<'_> {
    fn read(&mut self, out: &mut [u8]) -> std::io::Result<usize> {
        let n = out.len().min(self.bytes.len());
        out[..n].copy_from_slice(&self.bytes[..n]);
        self.bytes = &self.bytes[n..];
        self.read += n;
        self.eof += usize::from(n == 0);
        Ok(n)
    }
}

fn assert_fused_crc_equals_the_bitwise_reference() {
    let mut domain: Vec<u8> = (0..=255).collect();
    domain.extend((0..4097).map(|i| ((i * 29 + i / 7) & 255) as u8));
    assert_eq!(crc32(b"123456789"), 0xcbf4_3926);
    assert_eq!(crc32(&[]), 0);
    for initial in [0, !0, 0x1234_5678, 0x8000_0001] {
        for chunk in [1, 7, 256, 1025] {
            let folded = domain.chunks(chunk).fold(initial, crc32_step);
            assert_eq!(folded, bit_step(initial, &domain));
        }
    }
}

fn stream_error(data: &[u8], sections: &[Section], total: u64, pin: &[u8; 32], buffer: &mut [u8]) -> KarError {
    verify_integrity_stream(&mut &data[..], sections, total, pin, buffer).unwrap_err()
}

fn assert_sha_mismatch(error: KarError) {
    assert!(matches!(error, KarError::Integrity("KAR full archive SHA-256 mismatch")));
}

fn assert_crc_mismatch(error: KarError) {
    assert!(matches!(error, KarError::Integrity("KAR payload CRC-32 mismatch")));
}

fn assert_stream_reads_the_archive_once_and_decodes_the_literals(bytes: &[u8], inspection: &mut KarInspection) {
    let pin: [u8; 32] = Sha256::digest(bytes).into();
    for chunk in [1, 17, 255, 257, 1025, 2048] {
        let mut input = Counted { bytes, read: 0, eof: 0 };
        verify_integrity_stream(&mut input, &inspection.sections, bytes.len() as u64, &pin, &mut vec![0; chunk])
            .unwrap();
        assert_eq!(input.read, bytes.len()); // No separate payload reread.
        assert_eq!(input.eof, 1);
    }
    inspection.verify_integrity(bytes.len() as u64, &pin).unwrap();
    let row = inspection.decode_range("fixture.part0", 2, ElementRange { start: 0, count: 160 }, scalar).unwrap();
    for (i, value) in row.iter().enumerate() {
        assert_eq!(value.to_bits(), EXPECTED[i / 32][i % 4]);
    }
}

/// Metadata/padding and both payload sections remain covered by the SHA.
fn assert_changed_bytes_fail_the_sha(bytes: &[u8], inspection: &KarInspection) {
    let pin: [u8; 32] = Sha256::digest(bytes).into();
    for at in [700, 800, 1100] {
        let mut changed = bytes.to_vec();
        changed[at] ^= 1;
        let error = stream_error(&changed, &inspection.sections, bytes.len() as u64, &pin, &mut [0; 257]);
        assert_sha_mismatch(error);
    }
}

/// An archive whose second section carries a wrong stored CRC while its whole-file SHA is correct.
struct BadCrc {
    bytes: Vec<u8>,
    fixture: Fixture,
    pin: [u8; 32],
}

fn bad_crc_archive(bytes: &[u8]) -> BadCrc {
    let mut bad_crc = bytes.to_vec();
    put32(&mut bad_crc, 448 + 108, 0);
    directory_digest(&mut bad_crc);
    let fixture = Fixture::new(&bad_crc);
    let pin: [u8; 32] = Sha256::digest(&bad_crc).into();
    BadCrc { bytes: bad_crc, fixture, pin }
}

/// An admitted header can contain a wrong stored CRC while its whole-file
/// SHA is correct. Preserve CRC failure, including after the first section.
fn assert_stored_crc_failure_is_preserved(bad: &BadCrc, pin: &[u8; 32]) {
    let bad_inspection = bad.fixture.inspect();
    let total = bad.bytes.len() as u64;
    assert_crc_mismatch(stream_error(&bad.bytes, &bad_inspection.sections, total, &bad.pin, &mut [0; 1025]));
    assert_sha_mismatch(stream_error(&bad.bytes, &bad_inspection.sections, total, pin, &mut [0; 257]));
}

fn assert_length_changes_fail_the_sha(bytes: &[u8], inspection: &KarInspection) {
    let pin: [u8; 32] = Sha256::digest(bytes).into();
    for length in [bytes.len() - 1, bytes.len() + 1] {
        let mut altered = bytes.to_vec();
        altered.resize(length, 0);
        assert_sha_mismatch(stream_error(&altered, &inspection.sections, bytes.len() as u64, &pin, &mut [0; 257]));
    }
}

/// The file-backed (read-ahead) scan agrees with the stream scan on every verdict: a changed payload byte
/// is a SHA mismatch even though the section CRC fails too, and a longer or shorter file is refused.
fn assert_file_backed_scan_agrees_with_the_stream_scan(bytes: &[u8], bad: &BadCrc) {
    let pin: [u8; 32] = Sha256::digest(bytes).into();
    for at in [800usize, 1100] {
        let mut changed = bytes.to_vec();
        changed[at] ^= 1;
        let changed_fixture = Fixture::new(&changed);
        let mut changed_inspection = changed_fixture.inspect();
        let error = changed_inspection.verify_integrity(bytes.len() as u64, &pin).unwrap_err();
        assert_sha_mismatch(error);
    }
    let mut short_inspection = Fixture::new(bytes).inspect();
    let error = short_inspection.verify_integrity(bytes.len() as u64 + 1, &pin).unwrap_err();
    assert!(matches!(error, KarError::Io(_) | KarError::Range(_)), "{error:?}");
    let mut bad_crc_inspection = bad.fixture.inspect();
    let error = bad_crc_inspection.verify_integrity(bad.bytes.len() as u64, &bad.pin).unwrap_err();
    assert_crc_mismatch(error);
}

#[test]
fn fused_integrity_scan_preserves_crc_bits_boundaries_and_sha_precedence() {
    assert_fused_crc_equals_the_bitwise_reference();
    let bytes = tiny_archive();
    let fixture = Fixture::new(&bytes);
    let mut inspection = fixture.inspect();
    let pin: [u8; 32] = Sha256::digest(&bytes).into();
    assert_stream_reads_the_archive_once_and_decodes_the_literals(&bytes, &mut inspection);
    assert_changed_bytes_fail_the_sha(&bytes, &inspection);
    let bad = bad_crc_archive(&bytes);
    assert_stored_crc_failure_is_preserved(&bad, &pin);
    assert_length_changes_fail_the_sha(&bytes, &inspection);
    assert_file_backed_scan_agrees_with_the_stream_scan(&bytes, &bad);
    // The public verifier still goes through the combined scan before mapping;
    // no successful serving capability can be minted from this miniature file.
    let error = VerifiedKarPleArtifact::verify(
        bad.fixture.inspect().into_owner_controlled(),
        KarPleProfile::new(profile(&bad.bytes)).unwrap(),
    )
    .err()
    .unwrap();
    assert_crc_mismatch(error);
}

/// xorshift64*; deterministic, fixed seed only.
struct Xorshift(u64);

impl Xorshift {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_f491_4f6c_dd1d)
    }
}

/// One mutated copy of `base` with its digest and CRC recomputed; `None` when the mutation changed nothing.
fn recomputed_mutation(base: &[u8], at: usize, round: u32, rng: &mut Xorshift) -> Option<Vec<u8>> {
    let mut b = base.to_vec();
    let old = b[at];
    b[at] = match round {
        0 => old ^ 1,
        1 => old.wrapping_add(1),
        2 => old.wrapping_sub(1),
        3 => 0,
        4 => 0xff,
        5 => old ^ 0x80,
        _ => rng.next() as u8,
    };
    if b[at] == old {
        return None;
    }
    directory_digest(&mut b);
    Some(b)
}

/// What an admitted mutation is checked against: the inspection, the mutated byte and the archive length.
struct FuzzCase<'a> {
    inspection: &'a KarInspection,
    at: usize,
    archive_len: u64,
}

fn assert_ranges_stay_inside_the_section(
    case: &FuzzCase<'_>,
    record: &KarNestedRecord,
    plan: &crate::kar_kernel_model::WindowPlan,
) {
    let section_end = record.section_offset + record.section_bytes;
    for range in plan.ranges() {
        assert!(
            range.archive_offset >= record.section_offset
                && range.archive_offset + range.len <= section_end
                && section_end <= case.archive_len,
            "byte {}: range {range:?} escapes section",
            case.at
        );
    }
}

fn assert_level2_window_equals_the_cpu_oracle(case: &FuzzCase<'_>, record: &KarNestedRecord, got: (&[f32], u64, u64)) {
    let (out, start, count) = got;
    let want = case.inspection.clone_decode_for_fuzz(&record.name, 2, start as usize, count as usize);
    if let Some(want) = want {
        assert_eq!(
            out.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            want.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            "byte {} window {start}+{count}",
            case.at
        );
    }
}

/// Plans, stages and decodes one window; `false` when the planner refuses it.
fn check_fuzz_window(case: &FuzzCase<'_>, record: &KarNestedRecord, window: (u8, u64, u64)) -> bool {
    use crate::kar_kernel_model::{kernel_decode, plan_window};
    use crate::kar_levels::stage_window;
    let (level, start, count) = window;
    let Ok(plan) = plan_window(record, level, start, count) else {
        return false;
    };
    assert_ranges_stay_inside_the_section(case, record, &plan);
    let packet = stage_window(case.inspection, &plan).unwrap();
    let mut out = vec![0f32; count as usize];
    let status = kernel_decode(&plan.params, &packet, &mut out);
    assert!(status == 0 || status == 2, "byte {}: status {status}", case.at);
    if status == 0 && level == 2 && record.group == 32 && record.planes_stored == 2 {
        assert_level2_window_equals_the_cpu_oracle(case, record, (&out, start, count));
    }
    true
}

/// 24 random windows of every record the inspector admitted; returns the number planned.
fn check_admitted_records(case: &FuzzCase<'_>, rng: &mut Xorshift) -> usize {
    let records = case
        .inspection
        .nested_records()
        .unwrap_or_else(|e| panic!("inspector admitted what the descriptor rejects: byte {} -> {e}", case.at));
    let mut windows = 0usize;
    for record in &records {
        for _ in 0..24 {
            let level = 2 + (rng.next() % 4) as u8;
            let start = rng.next() % record.n_elements;
            let count = 1 + rng.next() % (record.n_elements - start).min(400);
            if check_fuzz_window(case, record, (level, start, count)) {
                windows += 1;
            }
        }
    }
    windows
}

/// Directory/header fuzz with the digest and CRC recomputed, so the mutation
/// reaches the structural validators instead of the integrity checks. Whatever
/// the inspector admits must be fully consistent for the GPU path: the nested
/// descriptor validator agrees, every planned byte range stays inside the
/// record's own section, staging succeeds and the kernel model never panics or
/// reports anything but a clean/non-finite status. Level-2 windows must also
/// equal the file-backed CPU oracle bit for bit.
#[test]
fn recomputed_integrity_fuzz_admits_only_gpu_consistent_records() {
    let base = tiny_archive();
    let mut rng = Xorshift(0x0bad_c0de_dead_beefu64);
    let directory = std::env::temp_dir().join(format!("kar-fuzz-{}", std::process::id()));
    std::fs::create_dir_all(&directory).unwrap();
    let path = directory.join("fuzz.kar");
    let (mut admitted, mut windows) = (0usize, 0usize);
    // Every header field byte and every directory byte, several values each.
    let positions: Vec<usize> = (24..160).chain(256..640).collect();
    for &at in &positions {
        for round in 0..10 {
            let Some(b) = recomputed_mutation(&base, at, round, &mut rng) else {
                continue;
            };
            std::fs::write(&path, &b).unwrap();
            let Ok(inspection) = KarInspection::inspect(File::open(&path).unwrap()) else {
                continue;
            };
            admitted += 1;
            let case = FuzzCase { inspection: &inspection, at, archive_len: b.len() as u64 };
            windows += check_admitted_records(&case, &mut rng);
        }
    }
    std::fs::remove_dir_all(&directory).unwrap();
    assert!(admitted > 100 && windows > 100, "{admitted} {windows}");
}
