//! Tests of mod by topic (moved out of the test file by STRA-338): fused_integrity_scan_preserves_crc_bits_boundaries_and_sha_precedence, recomputed_integrity_fuzz_admits_only_gpu_consistent_records.

#[allow(unused_imports)]
use super::*;


#[test]
fn fused_integrity_scan_preserves_crc_bits_boundaries_and_sha_precedence() {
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
    let bytes = tiny_archive();
    let fixture = Fixture::new(&bytes);
    let mut inspection = fixture.inspect();
    let pin: [u8; 32] = Sha256::digest(&bytes).into();
    for chunk in [1, 17, 255, 257, 1025, 2048] {
        let mut input = Counted {
            bytes: &bytes,
            read: 0,
            eof: 0,
        };
        verify_integrity_stream(
            &mut input,
            &inspection.sections,
            bytes.len() as u64,
            &pin,
            &mut vec![0; chunk],
        )
        .unwrap();
        assert_eq!(input.read, bytes.len()); // No separate payload reread.
        assert_eq!(input.eof, 1);
    }
    inspection
        .verify_integrity(bytes.len() as u64, &pin)
        .unwrap();
    let row = inspection
        .decode_range("fixture.part0", 2, 0, 160, scalar)
        .unwrap();
    for (i, value) in row.iter().enumerate() {
        assert_eq!(value.to_bits(), EXPECTED[i / 32][i % 4]);
    }
    // Metadata/padding and both payload sections remain covered by the SHA.
    for at in [700, 800, 1100] {
        let mut changed = bytes.clone();
        changed[at] ^= 1;
        let error = verify_integrity_stream(
            &mut &changed[..],
            &inspection.sections,
            bytes.len() as u64,
            &pin,
            &mut [0; 257],
        )
        .unwrap_err();
        assert!(matches!(
            error,
            KarError::Integrity("KAR full archive SHA-256 mismatch")
        ));
    }
    // An admitted header can contain a wrong stored CRC while its whole-file
    // SHA is correct. Preserve CRC failure, including after the first section.
    let mut bad_crc = bytes.clone();
    put32(&mut bad_crc, 448 + 108, 0);
    directory_digest(&mut bad_crc);
    let bad_fixture = Fixture::new(&bad_crc);
    let bad_inspection = bad_fixture.inspect();
    let bad_pin: [u8; 32] = Sha256::digest(&bad_crc).into();
    let error = verify_integrity_stream(
        &mut &bad_crc[..],
        &bad_inspection.sections,
        bad_crc.len() as u64,
        &bad_pin,
        &mut [0; 1025],
    )
    .unwrap_err();
    assert!(matches!(
        error,
        KarError::Integrity("KAR payload CRC-32 mismatch")
    ));
    let error = verify_integrity_stream(
        &mut &bad_crc[..],
        &bad_inspection.sections,
        bad_crc.len() as u64,
        &pin,
        &mut [0; 257],
    )
    .unwrap_err();
    assert!(matches!(
        error,
        KarError::Integrity("KAR full archive SHA-256 mismatch")
    ));
    for length in [bytes.len() - 1, bytes.len() + 1] {
        let mut altered = bytes.clone();
        altered.resize(length, 0);
        let error = verify_integrity_stream(
            &mut &altered[..],
            &inspection.sections,
            bytes.len() as u64,
            &pin,
            &mut [0; 257],
        )
        .unwrap_err();
        assert!(matches!(
            error,
            KarError::Integrity("KAR full archive SHA-256 mismatch")
        ));
    }
    // The file-backed (read-ahead) scan agrees with the stream scan on every verdict: a changed payload byte
    // is a SHA mismatch even though the section CRC fails too, and a longer or shorter file is refused.
    for at in [800usize, 1100] {
        let mut changed = bytes.clone();
        changed[at] ^= 1;
        let changed_fixture = Fixture::new(&changed);
        let mut changed_inspection = changed_fixture.inspect();
        let error = changed_inspection
            .verify_integrity(bytes.len() as u64, &pin)
            .unwrap_err();
        assert!(matches!(
            error,
            KarError::Integrity("KAR full archive SHA-256 mismatch")
        ));
    }
    let mut short_inspection = Fixture::new(&bytes).inspect();
    let error = short_inspection
        .verify_integrity(bytes.len() as u64 + 1, &pin)
        .unwrap_err();
    assert!(
        matches!(error, KarError::Io(_) | KarError::Range(_)),
        "{error:?}"
    );
    let mut bad_crc_inspection = bad_fixture.inspect();
    let error = bad_crc_inspection
        .verify_integrity(bad_crc.len() as u64, &bad_pin)
        .unwrap_err();
    assert!(matches!(
        error,
        KarError::Integrity("KAR payload CRC-32 mismatch")
    ));
    // The public verifier still goes through the combined scan before mapping;
    // no successful serving capability can be minted from this miniature file.
    let error = VerifiedKarPleArtifact::verify(
        bad_inspection.into_owner_controlled(),
        KarPleProfile::new(profile(&bad_crc)).unwrap(),
    )
    .err()
    .unwrap();
    assert!(matches!(
        error,
        KarError::Integrity("KAR payload CRC-32 mismatch")
    ));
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
    use crate::kar_kernel_model::{kernel_decode, plan_window};
    use crate::kar_levels::stage_window;
    let base = tiny_archive();
    let mut seed = 0x0bad_c0de_dead_beefu64;
    let mut next = move || {
        seed ^= seed >> 12;
        seed ^= seed << 25;
        seed ^= seed >> 27;
        seed.wrapping_mul(0x2545_f491_4f6c_dd1d)
    };
    let directory = std::env::temp_dir().join(format!("kar-fuzz-{}", std::process::id()));
    std::fs::create_dir_all(&directory).unwrap();
    let path = directory.join("fuzz.kar");
    let (mut admitted, mut windows) = (0usize, 0usize);
    // Every header field byte and every directory byte, several values each.
    let positions: Vec<usize> = (24..160).chain(256..640).collect();
    for &at in &positions {
        for round in 0..10 {
            let mut b = base.clone();
            let old = b[at];
            b[at] = match round {
                0 => old ^ 1,
                1 => old.wrapping_add(1),
                2 => old.wrapping_sub(1),
                3 => 0,
                4 => 0xff,
                5 => old ^ 0x80,
                _ => next() as u8,
            };
            if b[at] == old {
                continue;
            }
            directory_digest(&mut b);
            std::fs::write(&path, &b).unwrap();
            let Ok(inspection) = KarInspection::inspect(File::open(&path).unwrap()) else {
                continue;
            };
            admitted += 1;
            let records = inspection
                .nested_records()
                .unwrap_or_else(|e| panic!("inspector admitted what the descriptor rejects: byte {at} -> {e}"));
            for record in &records {
                let section_end = record.section_offset + record.section_bytes;
                for _ in 0..24 {
                    let level = 2 + (next() % 4) as u8;
                    let start = next() % record.n_elements;
                    let count = 1 + next() % (record.n_elements - start).min(400);
                    let Ok(plan) = plan_window(record, level, start, count) else {
                        continue;
                    };
                    for range in plan.ranges() {
                        assert!(
                            range.archive_offset >= record.section_offset
                                && range.archive_offset + range.len <= section_end
                                && section_end <= b.len() as u64,
                            "byte {at}: range {range:?} escapes section"
                        );
                    }
                    let packet = stage_window(&inspection, &plan).unwrap();
                    let mut out = vec![0f32; count as usize];
                    let status = kernel_decode(&plan.params, &packet, &mut out);
                    assert!(status == 0 || status == 2, "byte {at}: status {status}");
                    if status == 0 && level == 2 && record.group == 32 && record.planes_stored == 2
                    {
                        let want = inspection
                            .clone_decode_for_fuzz(&record.name, 2, start as usize, count as usize);
                        if let Some(want) = want {
                            assert_eq!(
                                out.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                                want.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                                "byte {at} window {start}+{count}"
                            );
                        }
                    }
                    windows += 1;
                }
            }
        }
    }
    std::fs::remove_dir_all(&directory).unwrap();
    assert!(admitted > 100 && windows > 100, "{admitted} {windows}");
}
