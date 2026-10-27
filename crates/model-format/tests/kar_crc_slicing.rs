//! Pure source-only CRC refinement proof. Never mints an archive/model capability.
use super::*;

// Literal ORIGINAL scalar transition, evaluated FIRST in every comparison.
fn scalar_step(mut crc: u32, bytes: &[u8]) -> u32 {
    for &byte in bytes {
        crc = (crc >> 8) ^ CRC32_TABLE[((crc ^ u32::from(byte)) & 255) as usize];
    }
    crc
}

fn scalar_integrity_stream(
    file: &mut impl Read,
    sections: &[Section],
    bytes: u64,
    pin: &[u8; 32],
    buffer: &mut [u8],
) -> Result<(), KarError> {
    integrity_sections(sections, bytes)?;
    if buffer.is_empty() {
        return Err(KarError::Range("KAR integrity buffer is empty"));
    }
    let mut digest = Sha256::new();
    let mut total = 0u64;
    let mut index = 0;
    let mut crc = !0u32;
    let mut crc_failed = false;
    loop {
        let n = file.read(buffer).map_err(KarError::Io)?;
        if n == 0 {
            break;
        }
        let end = total
            .checked_add(n as u64)
            .ok_or(KarError::Range("KAR hash length overflow"))?;
        digest.update(&buffer[..n]); // Metadata and padding belong to the SHA too.
        while let Some(section) = sections.get(index) {
            if section.offset >= end {
                break;
            }
            let section_end = section.offset + section.bytes; // Checked above.
            let start = total.max(section.offset);
            let stop = end.min(section_end);
            crc = scalar_step(
                crc,
                &buffer[(start - total) as usize..(stop - total) as usize],
            );
            if stop != section_end {
                break;
            }
            crc_failed |= !crc != section.crc32;
            crc = !0u32;
            index += 1;
        }
        total = end;
    }
    // A CRC failure never shortcuts the full hash or changes SHA-first precedence.
    if total != bytes || digest.finalize().as_slice() != pin {
        return Err(KarError::Integrity("KAR full archive SHA-256 mismatch"));
    }
    if crc_failed || index != sections.len() {
        return Err(KarError::Integrity("KAR payload CRC-32 mismatch"));
    }
    Ok(())
}

struct Counted<'a> {
    bytes: &'a [u8],
    position: usize,
    limit: usize,
    fail_at: Option<usize>,
    calls: usize,
}
impl Read for Counted<'_> {
    fn read(&mut self, out: &mut [u8]) -> std::io::Result<usize> {
        self.calls += 1;
        if self.fail_at == Some(self.position) {
            return Err(std::io::Error::other("fixed CRC fixture read failure"));
        }
        let remaining = self.bytes.len() - self.position;
        let until_failure = self.fail_at.map_or(remaining, |at| at - self.position);
        let count = out.len().min(self.limit).min(remaining).min(until_failure);
        out[..count].copy_from_slice(&self.bytes[self.position..self.position + count]);
        self.position += count;
        Ok(count)
    }
}
fn outcome(result: Result<(), KarError>) -> String {
    match result {
        Ok(()) => "ok".into(),
        Err(KarError::Io(error)) => format!("io:{:?}:{error}", error.kind()),
        Err(error) => format!("{error:?}"),
    }
}
fn compare_stream(
    bytes: &[u8],
    sections: &[Section],
    expected_bytes: u64,
    pin: &[u8; 32],
    chunk: usize,
    fail_at: Option<usize>,
    expected: &str,
) {
    let reader = || Counted {
        bytes,
        position: 0,
        limit: chunk,
        fail_at,
        calls: 0,
    };
    let mut old = reader();
    let old_result = outcome(scalar_integrity_stream(
        &mut old,
        sections,
        expected_bytes,
        pin,
        &mut vec![0; chunk],
    ));
    assert_eq!(old_result, expected);
    let mut changed = reader();
    let changed_result = outcome(verify_integrity_stream(
        &mut changed,
        sections,
        expected_bytes,
        pin,
        &mut vec![0; chunk],
    ));
    assert_eq!(changed_result, old_result);
    assert_eq!(changed.position, old.position);
    assert_eq!(changed.calls, old.calls);
    if fail_at.is_none() && chunk != 0 && expected != "Range(\"KAR integrity section bounds\")" {
        assert_eq!(changed.position, bytes.len()); // Bad CRC never shortcuts the full SHA read.
    }
}

#[test]
fn original_first_crc_slicing_states_tails_splits_and_stream_precedence() {
    let domain: Vec<u8> = (0..1033).map(|i| ((i * 29 + i / 7) & 255) as u8).collect();
    let mut states = vec![0, !0, 0x1234_5678, 0x8000_0001];
    let mut state = 0x6d2b_79f5u32;
    for _ in 0..60 {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        states.push(state);
    }
    let mut comparisons = 0usize;
    for &initial in &states {
        for offset in 0..8 {
            for length in 0..=257 {
                let bytes = &domain[offset..offset + length];
                let old = scalar_step(initial, bytes);
                assert_eq!(crc32_step(initial, bytes), old);
                comparisons += 1;
            }
        }
    }
    for &initial in &states[..16] {
        for length in (0..=33).chain([63, 64, 65, 127, 128, 129, 255, 256, 257]) {
            let bytes = &domain[..length];
            for split in 0..=length {
                let old_mid = scalar_step(initial, &bytes[..split]);
                let old = scalar_step(old_mid, &bytes[split..]);
                let mid = crc32_step(initial, &bytes[..split]);
                assert_eq!(mid, old_mid);
                assert_eq!(crc32_step(mid, &bytes[split..]), old);
                comparisons += 1;
            }
        }
        for chunk in 1..=33 {
            let old = domain.chunks(chunk).fold(initial, scalar_step);
            assert_eq!(domain.chunks(chunk).fold(initial, crc32_step), old);
            comparisons += 1;
        }
    }
    let old = !scalar_step(!0, b"123456789");
    assert_eq!(old, 0xcbf4_3926);
    assert_eq!(crc32(b"123456789"), old);
    let old = !scalar_step(!0, &[]);
    assert_eq!(old, 0);
    assert_eq!(crc32(&[]), old);

    let bytes = &domain[..187];
    let pin: [u8; 32] = Sha256::digest(bytes).into();
    let bounds = [17usize, 18, 25, 33, 42, 73, 106, 187];
    let sections = || {
        bounds
            .windows(2)
            .map(|pair| Section {
                offset: pair[0] as u64,
                bytes: (pair[1] - pair[0]) as u64,
                crc32: !scalar_step(!0, &bytes[pair[0]..pair[1]]),
            })
            .collect::<Vec<_>>()
    };
    let sha_failure = "Integrity(\"KAR full archive SHA-256 mismatch\")";
    let crc_failure = "Integrity(\"KAR payload CRC-32 mismatch\")";
    let range_failure = "Range(\"KAR integrity section bounds\")";
    let read_failure = "io:Other:fixed CRC fixture read failure";
    let mut stream_comparisons = 0usize;
    for chunk in [1, 2, 7, 8, 9, 15, 16, 17, 31, 32, 33, 64, 257] {
        let good = sections();
        compare_stream(bytes, &good, 187, &pin, chunk, None, "ok");
        let mut bad = sections();
        bad[0].crc32 ^= 1;
        bad[6].crc32 ^= 1;
        compare_stream(bytes, &bad, 187, &pin, chunk, None, crc_failure);
        let mut wrong_pin = pin;
        wrong_pin[31] ^= 1;
        compare_stream(bytes, &bad, 187, &wrong_pin, chunk, None, sha_failure);
        let mut metadata_bad = bytes.to_vec();
        metadata_bad[3] ^= 1;
        compare_stream(&metadata_bad, &good, 187, &pin, chunk, None, sha_failure);
        let mut payload_bad = bytes.to_vec();
        payload_bad[186] ^= 1;
        compare_stream(&payload_bad, &good, 187, &pin, chunk, None, sha_failure);
        compare_stream(&bytes[..186], &bad, 187, &pin, chunk, None, sha_failure);
        compare_stream(&domain[..188], &bad, 187, &pin, chunk, None, sha_failure);
        // Even an already detected CRC mismatch cannot hide a later read failure.
        for at in [0, 17, 18, 33, 186, 187] {
            compare_stream(bytes, &bad, 187, &pin, chunk, Some(at), read_failure);
        }
        let mut invalid = sections();
        invalid[1].offset += 1;
        compare_stream(bytes, &invalid, 187, &pin, chunk, Some(0), range_failure);
        let mut overflow = sections();
        overflow[6].bytes = u64::MAX;
        compare_stream(bytes, &overflow, 187, &pin, chunk, Some(0), range_failure);
        stream_comparisons += 15;
    }
    compare_stream(
        bytes,
        &sections(),
        187,
        &pin,
        0,
        None,
        "Range(\"KAR integrity buffer is empty\")",
    );
    stream_comparisons += 1;
    assert_eq!(comparisons, 163792);
    assert_eq!(stream_comparisons, 196);
    eprintln!(
        "CRC-SLICING: scalar-first rolling_comparisons={comparisons} stream_comparisons={stream_comparisons} exact_required=true performance_measured=false"
    );
}
