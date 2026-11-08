//! Pure source-only CRC refinement proof. Never mints an archive/model capability.
use super::*;

// Literal ORIGINAL scalar transition, evaluated FIRST in every comparison.
fn scalar_step(mut crc: u32, bytes: &[u8]) -> u32 {
    for &byte in bytes {
        crc = (crc >> 8) ^ CRC32_TABLE[((crc ^ u32::from(byte)) & 255) as usize];
    }
    crc
}

/// Running state of the scalar-first integrity pass.
struct ScalarPass {
    digest: Sha256,
    total: u64,
    index: usize,
    crc: u32,
    crc_failed: bool,
}

impl ScalarPass {
    fn new() -> Self {
        ScalarPass { digest: Sha256::new(), total: 0, index: 0, crc: !0u32, crc_failed: false }
    }

    fn absorb(&mut self, sections: &[Section], chunk: &[u8]) -> Result<(), KarError> {
        let end = self.total.checked_add(chunk.len() as u64).ok_or(KarError::Range("KAR hash length overflow"))?;
        self.digest.update(chunk); // Metadata and padding belong to the SHA too.
        while let Some(section) = sections.get(self.index) {
            if section.offset >= end {
                break;
            }
            let section_end = section.offset + section.bytes; // Checked above.
            let start = self.total.max(section.offset);
            let stop = end.min(section_end);
            self.crc = scalar_step(self.crc, &chunk[(start - self.total) as usize..(stop - self.total) as usize]);
            if stop != section_end {
                break;
            }
            self.crc_failed |= !self.crc != section.crc32;
            self.crc = !0u32;
            self.index += 1;
        }
        self.total = end;
        Ok(())
    }

    fn finish(self, sections: &[Section], bytes: u64, pin: &[u8; 32]) -> Result<(), KarError> {
        // A CRC failure never shortcuts the full hash or changes SHA-first precedence.
        if self.total != bytes || self.digest.finalize().as_slice() != pin {
            return Err(KarError::Integrity("KAR full archive SHA-256 mismatch"));
        }
        if self.crc_failed || self.index != sections.len() {
            return Err(KarError::Integrity("KAR payload CRC-32 mismatch"));
        }
        Ok(())
    }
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
    let mut pass = ScalarPass::new();
    loop {
        let n = file.read(buffer).map_err(KarError::Io)?;
        if n == 0 {
            break;
        }
        pass.absorb(sections, &buffer[..n])?;
    }
    pass.finish(sections, bytes, pin)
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
/// What the integrity stream verifies: the sections, the byte count and the pinned digest.
struct IntegrityStream<'a> {
    sections: &'a [Section],
    expected_bytes: u64,
    pin: &'a [u8; 32],
}

impl<'a> IntegrityStream<'a> {
    /// The sections, byte count and pinned digest to verify.
    fn new(sections: &'a [Section], expected_bytes: u64, pin: &'a [u8; 32]) -> Self {
        Self { sections, expected_bytes, pin }
    }
}

/// How the test reader hands the bytes out: at most `chunk` per read, failing at offset `fail_at` when set.
#[derive(Clone, Copy)]
struct ReaderPlan {
    chunk_bytes: usize,
    fail_at: Option<usize>,
}

impl ReaderPlan {
    /// A reader that hands out `chunk` bytes per read and fails at `fail_at` when set.
    fn new(chunk: usize, fail_at: Option<usize>) -> Self {
        Self { chunk_bytes: chunk, fail_at }
    }
}

fn compare_stream(bytes: &[u8], case: IntegrityStream<'_>, reader: ReaderPlan, expected: &str) {
    let IntegrityStream { sections, expected_bytes, pin } = case;
    let ReaderPlan { chunk_bytes: chunk, fail_at } = reader;
    let reader = || Counted { bytes, position: 0, limit: chunk, fail_at, calls: 0 };
    let mut old = reader();
    let old_result = outcome(scalar_integrity_stream(&mut old, sections, expected_bytes, pin, &mut vec![0; chunk]));
    assert_eq!(old_result, expected);
    let mut changed = reader();
    let changed_result =
        outcome(verify_integrity_stream(&mut changed, sections, expected_bytes, pin, &mut vec![0; chunk]));
    assert_eq!(changed_result, old_result);
    assert_eq!(changed.position, old.position);
    assert_eq!(changed.calls, old.calls);
    if fail_at.is_none() && chunk != 0 && expected != "Range(\"KAR integrity section bounds\")" {
        assert_eq!(changed.position, bytes.len()); // Bad CRC never shortcuts the full SHA read.
    }
}

fn crc_states() -> Vec<u32> {
    let mut states = vec![0, !0, 0x1234_5678, 0x8000_0001];
    let mut state = 0x6d2b_79f5u32;
    for _ in 0..60 {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        states.push(state);
    }
    states
}

/// Every start state, alignment and length up to 257 bytes; returns the number of comparisons.
fn assert_every_alignment_and_length(domain: &[u8], states: &[u32]) -> usize {
    let mut comparisons = 0usize;
    for &initial in states {
        for offset in 0..8 {
            for length in 0..=257 {
                let bytes = &domain[offset..offset + length];
                let old = scalar_step(initial, bytes);
                assert_eq!(crc32_step(initial, bytes), old);
                comparisons += 1;
            }
        }
    }
    comparisons
}

/// Every split point of the interesting lengths, and every fixed chunking; returns the number of comparisons.
fn assert_every_split_and_chunking(domain: &[u8], states: &[u32]) -> usize {
    let mut comparisons = 0usize;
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
    comparisons
}

fn assert_standard_check_values() {
    let old = !scalar_step(!0, b"123456789");
    assert_eq!(old, 0xcbf4_3926);
    assert_eq!(crc32(b"123456789"), old);
    let old = !scalar_step(!0, &[]);
    assert_eq!(old, 0);
    assert_eq!(crc32(&[]), old);
}

const SECTION_BOUNDS: [usize; 8] = [17, 18, 25, 33, 42, 73, 106, 187];
const SHA_FAILURE: &str = "Integrity(\"KAR full archive SHA-256 mismatch\")";
const CRC_FAILURE: &str = "Integrity(\"KAR payload CRC-32 mismatch\")";
const RANGE_FAILURE: &str = "Range(\"KAR integrity section bounds\")";
const READ_FAILURE: &str = "io:Other:fixed CRC fixture read failure";

fn crc_sections(bytes: &[u8]) -> Vec<Section> {
    SECTION_BOUNDS
        .windows(2)
        .map(|pair| Section {
            offset: pair[0] as u64,
            bytes: (pair[1] - pair[0]) as u64,
            crc32: !scalar_step(!0, &bytes[pair[0]..pair[1]]),
        })
        .collect::<Vec<_>>()
}

/// The archive under test: its first 187 bytes, the longer domain they come from and their SHA-256 pin.
struct StreamCase<'a> {
    bytes: &'a [u8],
    domain: &'a [u8],
    pin: [u8; 32],
}

impl StreamCase<'_> {
    /// A bad CRC never hides a SHA failure; a bad SHA or a short or long stream is a SHA failure.
    fn assert_sha_precedes_crc(&self, chunk: usize) {
        let (bytes, pin) = (self.bytes, &self.pin);
        let good = crc_sections(bytes);
        compare_stream(bytes, IntegrityStream::new(&good, 187, pin), ReaderPlan::new(chunk, None), "ok");
        let mut bad = crc_sections(bytes);
        bad[0].crc32 ^= 1;
        bad[6].crc32 ^= 1;
        compare_stream(bytes, IntegrityStream::new(&bad, 187, pin), ReaderPlan::new(chunk, None), CRC_FAILURE);
        let mut wrong_pin = self.pin;
        wrong_pin[31] ^= 1;
        compare_stream(bytes, IntegrityStream::new(&bad, 187, &wrong_pin), ReaderPlan::new(chunk, None), SHA_FAILURE);
        let mut metadata_bad = bytes.to_vec();
        metadata_bad[3] ^= 1;
        compare_stream(&metadata_bad, IntegrityStream::new(&good, 187, pin), ReaderPlan::new(chunk, None), SHA_FAILURE);
        let mut payload_bad = bytes.to_vec();
        payload_bad[186] ^= 1;
        compare_stream(&payload_bad, IntegrityStream::new(&good, 187, pin), ReaderPlan::new(chunk, None), SHA_FAILURE);
        compare_stream(&bytes[..186], IntegrityStream::new(&bad, 187, pin), ReaderPlan::new(chunk, None), SHA_FAILURE);
        compare_stream(
            &self.domain[..188],
            IntegrityStream::new(&bad, 187, pin),
            ReaderPlan::new(chunk, None),
            SHA_FAILURE,
        );
    }

    /// A read failure wins over a CRC mismatch; bad section bounds are refused before any read.
    fn assert_read_failures_and_bad_bounds(&self, chunk: usize) {
        let (bytes, pin) = (self.bytes, &self.pin);
        let mut bad = crc_sections(bytes);
        bad[0].crc32 ^= 1;
        bad[6].crc32 ^= 1;
        // Even an already detected CRC mismatch cannot hide a later read failure.
        for at in [0, 17, 18, 33, 186, 187] {
            compare_stream(bytes, IntegrityStream::new(&bad, 187, pin), ReaderPlan::new(chunk, Some(at)), READ_FAILURE);
        }
        let mut invalid = crc_sections(bytes);
        invalid[1].offset += 1;
        compare_stream(bytes, IntegrityStream::new(&invalid, 187, pin), ReaderPlan::new(chunk, Some(0)), RANGE_FAILURE);
        let mut overflow = crc_sections(bytes);
        overflow[6].bytes = u64::MAX;
        compare_stream(
            bytes,
            IntegrityStream::new(&overflow, 187, pin),
            ReaderPlan::new(chunk, Some(0)),
            RANGE_FAILURE,
        );
    }
}

#[test]
fn original_first_crc_slicing_states_tails_splits_and_stream_precedence() {
    let domain: Vec<u8> = (0..1033).map(|i| ((i * 29 + i / 7) & 255) as u8).collect();
    let states = crc_states();
    let mut comparisons = assert_every_alignment_and_length(&domain, &states);
    comparisons += assert_every_split_and_chunking(&domain, &states);
    assert_standard_check_values();

    let bytes = &domain[..187];
    let case = StreamCase { bytes, domain: &domain, pin: Sha256::digest(bytes).into() };
    let mut stream_comparisons = 0usize;
    for chunk in [1, 2, 7, 8, 9, 15, 16, 17, 31, 32, 33, 64, 257] {
        case.assert_sha_precedes_crc(chunk);
        case.assert_read_failures_and_bad_bounds(chunk);
        stream_comparisons += 15;
    }
    compare_stream(
        bytes,
        IntegrityStream::new(&crc_sections(bytes), 187, &case.pin),
        ReaderPlan::new(0, None),
        "Range(\"KAR integrity buffer is empty\")",
    );
    stream_comparisons += 1;
    assert_eq!(comparisons, 163792);
    assert_eq!(stream_comparisons, 196);
    eprintln!(
        "CRC-SLICING: scalar-first rolling_comparisons={comparisons} stream_comparisons={stream_comparisons} \
         exact_required=true performance_measured=false"
    );
}
