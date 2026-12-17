//! ONE sanitized actual-FD transport/precedence test, no model certificate.
use super::*;
use std::time::{SystemTime, UNIX_EPOCH};

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|byte| format!("{byte:02x}")).collect()
}

struct Fixture {
    directory: std::path::PathBuf,
    path: std::path::PathBuf,
    bytes: Vec<u8>,
}
impl Fixture {
    fn new() -> Self {
        let nonce = SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos();
        let directory = std::env::temp_dir().join(format!("leleka-digest-capture-{}-{nonce}", std::process::id()));
        std::fs::create_dir(&directory).unwrap();
        let path = directory.join("public.gguf");
        let mut bytes = b"GGUF".to_vec();
        bytes.extend(3u32.to_le_bytes());
        bytes.extend(1u64.to_le_bytes());
        bytes.extend(0u64.to_le_bytes());
        let name = b"public.digest.capture";
        bytes.extend((name.len() as u64).to_le_bytes());
        bytes.extend(name);
        bytes.extend(1u32.to_le_bytes());
        bytes.extend(16u64.to_le_bytes());
        bytes.extend(0u32.to_le_bytes());
        bytes.extend(0u64.to_le_bytes());
        bytes.resize(bytes.len().div_ceil(32) * 32, 0);
        for word in [0x80000000u32, 0, 0x3f800000, 0xbf800000].into_iter().cycle().take(16) {
            bytes.extend(word.to_le_bytes());
        }
        std::fs::write(&path, &bytes).unwrap();
        Self { directory, path, bytes }
    }
    fn digest(&self) -> String {
        format!("sha256:{}", hex(&Sha256::digest(&self.bytes)))
    }
}
impl Drop for Fixture {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.directory);
    }
}

#[test]
fn original_stream_first_digest_capture_bytes_priority_coverage_and_source_ownership() {
    let fixture = Fixture::new();
    // ORIGINAL whole digest/index and old tensor stream FIRST, with real FD.
    let mut original = VerifiedGgufFile::open(&fixture.path, &fixture.digest()).unwrap();
    let expected = stream_whole_tensor(&mut original);
    let index = read_index_file(&mut original.file, fixture.bytes.len() as u64, true).unwrap();
    let resident = mint_from_stream(&fixture, &mut original, &index, &expected);
    let foreign = VerifiedGgufFile::open(&fixture.path, &fixture.digest()).unwrap();
    assert!(foreign.copy_resident_tensor(&resident, 0, vec![0; 64].into_boxed_slice()).is_err());
    check_chunk_widths(&fixture, &index, &expected);
    check_incomplete_captures(&fixture, &index, &mut original);
    let (new, deferred) = check_open_precedence(&fixture, &original);
    check_replaced_path(&fixture, &mut original, &resident, &expected);
    drop(resident);
    drop(foreign);
    drop(original);
    drop(new);
    drop(deferred);
    drop(fixture);
    check_admission_boundaries();
}

fn stream_whole_tensor(original: &mut VerifiedGgufFile) -> Vec<u8> {
    let mut expected = Vec::new();
    original
        .stream_tensor(0, 0, 64, |part| {
            expected.extend_from_slice(part);
            Ok(())
        })
        .unwrap();
    expected
}

/// The capture observes the whole-file digest stream; its bytes are the old stream's, and it mints a resident tensor.
fn mint_from_stream(
    fixture: &Fixture,
    original: &mut VerifiedGgufFile,
    index: &TensorIndex,
    expected: &[u8],
) -> ResidentTensor {
    let mut candidate = ProvisionalExpertSource::test_cells(index);
    let mut digest = Sha256::new();
    let mut position = 0;
    stream_file_span(&mut original.file, 0, fixture.bytes.len() as u64, |part| {
        digest.update(part);
        candidate.observe(position, part);
        position += part.len() as u64;
        Ok(())
    })
    .unwrap();
    assert_eq!(format!("sha256:{}", hex(&digest.finalize())), fixture.digest());
    assert_eq!(candidate.test_bytes().unwrap(), expected);
    let resident = candidate.test_mint(original).unwrap();
    let out = original.copy_resident_tensor(&resident, 3, vec![0; 17].into_boxed_slice()).unwrap();
    assert_eq!(&*out, &expected[3..20]);
    resident
}

/// Independent chunk sizes exercise exact overlaps, prefix/tail and zero
/// chunks. These private fixture cells cannot publish a Qwen model bank.
fn check_chunk_widths(fixture: &Fixture, index: &TensorIndex, expected: &[u8]) {
    for width in 1..=fixture.bytes.len() + 1 {
        let mut capture = ProvisionalExpertSource::test_cells(index);
        capture.observe(0, &[]);
        for (number, part) in fixture.bytes.chunks(width).enumerate() {
            capture.observe((number * width) as u64, part);
        }
        assert_eq!(capture.test_bytes().unwrap(), expected);
    }
}

/// A stream that skips the start of the tensor, or replays it, discards the capture.
fn check_incomplete_captures(fixture: &Fixture, index: &TensorIndex, original: &mut VerifiedGgufFile) {
    let start = index.summary.data_start;
    let mut missing = ProvisionalExpertSource::test_cells(index);
    missing.observe(start + 1, &fixture.bytes[start as usize + 1..]);
    assert!(missing.test_discarded());
    assert!(missing.test_mint(original).is_err());
    let mut replay = ProvisionalExpertSource::test_cells(index);
    replay.observe(0, &fixture.bytes);
    replay.observe(start, &fixture.bytes[start as usize..]);
    assert!(replay.test_discarded());
}

/// Optional real open on a tiny non-Qwen file still verifies SHA/index. Its
/// closed144 plan refuses privately; neither invalid KAR nor plan error is
/// surfaced before the original gates. No 50GB allocation in this fixture.
fn check_open_precedence(
    fixture: &Fixture,
    original: &VerifiedGgufFile,
) -> (VerifiedGgufFile, ProvisionalExpertSource) {
    let (new, deferred) = open_expert_capture(&fixture.path, &fixture.digest(), None).unwrap();
    assert!(deferred.test_discarded());
    assert_eq!(new.artifact_sha256(), original.artifact_sha256());
    assert_eq!(new.index().summary.file_size, original.index().summary.file_size);
    let wrong = format!("sha256:{}", "0".repeat(64));
    let old = VerifiedGgufFile::open(&fixture.path, &wrong).unwrap_err().to_string();
    let refused = match open_expert_capture(&fixture.path, &wrong, None) {
        Err(error) => error.to_string(),
        Ok(_) => panic!("wrong digest must fail"),
    };
    assert_eq!(old, refused);
    // Correct hash of malformed index: same original index failure wins, even
    // though provisional parse and observational budget already refused.
    let mut malformed = fixture.bytes.clone();
    malformed[0] = b'X';
    let malformed_path = fixture.directory.join("malformed.gguf");
    std::fs::write(&malformed_path, &malformed).unwrap();
    let actual_digest = format!("sha256:{}", hex(&Sha256::digest(&malformed)));
    let old = VerifiedGgufFile::open(&malformed_path, &actual_digest).unwrap_err().to_string();
    let refused = match open_expert_capture(&malformed_path, &actual_digest, None) {
        Err(error) => error.to_string(),
        Ok(_) => panic!("bad index must fail"),
    };
    assert_eq!(old, refused);
    (new, deferred)
}

/// Path replacement never replaces the actual verified descriptor. Current
/// opened-file size change still refuses existing resident copies.
fn check_replaced_path(fixture: &Fixture, original: &mut VerifiedGgufFile, resident: &ResidentTensor, expected: &[u8]) {
    let retained = fixture.directory.join("retained.gguf");
    std::fs::rename(&fixture.path, &retained).unwrap();
    std::fs::write(&fixture.path, b"unrelated path").unwrap();
    assert_eq!(&*original.copy_resident_tensor(resident, 0, vec![0; 64].into_boxed_slice()).unwrap(), expected);
    std::fs::OpenOptions::new().write(true).open(&retained).unwrap().set_len(1).unwrap();
    assert!(original.copy_resident_tensor(resident, 0, vec![0; 64].into_boxed_slice()).is_err());
}

fn check_admission_boundaries() {
    let admit = ProvisionalExpertSource::test_memory;
    let cap = 52usize * 1024 * 1024 * 1024;
    let headroom = 8usize * 1024 * 1024 * 1024;
    let future = 823_889_723 + 196_632 + 16 * 1024 * 1024;
    assert!(admit(cap, future, cap + future + headroom));
    assert!(!admit(cap, future, cap + future + headroom - 1));
    assert!(!admit(cap + 1, 0, usize::MAX));
    assert!(!admit(cap, usize::MAX, usize::MAX));
    assert!(admit(0, 0, headroom));
    assert!(!admit(0, 0, headroom - 1));
}
