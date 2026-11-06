//! Tests of tests by topic (moved out of the test file by STRA-338): empty_owned_tensor_validation_preserves_cursor_bounds_and_size_checks, owned_tensor_bounds_are_checked_before_any_callback_and_stream_can_recover, pathname_replacement_keeps_original_verified_file_and_index, opened_file_size_changes_are_refused_and_same_size_mutation_is_not_immutability.

#[allow(unused_imports)]
use super::*;


#[test]
fn empty_owned_tensor_validation_preserves_cursor_bounds_and_size_checks() {
    let fixture = OwnedFixture::new();
    let mut source = VerifiedGgufFile::open(&fixture.path, &fixture.digest()).unwrap();
    source.file.seek(SeekFrom::Start(3)).unwrap();
    source
        .stream_tensor(0, 16, 0, |_| panic!("empty span invoked consumer"))
        .unwrap();
    assert_eq!(source.file.stream_position().unwrap(), 3);
    for (number, offset) in [(2, 0), (0, 17), (0, u64::MAX)] {
        assert!(
            source
                .stream_tensor(number, offset, 0, |_| {
                    panic!("invalid empty span invoked consumer")
                })
                .is_err()
        );
        assert_eq!(source.file.stream_position().unwrap(), 3);
    }
    std::fs::OpenOptions::new()
        .write(true)
        .open(&fixture.path)
        .unwrap()
        .set_len(fixture.bytes.len() as u64 - 1)
        .unwrap();
    assert!(
        source
            .stream_tensor(0, 16, 0, |_| {
                panic!("changed-size empty span invoked consumer")
            })
            .unwrap_err()
            .to_string()
            .contains("size changed")
    );
    assert_eq!(source.file.stream_position().unwrap(), 3);
}

#[test]
fn owned_tensor_bounds_are_checked_before_any_callback_and_stream_can_recover() {
    let fixture = OwnedFixture::new();
    let mut source = VerifiedGgufFile::open(&fixture.path, &fixture.digest()).unwrap();
    for (number, offset, bytes) in [
        (2, 0, 1),
        (0, 0, 17),
        (0, 17, 0),
        (0, u64::MAX, 1),
        (0, 1, u64::MAX),
    ] {
        let mut called = false;
        assert!(
            source
                .stream_tensor(number, offset, bytes, |_| {
                    called = true;
                    Ok(())
                })
                .is_err()
        );
        assert!(!called);
    }
    source
        .stream_tensor(0, 16, 0, |_| panic!("empty range invoked consumer"))
        .unwrap();
    assert!(
        source
            .stream_tensor(1, 0, 10, |_| Err(std::io::Error::other(
                "synthetic consumer failure"
            )))
            .unwrap_err()
            .to_string()
            .contains("synthetic consumer failure")
    );
    assert_eq!(
        source.tensor_sha256(0).unwrap(),
        <[u8; 32]>::from(Sha256::digest(&fixture.small))
    );
}

#[cfg(unix)]
#[test]
fn pathname_replacement_keeps_original_verified_file_and_index() {
    let fixture = OwnedFixture::new();
    let mut source = VerifiedGgufFile::open(&fixture.path, &fixture.digest()).unwrap();
    std::fs::rename(&fixture.path, fixture.directory.join("original.gguf")).unwrap();
    std::fs::write(&fixture.path, b"replacement is not a GGUF file").unwrap();
    assert!(tensor_index(&fixture.path).is_err());
    assert_eq!(
        source.tensor_sha256(1).unwrap(),
        <[u8; 32]>::from(Sha256::digest(&fixture.large))
    );
    let mut small = Vec::new();
    source
        .stream_tensor(0, 0, 16, |chunk| {
            small.extend_from_slice(chunk);
            Ok(())
        })
        .unwrap();
    assert_eq!(small, fixture.small);
    assert_eq!(
        source.artifact_sha256(),
        <[u8; 32]>::from(Sha256::digest(&fixture.bytes))
    );
}

#[test]
fn opened_file_size_changes_are_refused_and_same_size_mutation_is_not_immutability() {
    let fixture = OwnedFixture::new();
    let mut source = VerifiedGgufFile::open(&fixture.path, &fixture.digest()).unwrap();
    let mut mutated = fixture.bytes.clone();
    *mutated.last_mut().unwrap() ^= 1;
    std::fs::write(&fixture.path, &mutated).unwrap();
    // Explicit counterexample: retaining the descriptor does not freeze bytes.
    assert_ne!(
        source.tensor_sha256(1).unwrap(),
        <[u8; 32]>::from(Sha256::digest(&fixture.large))
    );
    assert_eq!(
        source.artifact_sha256(),
        <[u8; 32]>::from(Sha256::digest(&fixture.bytes))
    );
    std::fs::OpenOptions::new()
        .write(true)
        .open(&fixture.path)
        .unwrap()
        .set_len(0)
        .unwrap();
    let mut called = false;
    assert!(
        source
            .stream_tensor(0, 0, 16, |_| {
                called = true;
                Ok(())
            })
            .is_err()
    );
    assert!(!called);
}
