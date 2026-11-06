//! Tests of tests by topic (moved out of the test file by STRA-338): original_first_source_fence_retains_opened_fd_cursor_and_refuses_length_changes.

#[allow(unused_imports)]
use super::*;

#[test]
fn original_first_source_fence_retains_opened_fd_cursor_and_refuses_length_changes() {
    use std::sync::atomic::{AtomicU64, Ordering};
    static NEXT_FENCE: AtomicU64 = AtomicU64::new(0);
    let directory = std::env::temp_dir().join(format!(
        "leleka-source-fence-{}-{}",
        std::process::id(),
        NEXT_FENCE.fetch_add(1, Ordering::Relaxed)
    ));
    std::fs::create_dir(&directory).unwrap();
    struct Remove(std::path::PathBuf);
    impl Drop for Remove {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }
    let _cleanup = Remove(directory.clone());
    let path = directory.join("source.gguf");
    // Real bounded verified source, not a synthetic model/Binding/row.
    let expected: Vec<u8> = [0x80000000u32, 0, 0x3f800000, 0xbf800000]
        .into_iter()
        .flat_map(u32::to_le_bytes)
        .collect();
    let mut bytes = b"GGUF".to_vec();
    bytes.extend(3u32.to_le_bytes());
    bytes.extend(1u64.to_le_bytes());
    bytes.extend(0u64.to_le_bytes());
    string(&mut bytes, "public.source");
    bytes.extend(1u32.to_le_bytes());
    bytes.extend(4u64.to_le_bytes());
    bytes.extend(0u32.to_le_bytes());
    bytes.extend(0u64.to_le_bytes());
    bytes.resize(bytes.len().div_ceil(32) * 32, 0);
    bytes.extend(&expected);
    assert!(bytes.len() <= 128);
    std::fs::write(&path, &bytes).unwrap();
    let digest = format!(
        "sha256:{}",
        Sha256::digest(&bytes)
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect::<String>()
    );
    let mut source = VerifiedGgufFile::open(&path, &digest).unwrap();
    // ORIGINAL empty descriptor + actual stream FIRST, before new scope.
    source
        .stream_tensor(0, 0, 0, |_| panic!("emptyspan callback"))
        .unwrap();
    let mut original = Vec::new();
    source
        .stream_tensor(0, 0, 16, |chunk| {
            original.extend_from_slice(chunk);
            Ok(())
        })
        .unwrap();
    assert_eq!(original, expected);
    let cursor = source.file.stream_position().unwrap();
    {
        let mut fence = source.begin_source_fence(0).unwrap();
        fence.validate_tensor(0).unwrap();
        assert!(fence.validate_tensor(usize::MAX).is_err());
        let mut called = false;
        assert!(
            fence
                .stream_tensor(0, 16, 1, |_| {
                    called = true;
                    Ok(())
                })
                .is_err()
        );
        assert!(!called);
        fence.finish().unwrap();
    }
    assert_eq!(source.file.stream_position().unwrap(), cursor);
    let mut actual = Vec::new();
    {
        let mut fence = source.begin_source_fence(0).unwrap();
        fence
            .stream_tensor(0, 0, 16, |chunk| {
                actual.extend_from_slice(chunk);
                Ok(())
            })
            .unwrap();
        fence.finish().unwrap();
    }
    assert_eq!(actual, original);
    let writer = std::fs::OpenOptions::new().write(true).open(&path).unwrap();
    writer.set_len(bytes.len() as u64 - 1).unwrap();
    // Original first refusal, then initial scoped refusal, same opened FD.
    assert!(source.stream_tensor(0, 0, 0, |_| Ok(())).is_err());
    assert!(source.begin_source_fence(0).is_err());
    drop(writer);
    drop(source);
    std::fs::write(&path, &bytes).unwrap();
    let mut source = VerifiedGgufFile::open(&path, &digest).unwrap();
    let writer = std::fs::OpenOptions::new().write(true).open(&path).unwrap();
    let mut pending = Vec::new();
    let mut fence = source.begin_source_fence(0).unwrap();
    fence
        .stream_tensor(0, 0, 16, |chunk| {
            pending.extend_from_slice(chunk);
            Ok(())
        })
        .unwrap();
    writer.set_len(bytes.len() as u64 - 1).unwrap();
    let accepted = fence.finish().map(|()| pending);
    assert!(accepted.is_err()); // no successful return of pending payload
    drop(writer);
    drop(source);
    std::fs::write(&path, &bytes).unwrap();
    let mut source = VerifiedGgufFile::open(&path, &digest).unwrap();
    let writer = std::fs::OpenOptions::new().write(true).open(&path).unwrap();
    let mut fence = source.begin_source_fence(0).unwrap();
    let read = fence.stream_tensor(0, 0, 16, |_| {
        writer.set_len(bytes.len() as u64 - 1)?;
        Ok(())
    });
    assert!(read.is_err()); // unchanged cold stream AFTER-read check
    assert!(fence.finish().is_err());
    drop(writer);
    drop(source);
    std::fs::write(&path, &bytes).unwrap();
    let mut source = VerifiedGgufFile::open(&path, &digest).unwrap();
    let mut fence = source.begin_source_fence(0).unwrap();
    let error = fence
        .stream_tensor(0, 0, 16, |_| {
            Err(std::io::Error::new(
                std::io::ErrorKind::PermissionDenied,
                "public source consumer refusal",
            ))
        })
        .unwrap_err();
    assert!(error.to_string().contains("public source consumer refusal"));
    fence.finish().unwrap();
    drop(source);
    let mut source = VerifiedGgufFile::open(&path, &digest).unwrap();
    std::fs::rename(&path, directory.join("retained.gguf")).unwrap();
    std::fs::write(&path, b"different path occupant").unwrap();
    // Path replacement is not an in-place change to our opened source.
    let mut original = Vec::new();
    source
        .stream_tensor(0, 0, 16, |chunk| {
            original.extend_from_slice(chunk);
            Ok(())
        })
        .unwrap();
    let mut actual = Vec::new();
    let mut fence = source.begin_source_fence(0).unwrap();
    fence
        .stream_tensor(0, 0, 16, |chunk| {
            actual.extend_from_slice(chunk);
            Ok(())
        })
        .unwrap();
    fence.finish().unwrap();
    assert_eq!(actual, original);
    assert_eq!(actual, expected);
    assert_eq!(
        source.artifact_sha256(),
        <[u8; 32]>::from(Sha256::digest(&bytes))
    );
    drop(source);
}
