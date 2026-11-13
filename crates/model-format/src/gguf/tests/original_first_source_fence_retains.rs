//! Tests of tests by topic (moved out of the test file by STRA-338):
//! original_first_source_fence_retains_opened_fd_cursor_and_refuses_length_changes.

use super::{Digest, File, GgufSourceFence, Seek, Sha256, VerifiedGgufFile, string};

struct Remove(std::path::PathBuf);

impl Drop for Remove {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// A real bounded verified source: its directory, path, bytes, digest and the tensor payload.
struct FenceCase {
    directory: std::path::PathBuf,
    path: std::path::PathBuf,
    bytes: Vec<u8>,
    digest: String,
    expected: Vec<u8>,
}

fn fence_directory() -> std::path::PathBuf {
    use std::sync::atomic::{AtomicU64, Ordering};
    static NEXT_FENCE: AtomicU64 = AtomicU64::new(0);
    let directory = std::env::temp_dir().join(format!(
        "leleka-source-fence-{}-{}",
        std::process::id(),
        NEXT_FENCE.fetch_add(1, Ordering::Relaxed)
    ));
    std::fs::create_dir(&directory).unwrap();
    directory
}

fn fence_image(expected: &[u8]) -> Vec<u8> {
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
    bytes.extend(expected);
    assert!(bytes.len() <= 128);
    bytes
}

impl FenceCase {
    fn new() -> (Self, Remove) {
        let directory = fence_directory();
        let cleanup = Remove(directory.clone());
        let path = directory.join("source.gguf");
        // Real bounded verified source, not a synthetic model/Binding/row.
        let expected: Vec<u8> =
            [0x80000000u32, 0, 0x3f800000, 0xbf800000].into_iter().flat_map(u32::to_le_bytes).collect();
        let bytes = fence_image(&expected);
        std::fs::write(&path, &bytes).unwrap();
        let hex = Sha256::digest(&bytes).iter().map(|b| format!("{b:02x}")).collect::<String>();
        let digest = format!("sha256:{hex}");
        (FenceCase { directory, path, bytes, digest, expected }, cleanup)
    }

    fn open(&self) -> VerifiedGgufFile {
        VerifiedGgufFile::open(&self.path, &self.digest).unwrap()
    }

    fn restore(&self) {
        std::fs::write(&self.path, &self.bytes).unwrap();
    }

    fn truncate_by_one(&self, writer: &File) {
        writer.set_len(self.bytes.len() as u64 - 1).unwrap();
    }

    fn writer(&self) -> File {
        std::fs::OpenOptions::new().write(true).open(&self.path).unwrap()
    }
}

fn read_tensor(source: &mut VerifiedGgufFile) -> Vec<u8> {
    let mut out = Vec::new();
    source
        .stream_tensor(0, 0, 16, |chunk| {
            out.extend_from_slice(chunk);
            Ok(())
        })
        .unwrap();
    out
}

fn read_fenced(fence: &mut GgufSourceFence<'_>) -> Vec<u8> {
    let mut out = Vec::new();
    fence
        .stream_tensor(0, 0, 16, |chunk| {
            out.extend_from_slice(chunk);
            Ok(())
        })
        .unwrap();
    out
}

fn assert_fence_validates_and_keeps_the_cursor(source: &mut VerifiedGgufFile) {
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
}

fn assert_fence_streams_the_original_bytes(source: &mut VerifiedGgufFile, original: &[u8]) {
    let actual = {
        let mut fence = source.begin_source_fence(0).unwrap();
        let actual = read_fenced(&mut fence);
        fence.finish().unwrap();
        actual
    };
    assert_eq!(actual, original);
}

fn assert_original_first_then_scoped_streams(case: &FenceCase) -> VerifiedGgufFile {
    let mut source = case.open();
    // ORIGINAL empty descriptor + actual stream FIRST, before new scope.
    source.stream_tensor(0, 0, 0, |_| panic!("emptyspan callback")).unwrap();
    let original = read_tensor(&mut source);
    assert_eq!(original, case.expected);
    assert_fence_validates_and_keeps_the_cursor(&mut source);
    assert_fence_streams_the_original_bytes(&mut source, &original);
    source
}

fn assert_shrunk_file_refuses_original_and_scoped_streams(case: &FenceCase, mut source: VerifiedGgufFile) {
    let writer = case.writer();
    case.truncate_by_one(&writer);
    // Original first refusal, then initial scoped refusal, same opened FD.
    assert!(source.stream_tensor(0, 0, 0, |_| Ok(())).is_err());
    assert!(source.begin_source_fence(0).is_err());
    drop(writer);
    drop(source);
}

fn assert_change_before_finish_discards_the_payload(case: &FenceCase) {
    let mut source = case.open();
    let writer = case.writer();
    let mut fence = source.begin_source_fence(0).unwrap();
    let pending = read_fenced(&mut fence);
    case.truncate_by_one(&writer);
    let accepted = fence.finish().map(|()| pending);
    assert!(accepted.is_err()); // no successful return of pending payload
    drop(writer);
    drop(source);
}

fn assert_change_during_the_read_is_refused(case: &FenceCase) {
    let mut source = case.open();
    let writer = case.writer();
    let mut fence = source.begin_source_fence(0).unwrap();
    let read = fence.stream_tensor(0, 0, 16, |_| {
        writer.set_len(case.bytes.len() as u64 - 1)?;
        Ok(())
    });
    assert!(read.is_err()); // unchanged cold stream AFTER-read check
    assert!(fence.finish().is_err());
    drop(writer);
    drop(source);
}

fn assert_consumer_refusal_propagates(case: &FenceCase) {
    let mut source = case.open();
    let mut fence = source.begin_source_fence(0).unwrap();
    let error = fence
        .stream_tensor(0, 0, 16, |_| {
            Err(std::io::Error::new(std::io::ErrorKind::PermissionDenied, "public source consumer refusal"))
        })
        .unwrap_err();
    assert!(error.to_string().contains("public source consumer refusal"));
    fence.finish().unwrap();
    drop(source);
}

fn assert_path_replacement_is_not_an_in_place_change(case: &FenceCase) {
    let mut source = case.open();
    std::fs::rename(&case.path, case.directory.join("retained.gguf")).unwrap();
    std::fs::write(&case.path, b"different path occupant").unwrap();
    // Path replacement is not an in-place change to our opened source.
    let original = read_tensor(&mut source);
    let mut fence = source.begin_source_fence(0).unwrap();
    let actual = read_fenced(&mut fence);
    fence.finish().unwrap();
    assert_eq!(actual, original);
    assert_eq!(actual, case.expected);
    assert_eq!(source.artifact_sha256(), <[u8; 32]>::from(Sha256::digest(&case.bytes)));
    drop(source);
}

#[test]
fn original_first_source_fence_retains_opened_fd_cursor_and_refuses_length_changes() {
    let (case, _cleanup) = FenceCase::new();
    let source = assert_original_first_then_scoped_streams(&case);
    assert_shrunk_file_refuses_original_and_scoped_streams(&case, source);
    case.restore();
    assert_change_before_finish_discards_the_payload(&case);
    case.restore();
    assert_change_during_the_read_is_refused(&case);
    case.restore();
    assert_consumer_refusal_propagates(&case);
    assert_path_replacement_is_not_an_in_place_change(&case);
}
