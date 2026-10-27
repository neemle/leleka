//! ONE tiny original-stream-FIRST owned transport test; no model or SHA gate.
use super::*;
use std::time::{SystemTime, UNIX_EPOCH};

struct Fixture {
    directory: std::path::PathBuf,
    path: std::path::PathBuf,
    bytes: Vec<u8>,
}
impl Fixture {
    fn new() -> Self {
        let nonce = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let directory =
            std::env::temp_dir().join(format!("strata-owned-read-{}-{nonce}", std::process::id()));
        std::fs::create_dir(&directory).unwrap();
        let path = directory.join("tiny.gguf");
        let mut bytes = b"GGUF".to_vec();
        bytes.extend(3u32.to_le_bytes());
        bytes.extend(1u64.to_le_bytes());
        bytes.extend(0u64.to_le_bytes());
        let name = b"public.owned.span";
        bytes.extend((name.len() as u64).to_le_bytes());
        bytes.extend(name);
        bytes.extend(1u32.to_le_bytes());
        bytes.extend(16u64.to_le_bytes());
        bytes.extend(0u32.to_le_bytes());
        bytes.extend(0u64.to_le_bytes());
        bytes.resize(bytes.len().div_ceil(32) * 32, 0);
        for word in [0x80000000u32, 0, 0x3f800000, 0xbf800000]
            .into_iter()
            .cycle()
            .take(16)
        {
            bytes.extend(word.to_le_bytes());
        }
        assert!(bytes.len() <= 192);
        std::fs::write(&path, &bytes).unwrap();
        Self {
            directory,
            path,
            bytes,
        }
    }
    fn open(&self) -> VerifiedGgufFile {
        let hex = Sha256::digest(&self.bytes)
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect::<String>();
        VerifiedGgufFile::open(&self.path, &format!("sha256:{hex}")).unwrap()
    }
}
impl Drop for Fixture {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.directory);
    }
}
fn initialized(n: usize) -> Box<[u8]> {
    let mut bytes = Vec::new();
    bytes.try_reserve_exact(n).unwrap();
    bytes.resize(n, 0x5a);
    bytes.into_boxed_slice()
}
fn original(source: &mut VerifiedGgufFile, offset: u64, n: u64) -> Result<Vec<u8>> {
    let mut out = Vec::new();
    source.stream_tensor(0, offset, n, |part| {
        out.extend_from_slice(part);
        Ok(())
    })?;
    Ok(out)
}

#[test]
fn original_stream_first_owned_spans_preserve_bytes_cursor_bounds_and_read_errors() {
    let fixture = Fixture::new();
    let mut source = fixture.open();
    let pointer_before = initialized(64);
    let pointer = pointer_before.as_ptr();
    let reference = original(&mut source, 0, 64).unwrap();
    let expected_cursor = source.file.stream_position().unwrap();
    let actual = source.read_tensor_owned(0, 0, pointer_before).unwrap();
    assert_eq!(&*actual, reference);
    assert_eq!(actual.as_ptr(), pointer);
    assert_eq!(source.file.stream_position().unwrap(), expected_cursor);
    // Unaligned byte spans and tails are byte transport, never F32 reinterpretation.
    for (offset, n) in [(3, 17), (63, 1), (16, 32), (64, 0)] {
        source.file.seek(SeekFrom::Start(7)).unwrap();
        let reference = original(&mut source, offset, n as u64).unwrap();
        let expected_cursor = source.file.stream_position().unwrap();
        source.file.seek(SeekFrom::Start(7)).unwrap();
        let actual = source.read_tensor_owned(0, offset, initialized(n)).unwrap();
        assert_eq!(&*actual, reference);
        assert_eq!(source.file.stream_position().unwrap(), expected_cursor);
    }
    for (number, offset, n) in [(1, 0, 4), (0, 64, 1), (0, u64::MAX, 4)] {
        source.file.seek(SeekFrom::Start(11)).unwrap();
        let original_error = source
            .stream_tensor(number, offset, n as u64, |_| panic!("invalid callback"))
            .unwrap_err();
        assert_eq!(source.file.stream_position().unwrap(), 11);
        let new_error = source
            .read_tensor_owned(number, offset, initialized(n))
            .unwrap_err();
        assert_eq!(new_error.to_string(), original_error.to_string());
        assert_eq!(source.file.stream_position().unwrap(), 11);
    }
    // Opened-FD identity: replace the pathname after genuine admission. The
    // old and owned paths still see the actual retained file, not its occupant.
    std::fs::rename(&fixture.path, fixture.directory.join("retained.gguf")).unwrap();
    std::fs::write(&fixture.path, b"different path occupant").unwrap();
    let reference = original(&mut source, 0, 64).unwrap();
    assert_eq!(
        &*source.read_tensor_owned(0, 0, initialized(64)).unwrap(),
        reference
    );
    // Changed source length refuses before seek; the owner is discarded.
    let retained = fixture.directory.join("retained.gguf");
    std::fs::OpenOptions::new()
        .write(true)
        .open(&retained)
        .unwrap()
        .set_len((fixture.bytes.len() - 1) as u64)
        .unwrap();
    source.file.seek(SeekFrom::Start(9)).unwrap();
    let old = original(&mut source, 0, 64).unwrap_err();
    let new = source.read_tensor_owned(0, 0, initialized(64)).unwrap_err();
    assert_eq!(old.to_string(), new.to_string());
    assert_eq!(source.file.stream_position().unwrap(), 9);
    // Independently real low-level EOF/read failure, old seek+read_exact FIRST.
    // This is transport failure injection, not a forged verified/model owner.
    let path = fixture.directory.join("eof.bin");
    std::fs::write(&path, [1, 2, 3]).unwrap();
    let mut old = File::open(&path).unwrap();
    let old_error = stream_file_span(&mut old, 1, 5, |_| panic!("EOF consumer")).unwrap_err();
    let old_cursor = old.stream_position().unwrap();
    let mut new = File::open(&path).unwrap();
    let error = read_file_span_owned(&mut new, 1, initialized(5)).unwrap_err();
    assert_eq!(
        old_error.downcast_ref::<std::io::Error>().unwrap().kind(),
        error.downcast_ref::<std::io::Error>().unwrap().kind()
    );
    assert_eq!(new.stream_position().unwrap(), old_cursor);
    let mut old = std::fs::OpenOptions::new().write(true).open(&path).unwrap();
    let old_error =
        stream_file_span(&mut old, 0, 3, |_| panic!("write-only consumer")).unwrap_err();
    let old_cursor = old.stream_position().unwrap();
    let mut new = std::fs::OpenOptions::new().write(true).open(&path).unwrap();
    let error = read_file_span_owned(&mut new, 0, initialized(3)).unwrap_err();
    assert_eq!(
        old_error.downcast_ref::<std::io::Error>().unwrap().kind(),
        error.downcast_ref::<std::io::Error>().unwrap().kind()
    );
    assert_eq!(new.stream_position().unwrap(), old_cursor);
}
