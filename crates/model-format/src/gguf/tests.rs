//! Moved out of the parent file by STRA-338 (same module path as before).

use super::*;

fn string(out: &mut Vec<u8>, value: &str) {
    out.extend_from_slice(&(value.len() as u64).to_le_bytes());
    out.extend_from_slice(value.as_bytes());
}

struct OwnedFixture {
    directory: std::path::PathBuf,
    path: std::path::PathBuf,
    bytes: Vec<u8>,
    small: Vec<u8>,
    large: Vec<u8>,
    kind_at: usize,
    offset_at: usize,
}

impl OwnedFixture {
    fn directory() -> std::path::PathBuf {
        use std::sync::atomic::{AtomicU64, Ordering};
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let directory = std::env::temp_dir().join(format!(
            "leleka-owned-gguf-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        std::fs::create_dir(&directory).unwrap();
        directory
    }

    /// The artifact bytes with the positions of the large tensor's kind and offset fields.
    fn artifact(small: &[u8], large: &[u8]) -> (Vec<u8>, usize, usize) {
        let mut bytes = b"GGUF".to_vec();
        bytes.extend(3u32.to_le_bytes());
        bytes.extend(2u64.to_le_bytes());
        bytes.extend(0u64.to_le_bytes());
        string(&mut bytes, "fixture.small");
        bytes.extend(1u32.to_le_bytes());
        bytes.extend(4u64.to_le_bytes());
        bytes.extend(0u32.to_le_bytes());
        bytes.extend(0u64.to_le_bytes());
        string(&mut bytes, "fixture.large");
        bytes.extend(1u32.to_le_bytes());
        bytes.extend((large.len() as u64).to_le_bytes());
        let kind_at = bytes.len();
        bytes.extend(24u32.to_le_bytes());
        let offset_at = bytes.len();
        bytes.extend(32u64.to_le_bytes());
        bytes.resize(bytes.len().div_ceil(32) * 32, 0);
        bytes.extend(small);
        bytes.extend([0u8; 16]);
        bytes.extend(large);
        (bytes, kind_at, offset_at)
    }

    fn new() -> Self {
        let directory = Self::directory();
        let path = directory.join("fixture.gguf");
        let small = (0..16).collect::<Vec<u8>>();
        let large = (0..STREAM_BUFFER_BYTES * 3 + 11).map(|at| (at % 251) as u8).collect::<Vec<_>>();
        let (bytes, kind_at, offset_at) = Self::artifact(&small, &large);
        std::fs::write(&path, &bytes).unwrap();
        Self { directory, path, bytes, small, large, kind_at, offset_at }
    }

    fn digest(&self) -> String {
        let hex = Sha256::digest(&self.bytes).iter().map(|byte| format!("{byte:02x}")).collect::<String>();
        format!("sha256:{hex}")
    }
}

impl Drop for OwnedFixture {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.directory);
    }
}

#[path = "tests/admits_flash_metadata_and_rejects.rs"]
mod admits_flash_metadata_and_rejects;
#[path = "tests/buffered_cursor_preserves_offsets_parsin.rs"]
mod buffered_cursor_preserves_offsets_parsin;
#[path = "tests/empty_owned_tensor_validation_preserves.rs"]
mod empty_owned_tensor_validation_preserves;
#[path = "tests/original_first_source_fence_retains.rs"]
mod original_first_source_fence_retains;
