//! Builders and helpers shared by the tests of the sibling modules.

use super::super::*;
use crate::model::ModelFile;

pub(in super::super) fn string(out: &mut Vec<u8>, value: &str) {
    out.extend_from_slice(&(value.len() as u64).to_le_bytes());
    out.extend_from_slice(value.as_bytes());
}

pub(in super::super) fn one_shard(name: &str, kind: u32, elements: u64, payload: &[u8]) -> Vec<u8> {
    one_shard_with_arch(name, kind, elements, payload, true)
}

pub(in super::super) fn one_shard_with_arch(
    name: &str,
    kind: u32,
    elements: u64,
    payload: &[u8],
    include_architecture: bool,
) -> Vec<u8> {
    let mut gguf = b"GGUF".to_vec();
    gguf.extend_from_slice(&3u32.to_le_bytes());
    gguf.extend_from_slice(&1u64.to_le_bytes());
    gguf.extend_from_slice(&u64::from(include_architecture).to_le_bytes());
    if include_architecture {
        string(&mut gguf, "general.architecture");
        gguf.extend_from_slice(&8u32.to_le_bytes());
        string(&mut gguf, "qwen35");
    }
    string(&mut gguf, name);
    gguf.extend_from_slice(&1u32.to_le_bytes());
    gguf.extend_from_slice(&elements.to_le_bytes());
    gguf.extend_from_slice(&kind.to_le_bytes());
    gguf.extend_from_slice(&0u64.to_le_bytes());
    gguf.resize(gguf.len().div_ceil(32) * 32, 0);
    gguf.extend_from_slice(payload);
    gguf
}

/// A GGUF header with `tensors` tensor entries to come and the architecture key.
pub(in super::super) fn header_with_arch(tensors: u64) -> Vec<u8> {
    let mut gguf = b"GGUF".to_vec();
    gguf.extend_from_slice(&3u32.to_le_bytes());
    gguf.extend_from_slice(&tensors.to_le_bytes());
    gguf.extend_from_slice(&1u64.to_le_bytes());
    string(&mut gguf, "general.architecture");
    gguf.extend_from_slice(&8u32.to_le_bytes());
    string(&mut gguf, "qwen35");
    gguf
}

pub(in super::super) fn tensor_entry(
    gguf: &mut Vec<u8>,
    name: &str,
    elements: u64,
    kind: u32,
    offset: u64,
) {
    string(gguf, name);
    gguf.extend_from_slice(&1u32.to_le_bytes());
    gguf.extend_from_slice(&elements.to_le_bytes());
    gguf.extend_from_slice(&kind.to_le_bytes());
    gguf.extend_from_slice(&offset.to_le_bytes());
}

/// Pads the header to the 32-byte data alignment and returns the data start.
pub(in super::super) fn align_data(gguf: &mut Vec<u8>) -> usize {
    let data_start = gguf.len().div_ceil(32) * 32;
    gguf.resize(data_start, 0);
    data_start
}

/// An IQ3_S block with a fixed non-trivial bit pattern.
pub(in super::super) fn iq3_pattern_block() -> [u8; iq3_s::BLOCK_BYTES] {
    let mut block = [0u8; iq3_s::BLOCK_BYTES];
    block[..2].copy_from_slice(&0x3c00u16.to_le_bytes());
    for (index, byte) in block[2..66].iter_mut().enumerate() {
        *byte = (index as u8).wrapping_mul(3);
    }
    block[74] = 0x55;
    block
}

pub(in super::super) fn pinned_file(name: &str, url: &str, bytes: &[u8]) -> ModelFile {
    ModelFile {
        name: name.into(),
        url: url.into(),
        size: bytes.len() as u64,
        sha256: hex::encode(Sha256::digest(bytes)),
    }
}

/// Writes the shards into `directory` and pins them in a manifest.
pub(in super::super) fn write_manifest(directory: &Path, shards: Vec<(&str, Vec<u8>)>) -> Manifest {
    let files = shards
        .into_iter()
        .map(|(name, bytes)| {
            fs::write(directory.join(name), &bytes).unwrap();
            pinned_file(name, "https://example.invalid/source", &bytes)
        })
        .collect();
    Manifest {
        schema_version: 1,
        files,
    }
}

/// A fresh scratch directory named after the test and the process.
pub(in super::super) fn scratch_dir(label: &str) -> PathBuf {
    let directory = std::env::temp_dir().join(format!("{label}-{}", std::process::id()));
    let _ = fs::remove_dir_all(&directory);
    fs::create_dir(&directory).unwrap();
    directory
}
