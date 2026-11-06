//! Versioned virtual F32 identity for a single GGUF containing IQ3_S plus
//! F32, F16, or BF16 tensors. Preparation only; no serving quality approval.

use std::{fs::File, io::Read, path::Path};

use sha2::{Digest, Sha256};

#[derive(Debug)]
pub struct TensorIdentity {
    pub name: String,
    pub source_kind: u32,
    pub source_sha256: [u8; 32],
    pub derived_offset: u64,
    pub derived_bytes: u64,
    pub f32_sha256: [u8; 32],
}

#[derive(Debug)]
pub struct Identity {
    pub gguf_sha256: [u8; 32],
    pub derived_sha256: [u8; 32],
    pub derived_bytes: u64,
    pub tensors: Vec<TensorIdentity>,
}

#[derive(Debug)]
pub struct ShardIdentity {
    pub name: String,
    pub gguf_sha256: [u8; 32],
    pub gguf_bytes: u64,
    pub tensor_count: usize,
}

#[derive(Debug)]
pub struct ShardedIdentity {
    pub derived_sha256: [u8; 32],
    pub derived_bytes: u64,
    pub shards: Vec<ShardIdentity>,
    pub tensors: Vec<TensorIdentity>,
}

/// `strata-next/gguf-mixed-to-f32-le-v1`: concatenate tensor values in GGUF
/// directory order, each converted to little-endian IEEE F32. Preserve F32
/// source bits; expand F16 and BF16 with the Rust conversion below; dequantize
/// IQ3_S with the pinned ggml grid. Do not include header or alignment bytes.
pub fn fingerprint(path: &Path) -> Result<Identity, String> {
    fingerprint_inner(path, None, true)
}

mod shards;
mod stream;

pub use shards::fingerprint_shards;
use stream::fingerprint_inner;

fn hash_file(path: &Path) -> Result<[u8; 32], String> {
    let mut source = File::open(path).map_err(|error| error.to_string())?;
    let mut digest = Sha256::new();
    let mut buffer = [0u8; 1024 * 1024];
    loop {
        let count = source
            .read(&mut buffer)
            .map_err(|error| error.to_string())?;
        if count == 0 {
            break;
        }
        digest.update(&buffer[..count]);
    }
    Ok(digest.finalize().into())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        iq3_s,
        model::{Manifest, ModelFile},
    };
    use std::fs;

    fn string(out: &mut Vec<u8>, value: &str) {
        out.extend_from_slice(&(value.len() as u64).to_le_bytes());
        out.extend_from_slice(value.as_bytes());
    }

    fn one_tensor_gguf(name: &str, kind: u32, elements: u64, payload: &[u8]) -> Vec<u8> {
        let mut gguf = b"GGUF".to_vec();
        gguf.extend_from_slice(&3u32.to_le_bytes());
        gguf.extend_from_slice(&1u64.to_le_bytes());
        gguf.extend_from_slice(&0u64.to_le_bytes());
        string(&mut gguf, name);
        gguf.extend_from_slice(&1u32.to_le_bytes());
        gguf.extend_from_slice(&elements.to_le_bytes());
        gguf.extend_from_slice(&kind.to_le_bytes());
        gguf.extend_from_slice(&0u64.to_le_bytes());
        gguf.resize(gguf.len().div_ceil(32) * 32, 0);
        gguf.extend_from_slice(payload);
        gguf
    }

    /// A four-tensor GGUF (bf16, f32, iq3, f16 in directory order) with its payload after the padded header.
    fn mixed_gguf(iq3: &[u8; iq3_s::BLOCK_BYTES]) -> Vec<u8> {
        let mut gguf = mixed_gguf_header();
        let data_start = gguf.len();
        gguf.extend_from_slice(iq3);
        gguf.resize(data_start + 128, 0);
        for value in [3.0f32, -2.0] {
            gguf.extend_from_slice(&value.to_le_bytes());
        }
        gguf.resize(data_start + 160, 0);
        for bits in [0x3400u16, 0x4000] {
            gguf.extend_from_slice(&bits.to_le_bytes());
        }
        gguf.resize(data_start + 192, 0);
        for bits in [0x3f00u16, 0xbf80] {
            gguf.extend_from_slice(&bits.to_le_bytes());
        }
        gguf
    }

    /// The GGUF header of `mixed_gguf`, padded to the 32-byte data alignment.
    fn mixed_gguf_header() -> Vec<u8> {
        let cases = [
            ("bf16", 30u32, 192u64, 2u64),
            ("f32", 0, 128, 2),
            ("iq3", 21, 0, 256),
            ("f16", 1, 160, 2),
        ];
        let mut gguf = b"GGUF".to_vec();
        gguf.extend_from_slice(&3u32.to_le_bytes());
        gguf.extend_from_slice(&(cases.len() as u64).to_le_bytes());
        gguf.extend_from_slice(&0u64.to_le_bytes());
        for (name, kind, offset, elements) in cases {
            string(&mut gguf, name);
            gguf.extend_from_slice(&1u32.to_le_bytes());
            gguf.extend_from_slice(&elements.to_le_bytes());
            gguf.extend_from_slice(&kind.to_le_bytes());
            gguf.extend_from_slice(&offset.to_le_bytes());
        }
        gguf.resize(gguf.len().div_ceil(32) * 32, 0);
        gguf
    }

    /// The derived F32 stream of `mixed_gguf` in directory order.
    fn mixed_expected_f32() -> Vec<u8> {
        let mut expected = Vec::new();
        for value in [0.5f32, -1.0, 3.0, -2.0] {
            expected.extend_from_slice(&value.to_le_bytes());
        }
        for _ in 0..256 {
            expected.extend_from_slice(&1.0f32.to_le_bytes());
        }
        for value in [0.25f32, 2.0] {
            expected.extend_from_slice(&value.to_le_bytes());
        }
        expected
    }

    #[test]
    fn hashes_mixed_types_in_directory_order_without_gguf_padding() {
        let mut iq3 = [0u8; iq3_s::BLOCK_BYTES];
        iq3[..2].copy_from_slice(&0x3c00u16.to_le_bytes());
        let gguf = mixed_gguf(&iq3);
        let path =
            std::env::temp_dir().join(format!("strata-mixed-identity-{}.gguf", std::process::id()));
        fs::write(&path, &gguf).unwrap();
        let identity = fingerprint(&path).unwrap();
        assert_eq!(identity.tensors.len(), 4);
        assert_eq!(identity.tensors[0].name, "bf16");
        assert_eq!(identity.tensors[1].derived_offset, 8);
        assert_eq!(identity.tensors[2].derived_offset, 16);
        assert_eq!(identity.tensors[3].derived_offset, 1040);
        assert_eq!(identity.derived_bytes, 1048);
        let expected = mixed_expected_f32();
        assert_eq!(
            identity.derived_sha256.as_slice(),
            Sha256::digest(&expected).as_slice()
        );
        assert_eq!(
            identity.tensors[2].source_sha256.as_slice(),
            Sha256::digest(iq3).as_slice()
        );
        assert!(crate::derived_iq3::fingerprint(&path).is_err());
        fs::remove_file(path).unwrap();
    }

    fn model_file(name: &str, url: &str, bytes: &[u8]) -> ModelFile {
        ModelFile {
            name: name.into(),
            url: url.into(),
            size: bytes.len() as u64,
            sha256: hex::encode(Sha256::digest(bytes)),
        }
    }

    /// Writes the two single-tensor shards (`a-f32.gguf`, `z-iq3.gguf`); returns the F32 payload and both files.
    fn write_shard_fixtures(directory: &std::path::Path) -> (Vec<u8>, Vec<u8>, Vec<u8>) {
        let mut f32_payload = Vec::new();
        for index in 0..32 {
            f32_payload.extend_from_slice(&(index as f32).to_le_bytes());
        }
        let f32 = one_tensor_gguf("dense", 0, 32, &f32_payload);
        let mut iq3_payload = [0u8; iq3_s::BLOCK_BYTES];
        iq3_payload[..2].copy_from_slice(&0x3c00u16.to_le_bytes());
        let iq3 = one_tensor_gguf("expert", 21, 256, &iq3_payload);
        fs::write(directory.join("a-f32.gguf"), &f32).unwrap();
        fs::write(directory.join("z-iq3.gguf"), &iq3).unwrap();
        (f32_payload, f32, iq3)
    }

    /// The F32 payload followed by the 256 ones of the all-zero-subscale IQ3_S block.
    fn shard_stream_after(mut f32_payload: Vec<u8>) -> Vec<u8> {
        for _ in 0..256 {
            f32_payload.extend_from_slice(&1.0f32.to_le_bytes());
        }
        f32_payload
    }

    fn assert_sharded_identity(identity: &ShardedIdentity, f32_payload: Vec<u8>) {
        assert_eq!(identity.shards[0].name, "a-f32.gguf");
        assert_eq!(identity.shards[1].name, "z-iq3.gguf");
        assert_eq!(identity.tensors[0].name, "dense");
        assert_eq!(identity.tensors[1].name, "expert");
        assert_eq!(identity.tensors[1].derived_offset, 128);
        assert_eq!(identity.derived_bytes, 1152);
        let expected = shard_stream_after(f32_payload);
        assert_eq!(
            identity.derived_sha256.as_slice(),
            Sha256::digest(expected).as_slice()
        );
    }

    #[test]
    fn sharded_identity_sorts_verified_files_and_offsets_tensors() {
        let directory =
            std::env::temp_dir().join(format!("strata-mixed-shards-{}", std::process::id()));
        let _ = fs::remove_dir_all(&directory);
        fs::create_dir(&directory).unwrap();
        let (f32_payload, f32, iq3) = write_shard_fixtures(&directory);
        let mut manifest = Manifest {
            schema_version: 1,
            files: vec![
                model_file("z-iq3.gguf", "https://example.invalid/z", &iq3),
                model_file("a-f32.gguf", "https://example.invalid/a", &f32),
            ],
        };
        let identity = fingerprint_shards(&manifest, &directory).unwrap();
        assert_sharded_identity(&identity, f32_payload);
        manifest.files[0].sha256 = "00".repeat(32);
        assert!(
            fingerprint_shards(&manifest, &directory)
                .unwrap_err()
                .contains("SHA-256 differs")
        );
        fs::remove_dir_all(directory).unwrap();
    }
}
