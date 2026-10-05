//! Versioned virtual F32 identity for a single GGUF containing IQ3_S plus
//! F32, F16, or BF16 tensors. Preparation only; no serving quality approval.

use std::{
    collections::HashSet,
    fs::File,
    io::Read,
    path::{Component, Path},
};

use sha2::{Digest, Sha256};

use crate::{gguf, gguf_f32_stream, model::Manifest};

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

/// The sharded stream orders GGUF files by byte-wise filename, then tensors
/// by each file's directory order. Every shard is checked against its pinned
/// manifest size and digest before its virtual bytes contribute to the result.
pub fn fingerprint_shards(
    manifest: &Manifest,
    source_dir: &Path,
) -> Result<ShardedIdentity, String> {
    if manifest.schema_version != 1 || manifest.files.len() < 2 {
        return Err(
            "sharded derivation requires a schema v1 manifest with two or more files".into(),
        );
    }
    let mut entries = manifest.files.iter().collect::<Vec<_>>();
    entries.sort_unstable_by(|left, right| left.name.as_bytes().cmp(right.name.as_bytes()));
    let mut names = HashSet::new();
    let mut tensor_names = HashSet::new();
    let mut combined = Sha256::new();
    let mut derived_bytes = 0u64;
    let mut shards = Vec::with_capacity(entries.len());
    let mut tensors = Vec::new();
    for entry in entries {
        let mut components = Path::new(&entry.name).components();
        if !matches!(components.next(), Some(Component::Normal(_)))
            || components.next().is_some()
            || !names.insert(&entry.name)
        {
            return Err("invalid or duplicate GGUF shard filename".into());
        }
        let path = source_dir.join(&entry.name);
        if path
            .symlink_metadata()
            .map_err(|error| error.to_string())?
            .file_type()
            .is_symlink()
        {
            return Err(format!("{}: GGUF shard is a symlink", entry.name));
        }
        let bytes = path.metadata().map_err(|error| error.to_string())?.len();
        if bytes != entry.size {
            return Err(format!(
                "{}: GGUF shard size differs from manifest",
                entry.name
            ));
        }
        let identity = fingerprint_inner(&path, Some(&mut combined), false)?;
        if hex::encode(identity.gguf_sha256) != entry.sha256.to_ascii_lowercase() {
            return Err(format!(
                "{}: GGUF shard SHA-256 differs from manifest",
                entry.name
            ));
        }
        let tensor_count = identity.tensors.len();
        for mut tensor in identity.tensors {
            if !tensor_names.insert(tensor.name.clone()) {
                return Err(format!(
                    "duplicate tensor across GGUF shards: {}",
                    tensor.name
                ));
            }
            tensor.derived_offset = tensor
                .derived_offset
                .checked_add(derived_bytes)
                .ok_or("sharded derived offset overflow")?;
            tensors.push(tensor);
        }
        derived_bytes = derived_bytes
            .checked_add(identity.derived_bytes)
            .ok_or("sharded derived byte count overflow")?;
        shards.push(ShardIdentity {
            name: entry.name.clone(),
            gguf_sha256: identity.gguf_sha256,
            gguf_bytes: bytes,
            tensor_count,
        });
    }
    if !tensors.iter().any(|tensor| tensor.source_kind == 21) {
        return Err("sharded derivation requires at least one IQ3_S tensor".into());
    }
    Ok(ShardedIdentity {
        derived_sha256: combined.finalize().into(),
        derived_bytes,
        shards,
        tensors,
    })
}

fn fingerprint_inner(
    path: &Path,
    mut combined: Option<&mut Sha256>,
    require_mixed: bool,
) -> Result<Identity, String> {
    let index = gguf::tensor_index(path).map_err(|error| error.to_string())?;
    if index.tensors.is_empty()
        || (require_mixed
            && (!index.tensors.iter().any(|tensor| tensor.kind == 21)
                || !index.tensors.iter().any(|tensor| tensor.kind != 21)))
        || index.tensors.iter().any(|tensor| {
            !matches!(
                tensor.kind,
                0 | 1 | 8 | 12 | 13 | 14 | 18 | 20 | 21 | 22 | 23 | 30 | 42
            )
        })
    {
        return Err("mixed derivation requires IQ3_S and supported F32/quantized tensors".into());
    }
    let gguf_sha256 = hash_file(path)?;
    let mut source = File::open(path).map_err(|error| error.to_string())?;
    let mut derived = Sha256::new();
    let mut derived_bytes = 0u64;
    let mut tensors = Vec::with_capacity(index.tensors.len());
    for tensor in &index.tensors {
        let absolute = index
            .summary
            .data_start
            .checked_add(tensor.offset)
            .ok_or("GGUF tensor offset overflow")?;
        let offset = derived_bytes;
        let mut source_hash = Sha256::new();
        let mut f32_hash = Sha256::new();
        let tensor_bytes = gguf_f32_stream::visit(
            &mut source,
            absolute,
            tensor.kind,
            tensor.bytes,
            |raw, f32_bytes| {
                source_hash.update(raw);
                f32_hash.update(f32_bytes);
                derived.update(f32_bytes);
                if let Some(combined) = &mut combined {
                    combined.update(f32_bytes);
                }
                Ok(())
            },
        )?;
        derived_bytes = derived_bytes
            .checked_add(tensor_bytes)
            .ok_or("mixed derived byte count overflow")?;
        let shape_bytes = tensor
            .dimensions
            .iter()
            .try_fold(4u64, |product, dim| product.checked_mul(*dim))
            .ok_or("mixed derived tensor shape overflow")?;
        if tensor_bytes != shape_bytes {
            return Err(format!(
                "{}: derived tensor size differs from shape",
                tensor.name
            ));
        }
        tensors.push(TensorIdentity {
            name: tensor.name.clone(),
            source_kind: tensor.kind,
            source_sha256: source_hash.finalize().into(),
            derived_offset: offset,
            derived_bytes: tensor_bytes,
            f32_sha256: f32_hash.finalize().into(),
        });
    }
    if source.metadata().map_err(|error| error.to_string())?.len() != index.summary.file_size
        || hash_file(path)? != gguf_sha256
    {
        return Err("GGUF source changed during mixed derivation".into());
    }
    Ok(Identity {
        gguf_sha256,
        derived_sha256: derived.finalize().into(),
        derived_bytes,
        tensors,
    })
}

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
    use crate::{iq3_s, model::ModelFile};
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

    #[test]
    fn hashes_mixed_types_in_directory_order_without_gguf_padding() {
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
        let data_start = gguf.len();
        let mut iq3 = [0u8; iq3_s::BLOCK_BYTES];
        iq3[..2].copy_from_slice(&0x3c00u16.to_le_bytes());
        gguf.extend_from_slice(&iq3);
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

    #[test]
    fn sharded_identity_sorts_verified_files_and_offsets_tensors() {
        let directory =
            std::env::temp_dir().join(format!("strata-mixed-shards-{}", std::process::id()));
        let _ = fs::remove_dir_all(&directory);
        fs::create_dir(&directory).unwrap();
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
        let mut manifest = Manifest {
            schema_version: 1,
            files: vec![
                ModelFile {
                    name: "z-iq3.gguf".into(),
                    url: "https://example.invalid/z".into(),
                    size: iq3.len() as u64,
                    sha256: hex::encode(Sha256::digest(&iq3)),
                },
                ModelFile {
                    name: "a-f32.gguf".into(),
                    url: "https://example.invalid/a".into(),
                    size: f32.len() as u64,
                    sha256: hex::encode(Sha256::digest(&f32)),
                },
            ],
        };
        let identity = fingerprint_shards(&manifest, &directory).unwrap();
        assert_eq!(identity.shards[0].name, "a-f32.gguf");
        assert_eq!(identity.shards[1].name, "z-iq3.gguf");
        assert_eq!(identity.tensors[0].name, "dense");
        assert_eq!(identity.tensors[1].name, "expert");
        assert_eq!(identity.tensors[1].derived_offset, 128);
        assert_eq!(identity.derived_bytes, 1152);
        let mut expected = f32_payload;
        for _ in 0..256 {
            expected.extend_from_slice(&1.0f32.to_le_bytes());
        }
        assert_eq!(
            identity.derived_sha256.as_slice(),
            Sha256::digest(expected).as_slice()
        );
        manifest.files[0].sha256 = "00".repeat(32);
        assert!(
            fingerprint_shards(&manifest, &directory)
                .unwrap_err()
                .contains("SHA-256 differs")
        );
        fs::remove_dir_all(directory).unwrap();
    }
}
