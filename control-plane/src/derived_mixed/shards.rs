//! The sharded mixed derivation (STRA-338 size-fn split of `fingerprint_shards`).

use std::{
    collections::HashSet,
    path::{Component, Path},
};

use sha2::{Digest, Sha256};

use super::{ShardIdentity, ShardedIdentity, TensorIdentity, stream::fingerprint_inner};
use crate::model::{Manifest, ModelFile};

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
    let mut state = Shards {
        names: HashSet::new(),
        tensor_names: HashSet::new(),
        combined: Sha256::new(),
        derived_bytes: 0,
        shards: Vec::with_capacity(entries.len()),
        tensors: Vec::new(),
    };
    for entry in entries {
        state.add_shard(entry, source_dir)?;
    }
    state.finish()
}

struct Shards<'a> {
    names: HashSet<&'a String>,
    tensor_names: HashSet<String>,
    combined: Sha256,
    derived_bytes: u64,
    shards: Vec<ShardIdentity>,
    tensors: Vec<TensorIdentity>,
}

impl<'a> Shards<'a> {
    fn add_shard(&mut self, entry: &'a ModelFile, source_dir: &Path) -> Result<(), String> {
        self.claim_name(entry)?;
        let path = source_dir.join(&entry.name);
        let bytes = check_shard_file(&path, entry)?;
        let identity = fingerprint_inner(&path, Some(&mut self.combined), false)?;
        if hex::encode(identity.gguf_sha256) != entry.sha256.to_ascii_lowercase() {
            return Err(format!(
                "{}: GGUF shard SHA-256 differs from manifest",
                entry.name
            ));
        }
        let tensor_count = identity.tensors.len();
        self.append_tensors(identity.tensors)?;
        self.derived_bytes = self
            .derived_bytes
            .checked_add(identity.derived_bytes)
            .ok_or("sharded derived byte count overflow")?;
        self.shards.push(ShardIdentity {
            name: entry.name.clone(),
            gguf_sha256: identity.gguf_sha256,
            gguf_bytes: bytes,
            tensor_count,
        });
        Ok(())
    }

    fn claim_name(&mut self, entry: &'a ModelFile) -> Result<(), String> {
        let mut components = Path::new(&entry.name).components();
        if !matches!(components.next(), Some(Component::Normal(_)))
            || components.next().is_some()
            || !self.names.insert(&entry.name)
        {
            return Err("invalid or duplicate GGUF shard filename".into());
        }
        Ok(())
    }

    fn append_tensors(&mut self, tensors: Vec<TensorIdentity>) -> Result<(), String> {
        for mut tensor in tensors {
            if !self.tensor_names.insert(tensor.name.clone()) {
                return Err(format!(
                    "duplicate tensor across GGUF shards: {}",
                    tensor.name
                ));
            }
            tensor.derived_offset = tensor
                .derived_offset
                .checked_add(self.derived_bytes)
                .ok_or("sharded derived offset overflow")?;
            self.tensors.push(tensor);
        }
        Ok(())
    }

    fn finish(self) -> Result<ShardedIdentity, String> {
        if !self.tensors.iter().any(|tensor| tensor.source_kind == 21) {
            return Err("sharded derivation requires at least one IQ3_S tensor".into());
        }
        Ok(ShardedIdentity {
            derived_sha256: self.combined.finalize().into(),
            derived_bytes: self.derived_bytes,
            shards: self.shards,
            tensors: self.tensors,
        })
    }
}

/// Returns the shard byte length after checking it is a regular file of the manifest size.
fn check_shard_file(path: &Path, entry: &ModelFile) -> Result<u64, String> {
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
    Ok(bytes)
}
